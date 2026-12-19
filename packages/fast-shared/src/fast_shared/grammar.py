"""Shared `llguidance` structured JSON grammar compiler, zero-alloc bitmask helper, and schema validator."""

from __future__ import annotations

from bisect import bisect_left
from collections import OrderedDict, deque
from collections.abc import Iterator
from contextlib import contextmanager
import copy
import ctypes
import hashlib
import inspect
import json
import math
import os
import re
import struct
import threading
from typing import AbstractSet, Any, Callable, Sequence
import zlib

import numpy as np


DEFAULT_MAX_WHITESPACE_RUN: int = 32
DEFAULT_GRAMMAR_CACHE_ENTRIES: int = 64
DEFAULT_MAX_UNORDERED_EXACT_KEYS: int = 6
DEFAULT_MAX_UNORDERED_DFA_STATES: int = 2048
_MAX_UNORDERED_DEPTH: int = 16
_MAX_UNORDERED_ARRAY_REPEAT: int = 128
_MAX_UNORDERED_LOOP_KEYS: int = 128
_UNSET: Any = object()
_CLS_INIT_PARAMS_CACHE: dict[Any, tuple[frozenset[str], bool]] = {}


def _callable_accepted_kwargs(fn: Any) -> tuple[frozenset[str], bool]:
    cached = _CLS_INIT_PARAMS_CACHE.get(fn)
    if cached is not None:
        return cached
    try:
        sig = inspect.signature(fn)
        names = frozenset(
            name
            for name, p in sig.parameters.items()
            if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        )
        has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    except (TypeError, ValueError):
        names, has_varkw = frozenset(), True
    res = (names, has_varkw)
    _CLS_INIT_PARAMS_CACHE[fn] = res
    return res


def _canonicalize_cache_val(val: Any) -> Any:
    if isinstance(val, (str, bytes, int, float, bool, type(None))):
        return val
    if isinstance(val, tuple):
        return ("tuple", tuple(_canonicalize_cache_val(v) for v in val))
    if isinstance(val, list):
        return ("list", tuple(_canonicalize_cache_val(v) for v in val))
    if isinstance(val, dict):
        return ("dict", tuple(sorted((str(k), _canonicalize_cache_val(v)) for k, v in val.items())))
    if isinstance(val, (set, frozenset)):
        return ("set", tuple(sorted((repr(v), _canonicalize_cache_val(v)) for v in val)))
    if isinstance(val, np.ndarray):
        return ("ndarray", str(val.dtype), val.shape, zlib.crc32(np.ascontiguousarray(val).view(np.uint8)))
    return ("obj", type(val), id(val))
_JSON_WS_BYTES = frozenset((0x20, 0x09, 0x0A, 0x0D))  # space, tab, LF, CR
_PROFILE_CACHE_LOCK = threading.Lock()
_PROFILE_CACHE: OrderedDict[tuple[int, int], "WhitespaceProfile"] = OrderedDict()
_MAX_PROFILE_CACHE = 4
_VOCAB_ARRAY_LOCK = threading.Lock()
_VOCAB_ARRAY_CACHE: OrderedDict[tuple[Any, ...], tuple[np.ndarray, np.ndarray, np.ndarray]] = OrderedDict()
_MAX_VOCAB_ARRAY_CACHE = 8
_TOKEN_PREFIX_CACHE_LOCK = threading.Lock()
_TOKEN_PREFIX_CACHE: OrderedDict[tuple[int, int], "_TokenBytePrefixIndex"] = OrderedDict()
_MAX_TOKEN_PREFIX_CACHE = 4
_MAX_EDGE_ARRAY_INTERN = 8192
_BUDGET_GRAPH_CACHE_LOCK = threading.Lock()
_BUDGET_GRAPH_CACHE: OrderedDict[tuple[Any, ...], "_CompiledBudgetGraph"] = OrderedDict()
_MAX_BUDGET_GRAPH_CACHE = 64
_STOPPED_STATE: int = -1
_MAX_BUDGET_PRODUCT_STATES: int = 65536


def _advance_ws_bytes(
    raw: bytes,
    in_string: bool,
    escaped: bool,
    run: int,
) -> tuple[bool, bool, int]:
    """Advance JSON string/escape/outside-string whitespace run state across `raw`."""
    ws = _JSON_WS_BYTES
    for b in raw:
        if in_string:
            if escaped:
                escaped = False
            elif b == 0x5C:  # backslash
                escaped = True
            elif b == 0x22:  # quote
                in_string = False
                run = 0
        elif b == 0x22:  # quote
            in_string = True
            run = 0
        elif b in ws:
            run += 1
        else:
            run = 0
    return in_string, escaped, run


def _sorted_contains(arr: np.ndarray, value: int) -> bool:
    """O(log K) membership check in a sorted 1D integer NumPy array."""
    n = int(arr.size)
    if n == 0:
        return False
    pos = int(np.searchsorted(arr, value))
    return pos < n and int(arr[pos]) == value


def _compute_vocab_sig(
    vocab_size: int,
    new_to_old: np.ndarray | None,
) -> tuple[Any, ...]:
    vsz = int(vocab_size)
    if new_to_old is None:
        return ("full", vsz)
    arr = np.ascontiguousarray(new_to_old, dtype=np.int32)
    crc = int(zlib.crc32(memoryview(arr)))
    return ("pruned", vsz, int(arr.size), crc)


def _resolve_vocab_arrays(
    vocab_size: int,
    new_to_old: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[Any, ...]]:
    """Return shared read-only `(new_to_old, k_word, k_bit, vocab_sig)` to keep cached helpers `<= 4 MiB`."""
    vsz = int(vocab_size)
    sig = _compute_vocab_sig(vsz, new_to_old)
    with _VOCAB_ARRAY_LOCK:
        cached = _VOCAB_ARRAY_CACHE.get(sig)
        if cached is not None:
            _VOCAB_ARRAY_CACHE.move_to_end(sig)
            c_n2o, c_kw, c_kb = cached
            if new_to_old is None:
                return c_n2o, c_kw, c_kb, sig
            arr = np.asarray(new_to_old, dtype=np.int32)
            return arr, c_kw, c_kb, sig

    if new_to_old is None:
        n2o = np.arange(vsz, dtype=np.int32)
        n2o.setflags(write=False)
    else:
        n2o = np.ascontiguousarray(new_to_old, dtype=np.int32)

    if n2o.size > 0 and int(n2o.min()) >= 0 and int(n2o.max() >> 5) <= 65535:
        k_word = (n2o >> 5).astype(np.uint16)
    elif n2o.size > 0 and int(n2o.min()) >= 0:
        k_word = (n2o >> 5).astype(np.uint32)
    else:
        k_word = (n2o >> 5).astype(np.int32)
    k_bit = (n2o & 31).astype(np.uint8)
    k_word.setflags(write=False)
    k_bit.setflags(write=False)

    stored_n2o = n2o if new_to_old is None else n2o[:0]
    with _VOCAB_ARRAY_LOCK:
        _VOCAB_ARRAY_CACHE[sig] = (stored_n2o, k_word, k_bit)
        _VOCAB_ARRAY_CACHE.move_to_end(sig)
        while len(_VOCAB_ARRAY_CACHE) > _MAX_VOCAB_ARRAY_CACHE:
            _VOCAB_ARRAY_CACHE.popitem(last=False)

    return (n2o if new_to_old is None else np.asarray(new_to_old, dtype=np.int32)), k_word, k_bit, sig


class WhitespaceProfile:
    """Precomputed per-token JSON leading-whitespace lengths and lazy `uint32` exclusion bitmasks.

    Costs `~512 KiB` (`uint16[262144]`) plus `32 KiB` per distinct remaining-run bitmask lazily,
    preventing infinite indentation runaway in flexible JSON without expanding compiled grammars
    (contrast XGrammar `max_whitespace_cnt=32` inflating 262K grammars from `0.3 MiB` to `1.2 GiB`).
    """

    def __init__(self, ltok: Any) -> None:
        self.ltok = ltok
        vocab_size = int(ltok.vocab_size)
        self.vocab_size = vocab_size
        self.words = (vocab_size + 31) // 32
        used = vocab_size % 32
        self.last_word_mask = np.uint32(0xFFFFFFFF if used == 0 else ((1 << used) - 1))

        leading = np.zeros(vocab_size, dtype=np.uint16)
        decode_bytes = ltok.decode_bytes
        ws = _JSON_WS_BYTES
        for tid in range(vocab_size):
            raw = decode_bytes([tid])
            if raw and raw[0] in ws:
                cnt = 0
                for b in raw:
                    if b in ws:
                        cnt += 1
                    else:
                        break
                leading[tid] = min(cnt, 65535)
        leading.setflags(write=False)
        self.leading_ws = leading
        self._mask_lock = threading.Lock()
        self._exceed_masks: dict[int, np.ndarray] = {}

    def token_bytes(self, token_id: int) -> bytes:
        if 0 <= token_id < self.vocab_size:
            return bytes(self.ltok.decode_bytes([int(token_id)]))
        return b""

    def exceeding_mask(self, remaining: int) -> np.ndarray:
        """Return `uint32[words]` bitmask with bit `tid` set iff `leading_ws[tid] > remaining`."""
        rem = max(0, int(remaining))
        with self._mask_lock:
            cached = self._exceed_masks.get(rem)
            if cached is not None:
                return cached
        bad_ids = np.flatnonzero(self.leading_ws > rem).astype(np.int64)
        mask = np.zeros(self.words, dtype=np.uint32)
        if bad_ids.size > 0:
            np.bitwise_or.at(mask, bad_ids >> 5, np.uint32(1) << (bad_ids & 31).astype(np.uint32))
        mask.setflags(write=False)
        with self._mask_lock:
            self._exceed_masks[rem] = mask
        return mask

    @property
    def cached_mask_bytes(self) -> int:
        with self._mask_lock:
            return int(self.leading_ws.nbytes) + sum(int(m.nbytes) for m in self._exceed_masks.values())


def get_whitespace_profile(ltok: Any) -> WhitespaceProfile:
    """Return process-cached `WhitespaceProfile` for `ltok`."""
    key = (id(ltok), int(ltok.vocab_size))
    with _PROFILE_CACHE_LOCK:
        prof = _PROFILE_CACHE.get(key)
        if prof is not None and prof.ltok is ltok:
            _PROFILE_CACHE.move_to_end(key)
            return prof
    prof = WhitespaceProfile(ltok)
    with _PROFILE_CACHE_LOCK:
        _PROFILE_CACHE[key] = prof
        _PROFILE_CACHE.move_to_end(key)
        while len(_PROFILE_CACHE) > _MAX_PROFILE_CACHE:
            _PROFILE_CACHE.popitem(last=False)
    return prof


class WhitespaceGuard:
    """Tracks inter-token JSON whitespace runs (ignoring strings) and caps consecutive whitespace at `limit`."""

    _HISTORY_LIMIT = 256

    def __init__(self, limit: int, profile: WhitespaceProfile, *, fail_open: bool = True) -> None:
        if int(limit) <= 0:
            raise ValueError(f"WhitespaceGuard limit must be positive, got {limit}")
        self.limit = int(limit)
        self.profile = profile
        self.fail_open = bool(fail_open)
        self.in_string = False
        self.escaped = False
        self.run = 0
        self._history: list[tuple[bool, bool, int]] = []

    def reset(self) -> None:
        self.in_string = False
        self.escaped = False
        self.run = 0
        self._history.clear()

    def deep_copy(self) -> WhitespaceGuard:
        """Return an independent copy preserving whitespace-run, string/escape, and rollback history state."""
        cloned = type(self)(self.limit, self.profile, fail_open=self.fail_open)
        cloned.in_string = self.in_string
        cloned.escaped = self.escaped
        cloned.run = self.run
        cloned._history = list(self._history)
        return cloned

    def _advance_bytes(
        self,
        raw: bytes,
        in_string: bool,
        escaped: bool,
        run: int,
    ) -> tuple[bool, bool, int]:
        return _advance_ws_bytes(raw, in_string, escaped, run)

    def accept(self, token_id: int) -> None:
        self._history.append((self.in_string, self.escaped, self.run))
        if len(self._history) > self._HISTORY_LIMIT:
            del self._history[: len(self._history) - self._HISTORY_LIMIT]
        raw = self.profile.token_bytes(int(token_id))
        self.in_string, self.escaped, self.run = self._advance_bytes(raw, self.in_string, self.escaped, self.run)

    def accept_many(self, token_ids: Sequence[int]) -> None:
        for tid in token_ids:
            self.accept(int(tid))

    def can_rollback(self, count: int) -> bool:
        n = int(count)
        return n <= 0 or n <= len(self._history)

    def rollback(self, count: int) -> bool:
        n = int(count)
        if n <= 0:
            return True
        if n > len(self._history):
            return False
        self.in_string, self.escaped, self.run = self._history[-n]
        del self._history[-n:]
        return True

    def would_exceed(self, token_id: int) -> bool:
        if self.in_string:
            return False
        tid = int(token_id)
        if not (0 <= tid < self.profile.vocab_size):
            return False
        remaining = max(0, self.limit - self.run)
        return int(self.profile.leading_ws[tid]) > remaining

    def would_exceed_sequence(self, token_ids: Sequence[int]) -> bool:
        if not token_ids:
            return False
        if len(token_ids) == 1:
            return self.would_exceed(int(token_ids[0]))
        in_str, esc, run = self.in_string, self.escaped, self.run
        lim = self.limit
        lead = self.profile.leading_ws
        vsz = self.profile.vocab_size
        for tid_raw in token_ids:
            tid = int(tid_raw)
            if not in_str and 0 <= tid < vsz and int(lead[tid]) > max(0, lim - run):
                return True
            in_str, esc, run = self._advance_bytes(self.profile.token_bytes(tid), in_str, esc, run)
        return False

    def restrict_mask_u32(self, mask_u32: np.ndarray) -> bool:
        """Clear tokens that would exceed `limit` from `mask_u32` in place, unless that leaves zero survivors."""
        if self.in_string:
            return False
        remaining = max(0, self.limit - self.run)
        blocked = self.profile.exceeding_mask(remaining)
        n_words = min(len(mask_u32), len(blocked))
        if n_words == 0:
            return False
        survivors = mask_u32[:n_words] & (~blocked[:n_words])
        if n_words == self.profile.words:
            survivors[n_words - 1] &= self.profile.last_word_mask
        if not bool(np.any(survivors != 0)):
            if self.fail_open:
                return False
            mask_u32[:n_words] = 0
            return True
        mask_u32[:n_words] = survivors
        return True


class WhitespaceGuardedMatcher:
    """Drop-in `LLMatcher` wrapper applying `WhitespaceGuard` to token validation and bitmasks."""

    __slots__ = ("_inner", "_guard")

    def __init__(self, inner: Any, guard: WhitespaceGuard) -> None:
        self._inner = inner
        self._guard = guard

    @property
    def whitespace_guard(self) -> WhitespaceGuard:
        return self._guard

    def validate_tokens(self, tokens: Sequence[int]) -> bool:
        toks = [int(t) for t in tokens]
        if not toks:
            return True
        vsz = self._guard.profile.vocab_size
        if any(t < 0 or t >= vsz for t in toks):
            return False
        if self._guard.would_exceed_sequence(toks):
            return False
        raw = self._inner.validate_tokens(toks)
        if isinstance(raw, bool):
            return raw
        return int(raw) == len(toks)

    def try_consume_tokens(self, tokens: Sequence[int]) -> int:
        toks = [int(t) for t in tokens]
        if not toks:
            return 0
        vsz = self._guard.profile.vocab_size
        if len(toks) == 1:
            t0 = toks[0]
            if t0 < 0 or t0 >= vsz or self._guard.would_exceed(t0):
                return 0
            n = int(self._inner.try_consume_tokens(toks))
            if n == 1:
                self._guard.accept(t0)
            return n
        # Multi-token: single-pass prefix scan caching intermediate states so accepted tokens
        # do not invoke `_advance_bytes` a second time.
        guard = self._guard
        in_str, esc, run = guard.in_string, guard.escaped, guard.run
        lim = guard.limit
        lead = guard.profile.leading_ws
        tok_bytes = guard.profile.token_bytes
        adv = guard._advance_bytes
        states: list[tuple[bool, bool, int]] = [(in_str, esc, run)]
        allowed_len = 0
        for tid in toks:
            if tid < 0 or tid >= vsz:
                break
            if not in_str and int(lead[tid]) > max(0, lim - run):
                break
            in_str, esc, run = adv(tok_bytes(tid), in_str, esc, run)
            states.append((in_str, esc, run))
            allowed_len += 1
        if allowed_len == 0:
            return 0
        n = int(self._inner.try_consume_tokens(toks[:allowed_len]))
        if n > 0:
            eff_n = min(n, allowed_len)
            hist = guard._history
            hist.extend(states[:eff_n])
            if len(hist) > guard._HISTORY_LIMIT:
                del hist[: len(hist) - guard._HISTORY_LIMIT]
            guard.in_string, guard.escaped, guard.run = states[eff_n]
        return n

    def consume_token(self, tok_id: int) -> bool:
        tid = int(tok_id)
        ok = consume_tokens_non_poisoning(
            self._inner,
            [tid],
            allow_guard_fail_open=True,
            vocab_size=self._guard.profile.vocab_size,
        )
        if ok:
            self._guard.accept(tid)
        return ok

    def consume_tokens(self, tokens: Sequence[int]) -> bool:
        toks = [int(t) for t in tokens]
        if not toks:
            return True
        ok = consume_tokens_non_poisoning(
            self._inner,
            toks,
            allow_guard_fail_open=True,
            vocab_size=self._guard.profile.vocab_size,
        )
        if ok:
            self._guard.accept_many(toks)
        return ok

    def can_rollback(self, count: int) -> bool:
        n = int(count)
        if n <= 0:
            return True
        guard_can = getattr(self._guard, "can_rollback", None)
        if callable(guard_can):
            if not guard_can(n):
                return False
        elif n > len(self._guard._history):
            return False
        inner_can = getattr(self._inner, "can_rollback", None)
        if callable(inner_can) and not inner_can(n):
            return False
        return True

    def rollback(self, count: int) -> bool:
        n = int(count)
        if n <= 0:
            return True
        if not self.can_rollback(n):
            return False
        if self._inner.rollback(n) is False:
            return False
        return self._guard.rollback(n) is not False

    def compute_ff_tokens(self) -> list[int]:
        return list(self._inner.compute_ff_tokens())

    def unsafe_compute_mask_ptr(self, ptr: int, nbytes: int) -> None:
        self._inner.unsafe_compute_mask_ptr(ptr, nbytes)
        n_words = int(nbytes) // 4
        if n_words > 0:
            c_arr = (ctypes.c_uint32 * n_words).from_address(int(ptr))
            mask_view = np.ctypeslib.as_array(c_arr)
            self._guard.restrict_mask_u32(mask_view)

    def compute_bitmask(self) -> bytes:
        vsz = self._guard.profile.vocab_size
        words = np.zeros(vsz // 32 + 1, dtype=np.uint32)
        self.unsafe_compute_mask_ptr(words.ctypes.data, ((vsz + 31) // 32) * 4)
        return words.tobytes()

    def compute_logit_bias(self) -> bytes:
        vsz = self._guard.profile.vocab_size
        bits = np.unpackbits(np.frombuffer(self.compute_bitmask(), np.uint8), bitorder="little")
        return (bits[:vsz] * 200).tobytes()

    def is_stopped(self) -> bool:
        return bool(self._inner.is_stopped())

    def is_accepting(self) -> bool:
        return bool(self._inner.is_accepting())

    def reset(self) -> bool:
        if self._inner.reset() is False:
            return False
        self._guard.reset()
        return True

    def deep_copy(self) -> WhitespaceGuardedMatcher:
        """Return an independent `WhitespaceGuardedMatcher` cloning both `_inner` and `_guard`."""
        inner_copy = self._inner.deep_copy() if self._inner is not None else None
        return type(self)(inner_copy, self._guard.deep_copy())

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def normalize_json_schema(schema: str | dict[str, Any]) -> str:
    if isinstance(schema, str):
        return schema
    return json.dumps(schema, ensure_ascii=False)


_UNORDERED_ANNOTATION_KEYS: frozenset[str] = frozenset(
    (
        "$comment",
        "title",
        "description",
        "default",
        "examples",
        "readOnly",
        "writeOnly",
        "deprecated",
    )
)
_UNORDERED_DEF_KEYS: frozenset[str] = frozenset(("$defs", "definitions"))
_UNORDERED_ROOT_ONLY_KEYS: frozenset[str] = _UNORDERED_DEF_KEYS | frozenset(
    ("$schema", "$id", "$vocabulary")
)
_UNORDERED_FORBIDDEN_NESTED_KEYS: frozenset[str] = _UNORDERED_ROOT_ONLY_KEYS | frozenset(
    ("$anchor", "$dynamicAnchor", "$dynamicRef", "$recursiveAnchor", "$recursiveRef")
)
_UNORDERED_PAYLOAD_KEYS: frozenset[str] = frozenset(
    ("const", "enum", "default", "examples", "dependentRequired", "x-guidance")
)
_UNORDERED_SCHEMA_MAP_KEYS: frozenset[str] = frozenset(
    ("properties", "patternProperties", "dependentSchemas", "$defs", "definitions", "dependencies")
)
_UNORDERED_REGEX_META: frozenset[str] = frozenset(r".^$*+?{}[]|()\\")
_UNORDERED_OBJECT_KEYS: frozenset[str] = _UNORDERED_ANNOTATION_KEYS | frozenset(
    ("type", "properties", "required", "additionalProperties")
)
_UNORDERED_ARRAY_KEYS: frozenset[str] = _UNORDERED_ANNOTATION_KEYS | frozenset(
    ("type", "items", "minItems", "maxItems")
)
_UNORDERED_ANYOF_KEYS: frozenset[str] = _UNORDERED_ANNOTATION_KEYS | frozenset(("anyOf",))
_UNORDERED_REF_KEYS: frozenset[str] = _UNORDERED_ANNOTATION_KEYS | frozenset(("$ref",))
_UNORDERED_CONST_KEYS: frozenset[str] = _UNORDERED_ANNOTATION_KEYS | frozenset(("const", "type"))


class _AbortUnorderedLowering(Exception):
    """Internal control-flow signal to abort lowering and fall back to `JsonCompiler`."""


def _lark_string_literal(text: str) -> str:
    """Encode `text` as an `llguidance` Lark double-quoted string literal."""
    # `llguidance` 1.9.1's Lark lexer rejects raw ASCII DEL (`\x7f`) inside string literals.
    return json.dumps(text, ensure_ascii=False).replace("\x7f", "\\u007f")


def _decode_json_pointer_token(token: str) -> str:
    return token.replace("~1", "/").replace("~0", "~")


def _resolve_local_schema_ref(ref: str, root: dict[str, Any]) -> dict[str, Any] | None:
    """Resolve `#/$defs/...` or `#/definitions/...` against `root`, returning `None` if absent."""
    if ref.startswith("#/$defs/"):
        container_key = "$defs"
        rest = ref[len("#/$defs/") :]
    elif ref.startswith("#/definitions/"):
        container_key = "definitions"
        rest = ref[len("#/definitions/") :]
    else:
        return None
    if not rest:
        return None
    cur: Any = root.get(container_key)
    for part in rest.split("/"):
        if not isinstance(cur, dict):
            return None
        key = _decode_json_pointer_token(part)
        if key not in cur:
            return None
        cur = cur[key]
    return cur if isinstance(cur, dict) else None


def _check_finite_json_values(val: Any) -> None:
    """Abort lowering when a stripped annotation or pruned value contains `NaN` or `Inf`."""
    stack: list[Any] = [val]
    seen_ids: set[int] = set()
    while stack:
        cur = stack.pop()
        if isinstance(cur, float):
            if not math.isfinite(cur):
                raise _AbortUnorderedLowering()
        elif isinstance(cur, dict):
            cid = id(cur)
            if cid not in seen_ids:
                seen_ids.add(cid)
                stack.extend(cur.values())
        elif isinstance(cur, list):
            cid = id(cur)
            if cid not in seen_ids:
                seen_ids.add(cid)
                stack.extend(cur)


def _scan_schema_subtree(
    node: Any,
    out_refs: set[str],
    *,
    forbid_scoped_keys: bool = True,
) -> None:
    """Collect `$ref` targets within a subschema, skipping payload values and map keys.

    When `forbid_scoped_keys=True`, aborts lowering if any nested subschema carries scoping or
    definition-container keywords (`$defs`, `definitions`, `$id`, `$vocabulary`, `$anchor`,
    `$dynamicAnchor`, `$dynamicRef`, `$recursiveAnchor`, `$recursiveRef`, `$schema`).
    """
    stack: list[Any] = [node]
    seen_ids: set[int] = set()
    while stack:
        cur = stack.pop()
        if not isinstance(cur, dict):
            continue
        cid = id(cur)
        if cid in seen_ids:
            continue
        seen_ids.add(cid)
        if forbid_scoped_keys and (cur.keys() & _UNORDERED_FORBIDDEN_NESTED_KEYS):
            raise _AbortUnorderedLowering()
        if "$ref" in cur:
            ref_val = cur["$ref"]
            if not isinstance(ref_val, str):
                raise _AbortUnorderedLowering()
            out_refs.add(ref_val)
        for k, v in cur.items():
            if k == "$ref":
                continue
            if k in _UNORDERED_PAYLOAD_KEYS:
                if k in ("default", "examples"):
                    _check_finite_json_values(v)
                continue
            if k in _UNORDERED_SCHEMA_MAP_KEYS:
                if isinstance(v, dict):
                    for sv in v.values():
                        if isinstance(sv, dict):
                            stack.append(sv)
                continue
            if isinstance(v, dict):
                stack.append(v)
            elif isinstance(v, list):
                for item in v:
                    if isinstance(item, dict):
                        stack.append(item)


def _format_lark_repeated(
    elem: str,
    min_items: int,
    max_items: int | None,
    *,
    isep: str,
    empty: str,
    open_tok: str,
    close_tok: str,
) -> str:
    """Emit a Lark alternation matching `min_items..max_items` occurrences of atomic rule `elem`."""
    if max_items == 0:
        return empty
    if max_items is not None:
        hi = max_items - 1
        if min_items == 0:
            body = elem if hi == 0 else f"{elem} ({isep} {elem})~0..{hi}"
            return f"{empty} | {open_tok} {body} {close_tok}"
        lo = min_items - 1
        if hi == 0:
            body = elem
        elif lo == hi:
            body = f"{elem} ({isep} {elem})~{lo}"
        else:
            body = f"{elem} ({isep} {elem})~{lo}..{hi}"
        return f"{open_tok} {body} {close_tok}"
    if min_items == 0:
        return f"{empty} | {open_tok} {elem} ({isep} {elem})* {close_tok}"
    if min_items == 1:
        return f"{open_tok} {elem} ({isep} {elem})* {close_tok}"
    return f"{open_tok} {elem} ({isep} {elem})~{min_items - 1} ({isep} {elem})* {close_tok}"


_B36_DIGITS: str = "0123456789abcdefghijklmnopqrstuvwxyz"


def _to_base36(n: int) -> str:
    if n < 36:
        return _B36_DIGITS[n]
    parts: list[str] = []
    cur = n
    while cur:
        cur, rem = divmod(cur, 36)
        parts.append(_B36_DIGITS[rem])
    return "".join(reversed(parts))


def _value_matches_json_type(val: Any, schema_type: str) -> bool:
    if schema_type == "string":
        return isinstance(val, str)
    if schema_type == "integer":
        return (isinstance(val, int) and not isinstance(val, bool)) or (
            isinstance(val, float) and math.isfinite(val) and val.is_integer()
        )
    if schema_type == "number":
        return (isinstance(val, int) and not isinstance(val, bool)) or (
            isinstance(val, float) and math.isfinite(val)
        )
    if schema_type == "boolean":
        return isinstance(val, bool)
    if schema_type == "null":
        return val is None
    if schema_type == "array":
        return isinstance(val, list)
    if schema_type == "object":
        return isinstance(val, dict)
    return True


def _is_provably_unsatisfiable_schema(subschema: dict[str, Any]) -> bool:
    """Return True when a schema node is trivially unsatisfiable (e.g. `type: array` with string-only `enum`)."""
    schema_type = subschema.get("type")
    if "enum" in subschema and isinstance(subschema["enum"], list):
        vals = subschema["enum"]
        _check_finite_json_values(vals)
        if not vals:
            return True
        if isinstance(schema_type, str) and not any(_value_matches_json_type(v, schema_type) for v in vals):
            return True
    if "const" in subschema and isinstance(schema_type, str):
        _check_finite_json_values(subschema["const"])
        if not _value_matches_json_type(subschema["const"], schema_type):
            return True
    return False


class _UnorderedLarkBuilder:
    """Lowers closed JSON Schema objects to hybrid `2^k` subset-DFA Lark + `%json` leaf rules."""

    def __init__(
        self,
        root: dict[str, Any],
        *,
        whitespace_flexible: bool,
        key_separator: str,
        item_separator: str,
        max_exact_keys: int,
        max_total_states: int,
    ) -> None:
        self.root = root
        self.ws_flex = bool(whitespace_flexible)
        self.key_sep = key_separator
        self.item_sep = item_separator
        self.max_exact_keys = int(max_exact_keys)
        self.max_total_states = int(max_total_states)
        self.root_defs = root.get("$defs") if isinstance(root.get("$defs"), dict) else None
        self.root_definitions = root.get("definitions") if isinstance(root.get("definitions"), dict) else None

        self.rules: list[str] = []
        self.leaf_cache: dict[str, str] = {}
        self.ref_cache: dict[str, tuple[str | None, bool]] = {}
        self.visiting: set[str] = set()
        self.next_id = 0
        self.total_states = 0
        self.used_c = False
        self.used_d = False

        if self.ws_flex:
            self.lb = '"{" W'
            self.rb = 'W "}"'
            self.empty_obj = '"{" W "}"'
            self.lbr = '"[" W'
            self.rbr = 'W "]"'
            self.empty_arr = '"[" W "]"'
        else:
            # Keep every JSON delimiter as a separate Lark terminal matching `llguidance`'s `%json`
            # lexeme boundaries; fusing `"{"` with `"\"key\""` or `"\"key\""` with `":"` causes
            # `llguidance` 1.9.1's greedy lexer to shadow competing `%json` `anyOf` branches.
            self.lb = '"{"'
            self.rb = '"}"'
            self.empty_obj = '"{" "}"'
            self.lbr = '"["'
            self.rbr = '"]"'
            self.empty_arr = '"[" "]"'
            self._isep_lit = _lark_string_literal(self.item_sep)
            self._ksep_lit = _lark_string_literal(self.key_sep)

    def _fresh(self) -> str:
        idx = self.next_id
        self.next_id += 1
        return _to_base36(idx)

    def _isep(self) -> str:
        if self.ws_flex:
            self.used_c = True
            return "c"
        return self._isep_lit

    def _ksep(self) -> str:
        if self.ws_flex:
            self.used_d = True
            return "d"
        return self._ksep_lit

    def _charge_states(self, count: int) -> None:
        self.total_states += count
        if self.total_states > self.max_total_states:
            raise _AbortUnorderedLowering()

    def _pure_string_const(self, subschema: dict[str, Any]) -> str | None:
        if (
            "const" in subschema
            and type(subschema["const"]) is str
            and "\x7f" not in subschema["const"]
            and subschema.keys() <= _UNORDERED_CONST_KEYS
            and ("type" not in subschema or subschema["type"] == "string")
        ):
            return json.dumps(subschema["const"], ensure_ascii=False)
        return None

    def _kv_rhs(self, key: str, val_expr: str) -> str:
        json_key = json.dumps(key, ensure_ascii=False)
        return f"{_lark_string_literal(json_key)} {self._ksep()} {val_expr}"

    def _attach_reachable_defs(self, subschema: dict[str, Any], leaf_obj: dict[str, Any]) -> None:
        if "$defs" in leaf_obj or "definitions" in leaf_obj:
            raise _AbortUnorderedLowering()
        refs: set[str] = set()
        _scan_schema_subtree(subschema, refs, forbid_scoped_keys=True)
        if not refs:
            return
        need_defs: dict[str, Any] = {}
        need_definitions: dict[str, Any] = {}
        queue = list(refs)
        seen: set[str] = set()
        while queue:
            ref = queue.pop()
            if ref in seen:
                continue
            seen.add(ref)
            if ref.startswith("#/$defs/"):
                rest = ref[len("#/$defs/") :]
                container = self.root_defs
                target_map = need_defs
            elif ref.startswith("#/definitions/"):
                rest = ref[len("#/definitions/") :]
                container = self.root_definitions
                target_map = need_definitions
            else:
                # Reject root `#`, `#/properties/...`, anchor refs, and external/relative URIs
                # so they never silently rebind to the promoted `%json` leaf root.
                raise _AbortUnorderedLowering()
            if not rest or container is None or _resolve_local_schema_ref(ref, self.root) is None:
                raise _AbortUnorderedLowering()
            # Copy the enclosing top-level def entry (which also covers nested pointers like
            # `#/$defs/A/properties/sub`) and scan it transitively for forbidden keys/refs.
            name = _decode_json_pointer_token(rest.split("/", 1)[0])
            if name not in container:
                raise _AbortUnorderedLowering()
            if name not in target_map:
                target = container[name]
                if not isinstance(target, dict):
                    raise _AbortUnorderedLowering()
                target_map[name] = target
                sub_refs: set[str] = set()
                _scan_schema_subtree(target, sub_refs, forbid_scoped_keys=True)
                queue.extend(sub_refs - seen)
        if need_defs:
            leaf_obj["$defs"] = need_defs
        if need_definitions:
            leaf_obj["definitions"] = need_definitions

    def _leaf(self, subschema: dict[str, Any]) -> str:
        raw_const = self._pure_string_const(subschema)
        if raw_const is not None:
            if "default" in subschema:
                _check_finite_json_values(subschema["default"])
            if "examples" in subschema:
                _check_finite_json_values(subschema["examples"])
            return _lark_string_literal(raw_const)
        # Strip pure non-scoping annotation keys for leaf deduplication across identical property types.
        leaf_obj = {k: v for k, v in subschema.items() if k not in _UNORDERED_ANNOTATION_KEYS}
        if leaf_obj.keys() & _UNORDERED_FORBIDDEN_NESTED_KEYS:
            raise _AbortUnorderedLowering()
        # Always scan `$ref`s and nested scoping keys even when root defines no `$defs`/`definitions`.
        self._attach_reachable_defs(subschema, leaf_obj)
        # Never inherit nested `"x-guidance"` keys (e.g. `coerce_one_of`, `whitespace_pattern`,
        # `json_allow_general_unicode_escapes`, `json_allowed_escapes`): `JsonCompiler` ignores them
        # on subschemas, so copying them into a promoted `%json` leaf root would silently activate them.
        leaf_obj["x-guidance"] = {
            "whitespace_flexible": self.ws_flex,
            "key_separator": self.key_sep,
            "item_separator": self.item_sep,
        }
        try:
            leaf_json = json.dumps(leaf_obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace(
                "\x7f", "\\u007f"
            )
        except (TypeError, ValueError) as exc:
            raise _AbortUnorderedLowering() from exc
        cached = self.leaf_cache.get(leaf_json)
        if cached is not None:
            return cached
        name = f"l{_to_base36(len(self.leaf_cache))}"
        self.leaf_cache[leaf_json] = name
        self.rules.append(f"{name}:%json {leaf_json}")
        return name

    def _allowed(self, base: frozenset[str], is_root: bool) -> frozenset[str]:
        return (base | _UNORDERED_ROOT_ONLY_KEYS) if is_root else base

    def _lower_node(self, node: dict[str, Any], depth: int, *, is_root: bool = False) -> tuple[str | None, bool]:
        if depth > _MAX_UNORDERED_DEPTH:
            raise _AbortUnorderedLowering()
        if not isinstance(node, dict):
            return None, False
        keys = node.keys()
        if not is_root and (keys & _UNORDERED_FORBIDDEN_NESTED_KEYS):
            raise _AbortUnorderedLowering()
        if "default" in node:
            _check_finite_json_values(node["default"])
        if "examples" in node:
            _check_finite_json_values(node["examples"])

        if "$ref" in node:
            ref = node["$ref"]
            if not isinstance(ref, str) or not (ref.startswith("#/$defs/") or ref.startswith("#/definitions/")):
                raise _AbortUnorderedLowering()
            if not (keys <= self._allowed(_UNORDERED_REF_KEYS, is_root)):
                return None, False
            if ref in self.visiting:
                raise _AbortUnorderedLowering()
            cached = self.ref_cache.get(ref)
            if cached is not None:
                return cached
            target = _resolve_local_schema_ref(ref, self.root)
            if target is None:
                raise _AbortUnorderedLowering()
            self.visiting.add(ref)
            try:
                expr, changed = self._lower_node(target, depth + 1)
            finally:
                self.visiting.remove(ref)
            if not changed or expr is None:
                res: tuple[str | None, bool] = (None, False)
            else:
                g_name = f"g{self._fresh()}"
                self.rules.append(f"{g_name}:{expr}")
                res = (g_name, True)
            self.ref_cache[ref] = res
            return res

        if "anyOf" in node:
            if not (keys <= self._allowed(_UNORDERED_ANYOF_KEYS, is_root)):
                return None, False
            branches = node["anyOf"]
            if not isinstance(branches, list) or not branches or not all(isinstance(b, dict) for b in branches):
                return None, False
            lowered = [self._lower_node(b, depth + 1) for b in branches]
            if not any(ch for _, ch in lowered):
                return None, False
            alts = [expr if (ch and expr is not None) else self._leaf(b) for b, (expr, ch) in zip(branches, lowered)]
            if len(alts) == 1:
                return alts[0], True
            y_name = f"y{self._fresh()}"
            self.rules.append(f"{y_name}:" + "|".join(alts))
            return y_name, True

        schema_type = node.get("type")
        if schema_type == "array":
            if not (keys <= self._allowed(_UNORDERED_ARRAY_KEYS, is_root)):
                return None, False
            items = node.get("items")
            if not isinstance(items, dict):
                return None, False
            min_items = node.get("minItems", 0)
            max_items = node.get("maxItems")
            if isinstance(min_items, bool) or not isinstance(min_items, int) or min_items < 0:
                return None, False
            if max_items is not None:
                if isinstance(max_items, bool) or not isinstance(max_items, int) or max_items < min_items:
                    return None, False
                if max_items == 0:
                    return None, False
                if max_items > _MAX_UNORDERED_ARRAY_REPEAT:
                    return None, False
            if min_items > _MAX_UNORDERED_ARRAY_REPEAT:
                return None, False
            item_expr, changed = self._lower_node(items, depth + 1)
            if not changed or item_expr is None:
                return None, False
            a_name = f"a{self._fresh()}"
            isep = self._isep() if (max_items is None or max_items > 1) else ""
            rhs = _format_lark_repeated(
                item_expr,
                min_items,
                max_items,
                isep=isep,
                empty=self.empty_arr,
                open_tok=self.lbr,
                close_tok=self.rbr,
            )
            self.rules.append(f"{a_name}:{rhs}")
            return a_name, True

        if schema_type == "object":
            if node.get("additionalProperties") is not False:
                return None, False
            if not (keys <= self._allowed(_UNORDERED_OBJECT_KEYS, is_root)):
                return None, False
            props = node.get("properties")
            if not isinstance(props, dict) or not props:
                return None, False
            if not all(isinstance(pk, str) and isinstance(pv, dict) for pk, pv in props.items()):
                return None, False
            raw_req = node.get("required", [])
            if not isinstance(raw_req, list) or not all(isinstance(rk, str) for rk in raw_req):
                return None, False
            req_set = set(raw_req)
            if not req_set.issubset(props.keys()):
                return None, False
            # Drop optional properties that are provably unsatisfiable (matching `JsonCompiler`, which
            # prunes unsatisfiable optional fields rather than rejecting an enclosing `%json` leaf).
            prop_keys: list[str] = []
            for pk, pv in props.items():
                if pv.keys() & _UNORDERED_FORBIDDEN_NESTED_KEYS:
                    raise _AbortUnorderedLowering()
                if _is_provably_unsatisfiable_schema(pv):
                    if pk in req_set:
                        return None, False
                    pruned_refs: set[str] = set()
                    _scan_schema_subtree(pv, pruned_refs, forbid_scoped_keys=True)
                    if pruned_refs:
                        raise _AbortUnorderedLowering()
                    continue
                prop_keys.append(pk)
            k = len(prop_keys)
            if k == 0:
                return None, False

            if k == 1:
                only_k = prop_keys[0]
                child_expr, changed = self._lower_node(props[only_k], depth + 1)
                if not changed or child_expr is None:
                    return None, False
                o_name = f"o{self._fresh()}"
                kv = f"{self.lb} {self._kv_rhs(only_k, child_expr)} {self.rb}"
                if only_k in req_set:
                    self.rules.append(f"{o_name}:{kv}")
                else:
                    self.rules.append(f"{o_name}:{self.empty_obj}|{kv}")
                return o_name, True

            if k <= self.max_exact_keys:
                self._charge_states(1 << k)
            else:
                if k > _MAX_UNORDERED_LOOP_KEYS:
                    return None, False
                self._charge_states(k)

            isep = self._isep()
            o_name = f"o{self._fresh()}"
            if k == 2 and k <= self.max_exact_keys:
                k0, k1 = prop_keys[0], prop_keys[1]
                c0, ch0 = self._lower_node(props[k0], depth + 1)
                c1, ch1 = self._lower_node(props[k1], depth + 1)
                v0 = c0 if (ch0 and c0 is not None) else self._leaf(props[k0])
                v1 = c1 if (ch1 and c1 is not None) else self._leaf(props[k1])
                kv0 = self._kv_rhs(k0, v0)
                kv1 = self._kv_rhs(k1, v1)
                req0 = k0 in req_set
                req1 = k1 in req_set
                alts: list[str] = []
                if not req0 and not req1:
                    alts.append(self.empty_obj)
                alts.append(f"{self.lb} {kv0} {isep} {kv1} {self.rb}")
                alts.append(f"{self.lb} {kv1} {isep} {kv0} {self.rb}")
                if not req1:
                    alts.append(f"{self.lb} {kv0} {self.rb}")
                if not req0:
                    alts.append(f"{self.lb} {kv1} {self.rb}")
                self.rules.append(f"{o_name}:" + "|".join(alts))
                return o_name, True

            p_names: list[str] = []
            q_names: list[str] = []
            for pk in prop_keys:
                child_expr, changed = self._lower_node(props[pk], depth + 1)
                val_expr = child_expr if (changed and child_expr is not None) else self._leaf(props[pk])
                fid = self._fresh()
                pn = f"p{fid}"
                qn = f"q{fid}"
                self.rules.append(f"{pn}:{self._kv_rhs(pk, val_expr)}")
                self.rules.append(f"{qn}:{isep} {pn}")
                p_names.append(pn)
                q_names.append(qn)

            if k <= self.max_exact_keys:
                req_mask = 0
                for i, pk in enumerate(prop_keys):
                    if pk in req_set:
                        req_mask |= 1 << i
                full = (1 << k) - 1
                state_ref: dict[int, str] = {}
                for mask in range(full - 1, 0, -1):
                    rem = full ^ mask
                    accepting = (mask & req_mask) == req_mask
                    if not accepting and (rem & (rem - 1)) == 0:
                        # Single remaining required key: inline `q_j` directly without emitting a rule.
                        state_ref[mask] = q_names[rem.bit_length() - 1]
                        continue
                    alts = [""] if accepting else []
                    bits = rem
                    while bits:
                        bit = bits & -bits
                        j = bit.bit_length() - 1
                        bits ^= bit
                        nm = mask | bit
                        alts.append(q_names[j] if nm == full else f"{q_names[j]} {state_ref[nm]}")
                    sn = f"s{self._fresh()}"
                    self.rules.append(f"{sn}:" + "|".join(alts))
                    state_ref[mask] = sn
                start_alts = [self.empty_obj] if req_mask == 0 else []
                for i in range(k):
                    start_alts.append(f"{self.lb} {p_names[i]} {state_ref[1 << i]} {self.rb}")
                self.rules.append(f"{o_name}:" + "|".join(start_alts))
                return o_name, True

            # `k > max_exact_keys`: bounded unordered KV loop enforcing `len(required) <= count <= k`
            # over declared keys (relaxes exact-once duplicate/required-set tracking to avoid `2^k` blowup).
            v_name = f"v{self._fresh()}"
            u_name = f"u{self._fresh()}"
            self.rules.append(f"{v_name}:" + "|".join(p_names))
            self.rules.append(f"{u_name}:" + "|".join(q_names))
            min_req = len(req_set)
            hi = k - 1
            if min_req == 0:
                rhs = f"{self.empty_obj}|{self.lb} {v_name} {u_name}~0..{hi} {self.rb}"
            elif min_req == 1:
                rhs = f"{self.lb} {v_name} {u_name}~0..{hi} {self.rb}"
            elif min_req == k:
                rhs = f"{self.lb} {v_name} {u_name}~{hi} {self.rb}"
            else:
                rhs = f"{self.lb} {v_name} {u_name}~{min_req - 1}..{hi} {self.rb}"
            self.rules.append(f"{o_name}:{rhs}")
            return o_name, True

        return None, False

    def build(self) -> str | None:
        if self.root_defs is None and "$defs" in self.root:
            return None
        if self.root_definitions is None and "definitions" in self.root:
            return None
        try:
            root_expr, changed = self._lower_node(self.root, 0, is_root=True)
        except _AbortUnorderedLowering:
            return None
        if not changed or root_expr is None:
            return None
        lines = [f"start:{root_expr}"]
        lines.extend(self.rules)
        if self.ws_flex:
            lines.append("W:/[ \\t\\n\\r]*/")
            if self.used_c:
                lines.append(f"c:W {_lark_string_literal(self.item_sep)} W")
            if self.used_d:
                lines.append(f"d:W {_lark_string_literal(self.key_sep)} W")
        return "\n".join(lines) + "\n"


def json_schema_to_unordered_lark(
    schema: str | dict[str, Any],
    *,
    whitespace_flexible: bool = False,
    key_separator: str = ":",
    item_separator: str = ",",
    max_exact_keys: int = DEFAULT_MAX_UNORDERED_EXACT_KEYS,
    max_total_states: int = DEFAULT_MAX_UNORDERED_DFA_STATES,
) -> str | None:
    """Lower closed multi-key JSON Schema objects to hybrid `2^k` subset-DFA Lark + `%json` leaves.

    Returns `None` when the schema contains no closed multi-key object (`k >= 2`), hits an
    unsupported root/container construct, uses non-`#/$defs/`/`#/definitions/` `$ref` targets or
    nested scoping/definition keywords (`$defs`, `definitions`, `$id`, `$vocabulary`, `$anchor`,
    `$dynamicAnchor`, `$schema`), cycles through `$ref`, exceeds nesting depth 16, exceeds
    `max_total_states`, contains non-finite numbers, or uses separator strings with regex
    metacharacters (signaling callers to fall back to `llguidance.JsonCompiler`).

    - Closed objects with `2 <= k <= max_exact_keys` emit an exact-once `2^k` bitmask subset DFA
      (every key appears at most once; every required key appears exactly once; all permutations accepted).
    - Closed objects with `max_exact_keys < k <= 128` emit a bounded unordered KV loop enforcing
      `len(required) <= count <= k` over declared property keys and value schemas (relaxing
      exact-once duplicate-key and required-set tracking above `max_exact_keys` to prevent
      exponential grammar blowup).
    - Every embedded `%json` leaf carries a fresh `"x-guidance"` dict with `whitespace_flexible`,
      `key_separator`, and `item_separator` (never promoting nested `"x-guidance"` options), plus
      transitively reachable root `$defs`/`definitions` when referencing `$ref`.
    """
    if isinstance(max_exact_keys, bool) or not isinstance(max_exact_keys, int) or max_exact_keys < 0:
        raise ValueError(f"max_exact_keys must be a non-negative integer, got {max_exact_keys!r}")
    if isinstance(max_total_states, bool) or not isinstance(max_total_states, int) or max_total_states < 0:
        raise ValueError(f"max_total_states must be a non-negative integer, got {max_total_states!r}")
    key_sep = str(key_separator)
    item_sep = str(item_separator)
    if any(ch in _UNORDERED_REGEX_META for ch in key_sep) or any(ch in _UNORDERED_REGEX_META for ch in item_sep):
        return None
    if isinstance(schema, str):
        def _reject_constant(_token: str) -> Any:
            raise ValueError("non-finite JSON constant")
        try:
            root = json.loads(schema, parse_constant=_reject_constant)
        except ValueError:
            return None
    else:
        root = schema
    if not isinstance(root, dict):
        return None
    return _UnorderedLarkBuilder(
        root,
        whitespace_flexible=bool(whitespace_flexible),
        key_separator=key_sep,
        item_separator=item_sep,
        max_exact_keys=max_exact_keys,
        max_total_states=max_total_states,
    ).build()


def _compile_json_schema_grammar(
    llguidance: Any,
    ltok: Any,
    schema_str: str,
    schema_obj: Any,
    *,
    separators: tuple[str, str],
    whitespace_flexible: bool,
    unordered_object_keys: bool,
    json_compiler: Any | None = None,
) -> tuple[Any, Any]:
    """Compile a JSON Schema (with optional unordered-key Lark lowering) and return `(gram, matcher)`."""
    if unordered_object_keys and isinstance(schema_obj, dict):
        item_sep, key_sep = separators
        lark = json_schema_to_unordered_lark(
            schema_obj,
            whitespace_flexible=bool(whitespace_flexible),
            key_separator=key_sep,
            item_separator=item_sep,
        )
        if lark is not None:
            try:
                # `LLMatcher(ltok, gram)` eagerly validates both Lark syntax and embedded `%json`
                # sub-grammars; passing `check=False` avoids compiling the grammar twice.
                gram = llguidance.LarkCompiler().compile(lark, check=False)
                matcher = llguidance.LLMatcher(ltok, gram)
                if not matcher.is_error():
                    return gram, matcher
            except (ValueError, RuntimeError):
                pass
    compiler = (
        json_compiler
        if json_compiler is not None
        else llguidance.JsonCompiler(
            separators=separators,
            whitespace_flexible=whitespace_flexible,
        )
    )
    gram = compiler.compile(schema_str)
    return gram, llguidance.LLMatcher(ltok, gram)


def validate_json_against_schema(
    val: Any,
    sch: dict[str, Any],
    root: dict[str, Any] | None = None,
    path: str = "$",
) -> None:
    """Lightweight recursive JSON Schema subset validator (object/array/string/int/num/bool/enum/$ref)."""
    eff_root = root if root is not None else sch
    if "$ref" in sch:
        ref = sch["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/$defs/"):
            raise ValueError(f"{path}: unsupported $ref {ref!r}")
        sch = eff_root["$defs"][ref[len("#/$defs/") :]]
    t = sch.get("type")
    if t == "object":
        if not isinstance(val, dict):
            raise ValueError(f"{path}: expected object, got {type(val).__name__}")
        for req in sch.get("required", []):
            if req not in val:
                raise ValueError(f"{path}: missing required key {req!r}")
        props = sch.get("properties", {})
        if sch.get("additionalProperties") is False:
            extra = set(val.keys()) - set(props.keys())
            if extra:
                raise ValueError(f"{path}: unexpected keys {sorted(extra)}")
        for k, v in val.items():
            if k in props:
                validate_json_against_schema(v, props[k], eff_root, f"{path}.{k}")
    elif t == "array":
        if not isinstance(val, list):
            raise ValueError(f"{path}: expected array, got {type(val).__name__}")
        if "maxItems" in sch and len(val) > sch["maxItems"]:
            raise ValueError(f"{path}: len {len(val)} > maxItems {sch['maxItems']}")
        if "items" in sch:
            for idx, item in enumerate(val):
                validate_json_against_schema(item, sch["items"], eff_root, f"{path}[{idx}]")
    elif t == "string":
        if not isinstance(val, str):
            raise ValueError(f"{path}: expected string, got {type(val).__name__}")
    elif t == "integer":
        if isinstance(val, bool) or not isinstance(val, int):
            raise ValueError(f"{path}: expected integer, got {type(val).__name__}")
        if "minimum" in sch and val < sch["minimum"]:
            raise ValueError(f"{path}: {val} < minimum {sch['minimum']}")
        if "maximum" in sch and val > sch["maximum"]:
            raise ValueError(f"{path}: {val} > maximum {sch['maximum']}")
    elif t == "number":
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise ValueError(f"{path}: expected number, got {type(val).__name__}")
    elif t == "boolean":
        if not isinstance(val, bool):
            raise ValueError(f"{path}: expected boolean, got {type(val).__name__}")
    elif t == "null":
        if val is not None:
            raise ValueError(f"{path}: expected null, got {type(val).__name__}")
    if "enum" in sch and val not in sch["enum"]:
        raise ValueError(f"{path}: {val!r} not in enum {sch['enum']}")


def safe_argmax_1d(logits_1d: Any) -> int:
    """Return `int(np.argmax(logits_1d))`, or `-1` when empty or any `NaN` entry is present."""
    arr = np.asarray(logits_1d)
    if arr.size == 0:
        return -1
    if np.issubdtype(arr.dtype, np.floating):
        best = int(np.argmax(arr))
        return -1 if bool(np.isnan(arr[best])) else best
    if np.issubdtype(arr.dtype, np.integer) or arr.dtype == np.bool_:
        return int(np.argmax(arr))
    if bool(np.isnan(arr).any()):
        return -1
    return int(np.argmax(arr))


def _sample_from_logits(
    logits_1d: np.ndarray,
    new_to_old: np.ndarray,
    *,
    temperature: float,
    top_p: float = 1.0,
    rng: np.random.Generator | None = None,
) -> int:
    if temperature <= 0.0:
        best = safe_argmax_1d(logits_1d)
        return int(new_to_old[best]) if best >= 0 else -1
    if bool(np.isnan(logits_1d).any()):
        return -1
    gen = rng if rng is not None else np.random.default_rng()
    eff_t = float(temperature)
    max_logit = float(np.max(logits_1d))
    if not np.isfinite(max_logit):
        best = safe_argmax_1d(logits_1d)
        return int(new_to_old[best]) if best >= 0 else -1

    # Exact top-K argpartition fast path: when top_p < 1.0 and top-256 already covers
    # strictly >= top_p mass (with zero boundary ties), sort only 256 items instead of 248K.
    n_vocab = int(logits_1d.shape[0])
    p_top = float(top_p)
    if p_top < 1.0 and n_vocab > 256:
        k_sub = 256
        top_idx = np.argpartition(logits_1d, n_vocab - k_sub)[n_vocab - k_sub :]
        top_scaled = (logits_1d[top_idx].astype(np.float64) - max_logit) / eff_t
        top_exp = np.exp(top_scaled)
        # Compute exact full-vocab partition sum Z in float32/float64 only when needed.
        scaled_all = (logits_1d.astype(np.float32) - np.float32(max_logit)) / np.float32(eff_t)
        total_sum = float(np.sum(np.exp(scaled_all), dtype=np.float64))
        if np.isfinite(total_sum) and total_sum > 0.0:
            sub_probs = top_exp / total_sum
            sub_order = np.lexsort((top_idx, -sub_probs))
            sorted_sub_p = sub_probs[sub_order]
            # Exclude the entire boundary tie group so argpartition ties never bias selection.
            strict_n = int(np.sum(sorted_sub_p > sorted_sub_p[-1]))
            if strict_n >= 1 and float(np.sum(sorted_sub_p[:strict_n])) > p_top:
                cdf = np.cumsum(sorted_sub_p[:strict_n])
                cutoff = int(np.searchsorted(cdf, p_top, side="right")) + 1
                keep_n = max(1, min(cutoff, strict_n))
                keep = top_idx[sub_order[:keep_n]]
                keep_p = sorted_sub_p[:keep_n]
                keep_p = keep_p / float(keep_p.sum())
                j = int(gen.choice(keep, p=keep_p))
                return int(new_to_old[j])

    scaled = (logits_1d.astype(np.float64) - max_logit) / eff_t
    probs = np.exp(scaled)
    s = float(probs.sum())
    if not np.isfinite(s) or s <= 0.0:
        best = safe_argmax_1d(logits_1d)
        return int(new_to_old[best]) if best >= 0 else -1
    probs /= s
    if p_top < 1.0:
        order = np.argsort(-probs)
        sorted_p = probs[order]
        cdf = np.cumsum(sorted_p)
        cutoff = int(np.searchsorted(cdf, p_top, side="right")) + 1
        keep = order[: max(1, cutoff)]
        sub_p = probs[keep]
        sub_p /= sub_p.sum()
        j = int(gen.choice(keep, p=sub_p))
        return int(new_to_old[j])
    j = int(gen.choice(len(probs), p=probs))
    return int(new_to_old[j])


def sample_unconstrained(
    logits_1d: np.ndarray,
    new_to_old: np.ndarray,
    argmax_idx: int,
    *,
    temperature: float = 0.0,
    top_p: float = 1.0,
    rng: np.random.Generator | None = None,
) -> int:
    if temperature <= 0.0:
        if 0 <= argmax_idx < len(new_to_old):
            return int(new_to_old[argmax_idx])
        best = safe_argmax_1d(logits_1d)
        return int(new_to_old[best]) if best >= 0 else -1
    return _sample_from_logits(logits_1d, new_to_old, temperature=temperature, top_p=top_p, rng=rng)


def try_sample_topk_row(
    top_idx: np.ndarray,
    top_vals: np.ndarray,
    lse: float,
    new_to_old: np.ndarray,
    *,
    temperature: float,
    top_p: float = 1.0,
    rng: np.random.Generator | None = None,
    grammar: Any | None = None,
    matcher: Any | None = None,
    vocab_size: int | None = None,
    return_was_masked: bool = False,
) -> int | tuple[int, bool] | None:
    """Exact top-K nucleus/categorical sample from GPU top-K stats (unconstrained or grammar-masked); return None on fallback.

    When `grammar` and `matcher` are supplied (`fs-yoiv` Part C), computes exact lower/upper
    bounds `[z_lo, z_hi]` on the grammar-valid partition function using the full-vocab `lse`
    and `n_tail * exp(s_kth - m_valid)` tail cap, accepting ONLY when `cut_lo == cut_hi <= m_v`
    and `valid_vals[cut_lo - 1] > s_kth` (mathematically proving zero tail token can enter the
    `top_p` nucleus).
    """
    eff_t = float(temperature)
    p_top = float(top_p)
    if (
        eff_t <= 0.0
        or not np.isfinite(eff_t)
        or not np.isfinite(lse)
        or not np.isfinite(p_top)
        or p_top <= 0.0
        or top_vals.size < 2
        or bool(np.isnan(top_vals).any())
        or not bool(np.all(np.isfinite(top_vals)))
    ):
        return None

    if grammar is not None:
        if matcher is None:
            return None
        vals_f64 = top_vals.astype(np.float64)
        ord_k = np.lexsort((top_idx, -vals_f64))
        vals_sorted = vals_f64[ord_k]
        idx_sorted = np.asarray(top_idx[ord_k], dtype=np.int64)
        n_n2o = len(new_to_old)
        if idx_sorted.size < 2 or int(idx_sorted.min()) < 0 or int(idx_sorted.max()) >= n_n2o:
            return None

        m_max_val = float(vals_sorted[0])
        m_max_s = m_max_val / eff_t
        w_k = np.exp((vals_sorted - m_max_val) / eff_t)
        sum_topk = float(w_k.sum())
        z_all = float(np.exp(float(lse) - m_max_s))
        if not np.isfinite(z_all) or z_all <= 0.0:
            return None
        z_rem = max(0.0, z_all - sum_topk)
        eff_v = int(vocab_size) if vocab_size is not None else n_n2o
        n_tail = max(0, eff_v - int(idx_sorted.size))

        cand_old = np.asarray(new_to_old[idx_sorted], dtype=np.int64)
        mask_owner = grammar if hasattr(grammar, "_mask_ptr") else getattr(grammar, "_gh_std", None)
        if mask_owner is not None and hasattr(matcher, "unsafe_compute_mask_ptr"):
            lock_ctx = getattr(mask_owner, "_mask_lock", None)
            mask_buf = mask_owner._mask_buf
            max_mask_tid = int(mask_buf.size) * 32
            in_mask = (cand_old >= 0) & (cand_old < max_mask_tid)
            safe_old = np.where(in_mask, cand_old, 0)
            if lock_ctx is not None:
                with lock_ctx:
                    matcher.unsafe_compute_mask_ptr(mask_owner._mask_ptr, mask_owner._mask_nbytes)
                    cand_ok = in_mask & (
                        ((mask_buf[safe_old >> 5] >> (safe_old & 31)) & np.uint32(1)) != 0
                    )
            else:
                matcher.unsafe_compute_mask_ptr(mask_owner._mask_ptr, mask_owner._mask_nbytes)
                cand_ok = in_mask & (
                    ((mask_buf[safe_old >> 5] >> (safe_old & 31)) & np.uint32(1)) != 0
                )
        elif hasattr(matcher, "validate_tokens"):
            cand_ok = np.array([bool(matcher.validate_tokens([int(t)])) for t in cand_old], dtype=bool)
        else:
            return None

        if not bool(np.any(cand_ok)):
            return None

        was_masked = not bool(cand_ok[0])
        valid_new = idx_sorted[cand_ok]
        valid_vals = vals_sorted[cand_ok]
        m_valid_val = float(valid_vals[0])
        valid_w = np.exp((valid_vals - m_valid_val) / eff_t)
        cum_w = np.cumsum(valid_w)
        z_top_valid = float(cum_w[-1])
        if not np.isfinite(z_top_valid) or z_top_valid <= 0.0:
            return None

        s_kth_val = float(vals_sorted[-1])
        s_kth_rel = (s_kth_val - m_valid_val) / eff_t
        tail_cap_kth = float(n_tail) * float(np.exp(s_kth_rel)) if n_tail > 0 else 0.0
        shift = (m_max_val - m_valid_val) / eff_t
        lse_err = 4.0 * 1.1920929e-7 * max(abs(float(lse)), abs(m_max_s), 1.0) + 2e-6
        z_rem_pad = z_rem + float(np.expm1(lse_err)) * max(z_all, 1.0)
        if n_tail == 0:
            z_tail_hi = 0.0
        elif shift < 700.0:
            z_tail_hi = min(z_rem_pad * float(np.exp(shift)), tail_cap_kth)
        else:
            z_tail_hi = tail_cap_kth

        if p_top < 1.0:
            z_lo = z_top_valid * (1.0 - 1e-12)
            z_hi = z_top_valid * (1.0 + 1e-12) + z_tail_hi
            cut_lo = max(1, int(np.searchsorted(cum_w / z_lo, p_top, side="right")) + 1)
            cut_hi = max(1, int(np.searchsorted(cum_w / z_hi, p_top, side="right")) + 1)
            m_v = int(valid_new.size)
            if cut_lo != cut_hi or cut_hi > m_v or float(valid_vals[cut_lo - 1]) <= s_kth_val:
                return None
            keep_new = valid_new[:cut_lo]
            sub_p = valid_w[:cut_lo]
            sub_sum = float(sub_p.sum())
            if not np.isfinite(sub_sum) or sub_sum <= 0.0:
                return None
            sub_p = sub_p / sub_sum
            gen = rng if rng is not None else np.random.default_rng()
            picked_new = int(gen.choice(keep_new, p=sub_p))
            picked_old = int(new_to_old[picked_new])
            return (picked_old, was_masked) if return_was_masked else picked_old

        # Unclipped categorical with grammar (top_p >= 1.0): accept only when tail mass <= 1e-7.
        if z_tail_hi > 1e-7 * z_top_valid:
            return None
        sub_p = valid_w / z_top_valid
        gen = rng if rng is not None else np.random.default_rng()
        picked_new = int(gen.choice(valid_new, p=sub_p))
        picked_old = int(new_to_old[picked_new])
        return (picked_old, was_masked) if return_was_masked else picked_old

    probs = np.exp(top_vals.astype(np.float64) / eff_t - float(lse))
    if not bool(np.all(np.isfinite(probs))):
        return None
    order = np.lexsort((top_idx, -probs))
    sorted_p = probs[order]
    sorted_idx = top_idx[order]
    # Exclude the entire boundary tie group so argpartition ties never bias nucleus selection.
    strict_n = int(np.sum(sorted_p > sorted_p[-1]))
    if p_top < 1.0:
        if strict_n < 1 or float(np.sum(sorted_p[:strict_n])) <= p_top:
            return None
        cdf = np.cumsum(sorted_p[:strict_n])
        cutoff = int(np.searchsorted(cdf, p_top, side="right")) + 1
        keep_n = max(1, min(cutoff, strict_n))
        keep = sorted_idx[:keep_n]
        sub_p = sorted_p[:keep_n]
        sub_sum = float(sub_p.sum())
        if not np.isfinite(sub_sum) or sub_sum <= 0.0:
            return None
        sub_p = sub_p / sub_sum
        gen = rng if rng is not None else np.random.default_rng()
        j = int(gen.choice(keep, p=sub_p))
        if not (0 <= j < len(new_to_old)):
            return None
        picked_old = int(new_to_old[j])
        return (picked_old, False) if return_was_masked else picked_old

    # Unclipped categorical (top_p >= 1.0): accept only when tail mass outside top-K is negligible.
    if float(np.sum(sorted_p[:-1])) < 0.9999:
        return None
    sub_sum = float(sorted_p.sum())
    if not np.isfinite(sub_sum) or sub_sum <= 0.0:
        return None
    sub_p = sorted_p / sub_sum
    gen = rng if rng is not None else np.random.default_rng()
    j = int(gen.choice(sorted_idx, p=sub_p))
    if not (0 <= j < len(new_to_old)):
        return None
    picked_old = int(new_to_old[j])
    return (picked_old, False) if return_was_masked else picked_old


def _cpu_only_env() -> bool:
    val = os.environ.get("FAST_SILICON_CPU_ONLY")
    return bool(val and val.strip().lower() in ("1", "true", "yes", "on"))


def gather_topk_stats_mlx(
    logits_2d: Any,
    *,
    temperature: float,
    top_k: int = 128,
    sync_arrays: tuple[Any, ...] = (),
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Gather compact `[M, top_k]` `(top_idx, top_vals, lse)` on GPU, avoiding full-vocab host copies."""
    import mlx.core as mx

    eff_t = float(temperature)
    if not np.isfinite(eff_t) or eff_t <= 0.0 or not hasattr(mx, "argpartition") or not hasattr(mx, "logsumexp"):
        return None
    v_dim = int(logits_2d.shape[-1])
    k_eff = min(max(2, int(top_k)), v_dim)
    if v_dim <= k_eff:
        return None
    sl_f32 = logits_2d.astype(mx.float32)
    lse_mx = mx.logsumexp(sl_f32 / eff_t, axis=-1)
    n_rows = int(sl_f32.shape[0]) if sl_f32.ndim == 2 else 0
    use_hist11 = False
    if n_rows > 1 and not _cpu_only_env():
        from .topk_metal import hist11_fp16bin_topk_f32_metal, should_use_hist11_topk_metal  # noqa: PLC0415

        use_hist11 = should_use_hist11_topk_metal(n_rows, v_dim, k_eff)
    if use_hist11:
        # Enforce deterministic highest-index tie-breaking (`stable_ties=True`, `fs-yzsa` / Dead-End #269)
        # so quantized/clamped logit plateaus never depend on relaxed atomic claim order.
        top_idx_mx = hist11_fp16bin_topk_f32_metal(sl_f32, k=k_eff, stable_ties=True)
    else:
        top_idx_mx = mx.argpartition(sl_f32, kth=-k_eff, axis=-1)[:, -k_eff:]
    top_vals_mx = mx.take_along_axis(sl_f32, top_idx_mx, axis=-1)
    mx.eval(*sync_arrays, top_idx_mx, top_vals_mx, lse_mx)  # guard: allow-eval
    return np.asarray(top_idx_mx), np.asarray(top_vals_mx), np.asarray(lse_mx)


def _import_llguidance():
    try:
        import llguidance
    except ImportError as exc:
        raise ImportError(
            "llguidance is required for GrammarHelper (install `fast-shared[llm]` or `llguidance>=1.0.0`)."
        ) from exc
    return llguidance


_BIT_SHIFTS_32: np.ndarray = np.arange(32, dtype=np.uint32)


class _UnsupportedDFA(ValueError):
    """A schema outside the exact, ordered subset keeps the native matcher."""


class _TokenBytePrefixIndex:
    """Process-cached two-byte radix index and flat byte table for an `LLTokenizer`."""

    __slots__ = (
        "ltok",
        "vocab_size",
        "eos",
        "_flat_bytes",
        "_offsets",
        "prefixes",
        "all_ws_len",
        "_ws_step_lock",
        "_ws_step_tables",
        "_intern_lock",
        "_intern_arrays",
    )

    def __init__(self, ltok: Any) -> None:
        self.ltok = ltok
        vsz = int(ltok.vocab_size)
        self.vocab_size = vsz
        eos = frozenset(int(t) for t in ltok.eos_tokens)
        self.eos = eos
        is_special = ltok.is_special_token
        decode_bytes = ltok.decode_bytes
        ws = _JSON_WS_BYTES

        flat = bytearray()
        offsets = np.empty(vsz + 1, dtype=np.uint32)
        all_ws_len = np.zeros(vsz, dtype=np.uint16)
        prefixes: dict[int, dict[int | None, list[tuple[bytes, int]]]] = {}

        for tid in range(vsz):
            offsets[tid] = len(flat)
            if tid in eos or is_special(tid):
                continue
            raw = bytes(decode_bytes([tid]))
            if not raw:
                continue
            flat.extend(raw)
            b0 = raw[0]
            if b0 in ws and all(b in ws for b in raw):
                all_ws_len[tid] = min(len(raw), 65535)
            first = prefixes.get(b0)
            if first is None:
                first = {}
                prefixes[b0] = first
            second = raw[1] if len(raw) > 1 else None
            bucket = first.get(second)
            if bucket is None:
                bucket = []
                first[second] = bucket
            bucket.append((raw[2:], tid))
        offsets[vsz] = len(flat)

        self._flat_bytes = bytes(flat)
        offsets.setflags(write=False)
        self._offsets = offsets
        all_ws_len.setflags(write=False)
        self.all_ws_len = all_ws_len
        self.prefixes = prefixes
        self._ws_step_lock = threading.Lock()
        self._ws_step_tables: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        self._intern_lock = threading.Lock()
        self._intern_arrays: OrderedDict[tuple[str, tuple[int, ...], bytes], np.ndarray] = OrderedDict()

    def token_bytes(self, tid: int) -> bytes:
        if 0 <= tid < self.vocab_size:
            return self._flat_bytes[int(self._offsets[tid]) : int(self._offsets[tid + 1])]
        return b""

    def intern_array(self, arr: np.ndarray) -> np.ndarray:
        """Deduplicate identical read-only NumPy edge-group/mask payloads across compiled graphs."""
        if not arr.flags.c_contiguous:
            arr = np.ascontiguousarray(arr)
        if arr.flags.writeable:
            arr.setflags(write=False)
        key = (
            arr.dtype.str,
            arr.shape,
            hashlib.blake2b(memoryview(arr).cast("B"), digest_size=16).digest(),
        )
        with self._intern_lock:
            existing = self._intern_arrays.get(key)
            if (
                existing is not None
                and existing.dtype == arr.dtype
                and existing.shape == arr.shape
                and np.array_equal(existing, arr)
            ):
                self._intern_arrays.move_to_end(key)
                return existing
            self._intern_arrays[key] = arr
            self._intern_arrays.move_to_end(key)
            while len(self._intern_arrays) > _MAX_EDGE_ARRAY_INTERN:
                self._intern_arrays.popitem(last=False)
            return arr

    def ws_step_tables(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Lazily build packed `(step_out, step_in, step_esc)` tables `(min(run, 65535) << 2) | (in_str << 1) | esc`."""
        cached = self._ws_step_tables
        if cached is not None:
            return cached
        with self._ws_step_lock:
            cached = self._ws_step_tables
            if cached is not None:
                return cached
            vsz = self.vocab_size
            step_out = np.zeros(vsz, dtype=np.uint32)
            step_in = np.full(vsz, 2, dtype=np.uint32)   # (True, False, 0)
            step_esc = np.full(vsz, 2, dtype=np.uint32)  # (True, False, 0)
            flat = self._flat_bytes
            offs = self._offsets
            ws = _JSON_WS_BYTES
            for tid in range(vsz):
                s0 = int(offs[tid])
                s1 = int(offs[tid + 1])
                if s0 == s1:
                    continue
                raw = flat[s0:s1]
                if 0x22 in raw or 0x5C in raw:
                    n_in, n_esc, n_run = _advance_ws_bytes(raw, False, False, 0)
                    step_out[tid] = (min(n_run, 65535) << 2) | (int(n_in) << 1) | int(n_esc)
                    n_in, n_esc, n_run = _advance_ws_bytes(raw, True, False, 0)
                    step_in[tid] = (min(n_run, 65535) << 2) | (int(n_in) << 1) | int(n_esc)
                    n_in, n_esc, n_run = _advance_ws_bytes(raw, True, True, 0)
                    step_esc[tid] = (min(n_run, 65535) << 2) | (int(n_in) << 1) | int(n_esc)
                elif raw[-1] in ws:
                    tw = 0
                    for b in reversed(raw):
                        if b in ws:
                            tw += 1
                        else:
                            break
                    step_out[tid] = min(tw, 65535) << 2
            step_out.setflags(write=False)
            step_in.setflags(write=False)
            step_esc.setflags(write=False)
            res = (step_out, step_in, step_esc)
            self._ws_step_tables = res
            return res


def _get_token_byte_prefix_index(ltok: Any) -> _TokenBytePrefixIndex:
    key = (id(ltok), int(ltok.vocab_size))
    with _TOKEN_PREFIX_CACHE_LOCK:
        cached = _TOKEN_PREFIX_CACHE.get(key)
        if cached is not None and cached.ltok is ltok:
            _TOKEN_PREFIX_CACHE.move_to_end(key)
            return cached
    built = _TokenBytePrefixIndex(ltok)
    with _TOKEN_PREFIX_CACHE_LOCK:
        existing = _TOKEN_PREFIX_CACHE.get(key)
        if existing is not None and existing.ltok is ltok:
            _TOKEN_PREFIX_CACHE.move_to_end(key)
            return existing
        _TOKEN_PREFIX_CACHE[key] = built
        _TOKEN_PREFIX_CACHE.move_to_end(key)
        while len(_TOKEN_PREFIX_CACHE) > _MAX_TOKEN_PREFIX_CACHE:
            _TOKEN_PREFIX_CACHE.popitem(last=False)
    return built


def _token_edges(
    ltok: Any,
    rows: list[dict[int, int]],
    active: np.ndarray | None = None,
    *,
    static_blocked: AbstractSet[int] | None = None,
) -> Iterator[dict[int, int]]:
    """Intersect byte transitions with a cached two-byte radix index of ordinary tokens.

    Group identical two-byte prefixes once per tokenizer. Keep the tails compressed,
    since most vocabulary entries diverge quickly. Token IDs need not be unique by
    spelling, contiguous, canonical BPE segments, or even complete UTF-8.
    """
    pidx = _get_token_byte_prefix_index(ltok)
    # Prune impossible first and second bytes before walking tails.
    starts: dict[int, set[int]] = {}
    for row in rows:
        for first, dest in row.items():
            starts.setdefault(first, set()).update(rows[dest])

    vsz = pidx.vocab_size
    blocked = static_blocked if static_blocked else None
    prefixes: dict[int, dict[int | None, list[tuple[bytes, int]]]]
    if active is not None and len(active) <= 4096:
        prefixes = {}
        seen_act: set[int] = set()
        tok_bytes = pidx.token_bytes
        for raw_tid in active:
            tid = int(raw_tid)
            if tid in seen_act or not 0 <= tid < vsz:
                continue
            seen_act.add(tid)
            if blocked is not None and tid in blocked:
                continue
            raw = tok_bytes(tid)
            if raw and raw[0] in starts and (len(raw) == 1 or raw[1] in starts[raw[0]]):
                first_d = prefixes.setdefault(raw[0], {})
                second = raw[1] if len(raw) > 1 else None
                first_d.setdefault(second, []).append((raw[2:], tid))
    else:
        active_ba: bytearray | None = None
        if active is not None:
            active_ba = bytearray(vsz)
            for raw_tid in active:
                tid = int(raw_tid)
                if 0 <= tid < vsz:
                    active_ba[tid] = 1
        prefixes = {}
        src_prefixes = pidx.prefixes
        for b0, seconds in starts.items():
            src_first = src_prefixes.get(b0)
            if not src_first:
                continue
            dst_first: dict[int | None, list[tuple[bytes, int]]] = {}
            for b1, tails in src_first.items():
                if b1 is not None and b1 not in seconds:
                    continue
                if active_ba is None and blocked is None:
                    dst_first[b1] = tails
                elif active_ba is not None and blocked is not None:
                    filt = [item for item in tails if active_ba[item[1]] and item[1] not in blocked]
                    if filt:
                        dst_first[b1] = filt
                elif active_ba is not None:
                    filt = [item for item in tails if active_ba[item[1]]]
                    if filt:
                        dst_first[b1] = filt
                else:
                    assert blocked is not None
                    filt = [item for item in tails if item[1] not in blocked]
                    if filt:
                        dst_first[b1] = filt
            if dst_first:
                prefixes[b0] = dst_first

    for row in rows:
        edges: dict[int, int] = {}
        for byte, target in row.items():
            first_d = prefixes.get(byte)
            if not first_d:
                continue
            target_row = rows[target]
            for second, tails in first_d.items():
                dest = target if second is None else target_row.get(second)
                if dest is None:
                    continue
                for tail, tid in tails:
                    state = dest
                    for b in tail:
                        state = rows[state].get(b)
                        if state is None:
                            break
                    else:
                        edges[tid] = state
        yield edges


def _finite_bytes(values: Sequence[str | bytes]) -> tuple[list[dict[int, int]], int, set[int]]:
    """Build a byte trie and merge equivalent suffixes bottom up."""
    trie = [{}]
    accepting = set()
    for word in values:
        state = 0
        for byte in word.encode() if isinstance(word, str) else word:
            state = trie[state].setdefault(byte, len(trie))
            if state == len(trie):
                trie.append({})
        accepting.add(state)
    if not accepting:
        raise ValueError("A finite language must have at least one member")
    intern = {}
    rows = []
    final = set()
    ids = [0] * len(trie)
    for i in reversed(range(len(trie))):
        edges = tuple(sorted((b, ids[n]) for b, n in trie[i].items()))
        idx = intern.setdefault((i in accepting, edges), len(rows))
        if idx == len(rows):
            rows.append(dict(edges))
            if i in accepting:
                final.add(idx)
        ids[i] = idx
    return rows, ids[0], final


def _json_literals(schema: dict[str, Any]) -> list[bytes]:
    if not isinstance(schema, dict) or set(schema) - _UNORDERED_ANNOTATION_KEYS - {"enum", "const", "type"}:
        raise _UnsupportedDFA
    if "const" in schema and "enum" not in schema:
        values = [schema["const"]]
    else:
        values = schema.get("enum")
    if (
        not isinstance(values, list)
        or not values
        or ("const" in schema and "enum" in schema)
        or schema.get("type", "string") != "string"
        # Native JSON accepts several spellings for escaped controls. A single
        # json.dumps spelling would remove valid tokens from the language.
        or any(not isinstance(v, str) or re.search(r"[\x00-\x1f\x7f\ud800-\udfff]", v) for v in values)
    ):
        raise _UnsupportedDFA
    return [json.dumps(v, ensure_ascii=False).encode() for v in values]


def _json_byte_dfa(
    schema: dict[str, Any], separators: tuple[str, str], flexible: bool
) -> tuple[list[dict[int, int]], int, set[int]]:
    """Compile required, ordered, closed objects and regular scalar values.

    Construct each value backwards from its continuation, so a single token
    can finish a value and cross arbitrarily many structural boundaries.
    """
    rows = []
    final = set()

    def state(row: dict[int, int] | None = None) -> int:
        if len(rows) >= 2048:
            raise _UnsupportedDFA
        rows.append({} if row is None else row)
        return len(rows) - 1

    def literal(raw: bytes, end: int) -> int:
        for b in reversed(raw):
            end = state({b: end})
        return end

    def ws(idx: int) -> int:
        if flexible:
            rows[idx].update(dict.fromkeys(_JSON_WS_BYTES, idx))
        return idx

    def value(obj: dict[str, Any], end: int, depth: int = 0) -> int:
        if depth > 16 or not isinstance(obj, dict):
            raise _UnsupportedDFA
        kind = obj.get("type")
        if "enum" in obj or "const" in obj:
            choices = _json_literals(obj)
        elif kind == "object" and not set(obj) - _UNORDERED_OBJECT_KEYS:
            props = obj.get("properties", {})
            if obj.get("additionalProperties") is not False or set(props) != set(obj.get("required", [])):
                raise _UnsupportedDFA
            tail = ws(literal(b"}", end))
            for i, (key, sub) in reversed(list(enumerate(props.items()))):
                tail = ws(value(sub, tail, depth + 1))
                tail = ws(literal(key_sep, tail))
                tail = ws(literal(json.dumps(key, ensure_ascii=False).encode(), tail))
                if i:
                    tail = ws(literal(item_sep, tail))
            return literal(b"{", tail)
        elif set(obj) - _UNORDERED_ANNOTATION_KEYS != {"type"}:
            raise _UnsupportedDFA
        elif kind == "boolean":
            choices = [b"true", b"false"]
        elif kind == "null":
            return literal(b"null", end)
        elif kind == "integer":
            digits = state(rows[end].copy())
            rows[digits].update(dict.fromkeys(b"0123456789", digits))
            if end in final:
                final.add(digits)
            first = {48: end, **dict.fromkeys(b"123456789", digits)}
            return state({45: state(first), **first})
        elif kind == "string":
            body = state()
            # JsonCompiler's default escape language is narrower than JSON.
            # An extra edge here can make the shortest completion impossible
            # for the native matcher even if its next-token mask is applied.
            hex_digit = state(dict.fromkeys(b"0123456789abcdefABCDEF", body))
            del_digit = state(dict.fromkeys(b"fF", body))
            control = state({ord("0"): hex_digit, ord("1"): hex_digit, ord("7"): del_digit})
            escape = state(dict.fromkeys(b'"\\bfnrt', body))
            rows[escape][ord("u")] = literal(b"00", control)
            row = rows[body]
            row.update(dict.fromkeys(range(32, 127), body))
            row[34], row[92] = end, escape
            # UTF-8 continuation states exclude overlong encodings and surrogates.
            cont1 = state(dict.fromkeys(range(128, 192), body))
            cont2 = state(dict.fromkeys(range(128, 192), cont1))
            cont3 = state(dict.fromkeys(range(128, 192), cont2))
            row.update(dict.fromkeys(range(194, 224), cont1))
            row.update(dict.fromkeys(range(225, 240), cont2))
            row.update(dict.fromkeys(range(241, 244), cont3))
            row[224] = state(dict.fromkeys(range(160, 192), cont1))
            row[237] = state(dict.fromkeys(range(128, 160), cont1))
            row[240] = state(dict.fromkeys(range(144, 192), cont2))
            row[244] = state(dict.fromkeys(range(128, 144), cont2))
            return state({34: body})
        else:
            raise _UnsupportedDFA
        # String literals and boolean keywords are prefix-free.
        start = state()
        for raw in choices:
            cur = start
            for b in raw[:-1]:
                if b not in rows[cur]:
                    rows[cur][b] = state()
                cur = rows[cur][b]
            rows[cur][raw[-1]] = end
        return start

    item_sep, key_sep = (b",", b":") if flexible else (s.encode() for s in separators)
    final.add(state())
    return rows, value(schema, 0), final


def _pack_edge_group(
    tids: list[int],
    n_words: int,
    intern: Callable[[np.ndarray], np.ndarray] | None = None,
) -> tuple[bool, np.ndarray]:
    """Pack token IDs as canonical sorted `uint32` array (`<= 2048`) or precomputed `uint32[n_words]` bitmask."""
    arr = np.asarray(tids, dtype=np.uint32)
    if arr.size > 2048 and n_words > 0:
        bm = np.zeros(n_words, dtype=np.uint32)
        np.bitwise_or.at(bm, arr >> 5, np.uint32(1) << (arr & 31))
        bm.setflags(write=False)
        return False, intern(bm) if intern is not None else bm
    if arr.size > 1:
        arr.sort()
    arr.setflags(write=False)
    return True, intern(arr) if intern is not None else arr


class _CompiledBudgetGraph:
    """Immutable product-automaton reverse-BFS graph shared across varying `max_tokens` budgets."""

    __slots__ = (
        "ltok",
        "prefix_index",
        "canon_bpe_profile",
        "canon_static_blocked_raw",
        "ws_profile",
        "rows",
        "start",
        "final",
        "min_steps_to_accept",
        "active_mask",
        "static_blocked_ids",
        "eos",
        "eos_words",
        "has_ws_guard",
        "ws_limit",
        "ws_leading",
        "groups",
        "prod_meta",
        "prod_id",
        "prod_mode",
        "mode_non_ws",
        "mode_all_ws",
        "mode_max_lw",
        "max_outgoing_dist",
    )

    def __init__(
        self,
        ltok: Any,
        schema: dict[str, Any],
        *,
        separators: tuple[str, str],
        whitespace_flexible: bool,
        new_to_old: np.ndarray | None,
        canon_bpe_profile: CanonBPEProfile | None,
        eos_token_id: int | None,
        ws_profile: WhitespaceProfile | None,
        max_whitespace_run: int,
    ) -> None:
        self.ltok = ltok
        vsz = int(ltok.vocab_size)
        n_words = (vsz + 31) // 32
        pidx = _get_token_byte_prefix_index(ltok)
        self.prefix_index = pidx
        intern = pidx.intern_array
        self.canon_bpe_profile = canon_bpe_profile
        self.canon_static_blocked_raw = (
            frozenset(canon_bpe_profile.static_blocked_ids) if canon_bpe_profile is not None else None
        )
        eos = pidx.eos
        self.eos = eos
        self.eos_words: tuple[tuple[int, np.uint32], ...] = tuple(
            (tid >> 5, np.uint32(1) << np.uint32(tid & 31))
            for tid in sorted(eos)
            if 0 <= tid < vsz
        )

        if canon_bpe_profile is not None and canon_bpe_profile.static_blocked_ids:
            exempt = set(eos)
            if eos_token_id is not None:
                exempt.add(int(eos_token_id))
            static_blocked_ids = canon_bpe_profile.static_blocked_ids - exempt
        else:
            static_blocked_ids = frozenset()
        self.static_blocked_ids: frozenset[int] = static_blocked_ids

        active_mask: np.ndarray | None = None
        if new_to_old is not None:
            active_mask = np.zeros(vsz, dtype=bool)
            active_mask[new_to_old] = True
            active_mask.setflags(write=False)
            active_mask = intern(active_mask)
        self.active_mask = active_mask

        rows, start_s, final_s = _json_byte_dfa(schema, separators, whitespace_flexible)
        self.rows = rows
        ws_limit = int(max_whitespace_run) if (ws_profile is not None and int(max_whitespace_run) > 0) else 0
        self.ws_profile = ws_profile if ws_limit > 0 else None
        self.ws_limit = ws_limit
        self.has_ws_guard = ws_limit > 0
        self.ws_leading: np.ndarray | None = ws_profile.leading_ws if ws_limit > 0 and ws_profile is not None else None

        if ws_limit <= 0:
            reverse: list[set[int]] = [set() for _ in rows]
            groups: list[list[tuple[int, tuple[bool, np.ndarray]]]] = []
            for i, edges in enumerate(_token_edges(ltok, rows, new_to_old, static_blocked=static_blocked_ids)):
                by_target: dict[int, list[int]] = {}
                for tid, dest in edges.items():
                    by_target.setdefault(dest, []).append(tid)
                groups.append([(dest, _pack_edge_group(ids, n_words, intern)) for dest, ids in by_target.items()])
                for dest in by_target:
                    reverse[dest].add(i)
            distance: list[int | float] = [math.inf] * len(rows)
            queue = deque(final_s)
            for idx in queue:
                distance[idx] = 0
            while queue:
                idx = queue.popleft()
                next_d = distance[idx] + 1
                for prev in reverse[idx]:
                    if distance[prev] == math.inf:
                        distance[prev] = next_d
                        queue.append(prev)
            self.start = start_s
            self.final: frozenset[int] = frozenset(final_s)
            self.min_steps_to_accept: tuple[int | float, ...] = tuple(distance)
            self.groups = groups
            max_out: list[int | float] = []
            for i, grp in enumerate(groups):
                if not grp:
                    max_out.append(-1 if i in final_s else math.inf)
                else:
                    md: int | float = -1
                    for dest, _packed in grp:
                        d = distance[dest]
                        if d > md:
                            md = d
                    max_out.append(md)
            self.max_outgoing_dist: tuple[int | float, ...] = tuple(max_out)
            self.prod_meta: list[tuple[int, bool, bool, int]] = []
            self.prod_id: dict[tuple[int, bool, bool, int], int] = {}
            self.prod_mode: list[int] = []
            self.mode_non_ws: list[list[tuple[int, int, tuple[bool, np.ndarray]]]] = []
            self.mode_all_ws: list[list[tuple[int, int, tuple[bool, np.ndarray]]]] = []
            self.mode_max_lw: list[int] = []
            return

        # Stateful WhitespaceGuard exact reachable product automaton (s, in_string, escaped, r), r = min(run, ws_limit).
        assert self.ws_leading is not None
        ws_leading = self.ws_leading
        all_ws_len = pidx.all_ws_len
        step_out_tbl, step_in_tbl, step_esc_tbl = pidx.ws_step_tables()
        base_edges = list(_token_edges(ltok, rows, new_to_old, static_blocked=static_blocked_ids))

        prod_id: dict[tuple[int, bool, bool, int], int] = {}
        prod_meta: list[tuple[int, bool, bool, int]] = []
        prod_mode: list[int] = []
        reverse_p: list[set[int]] = []
        bfs_q: deque[int] = deque()

        mode_id: dict[tuple[int, bool, bool], int] = {}
        mode_non_ws_raw: list[list[tuple[tuple[int, bool, bool, int], int, tuple[bool, np.ndarray]]]] = []
        mode_all_ws_raw: list[list[tuple[int, int, tuple[bool, np.ndarray]]]] = []
        mode_max_lw: list[int] = []

        def _get_prod(key: tuple[int, bool, bool, int]) -> int:
            q = prod_id.get(key)
            if q is not None:
                return q
            q = len(prod_meta)
            if q >= _MAX_BUDGET_PRODUCT_STATES:
                raise _UnsupportedDFA
            prod_id[key] = q
            prod_meta.append(key)
            prod_mode.append(-1)
            reverse_p.append(set())
            bfs_q.append(q)
            return q

        def _pack_u32_arr(arr: np.ndarray) -> tuple[bool, np.ndarray]:
            u32 = np.array(arr, dtype=np.uint32, copy=True)
            if u32.size > 2048 and n_words > 0:
                bm = np.zeros(n_words, dtype=np.uint32)
                np.bitwise_or.at(bm, u32 >> 5, np.uint32(1) << (u32 & 31))
                bm.setflags(write=False)
                return False, intern(bm)
            if u32.size > 1:
                u32.sort()
            u32.setflags(write=False)
            return True, intern(u32)

        def _ensure_mode(s: int, in_str: bool, esc: bool) -> int:
            mkey = (s, in_str, esc)
            mid = mode_id.get(mkey)
            if mid is not None:
                return mid
            mid = len(mode_non_ws_raw)
            mode_id[mkey] = mid
            edges_s = base_edges[s]
            n_e = len(edges_s)
            if n_e == 0:
                mode_non_ws_raw.append([])
                mode_all_ws_raw.append([])
                mode_max_lw.append(0)
                return mid
            if in_str:
                step_tbl = step_esc_tbl if esc else step_in_tbl
                if n_e > 1024:
                    tids_arr = np.fromiter(edges_s.keys(), dtype=np.uint32, count=n_e)
                    dests_arr = np.fromiter(edges_s.values(), dtype=np.int64, count=n_e)
                    codes_arr = step_tbl[tids_arr].astype(np.int64)
                    runs_arr = np.minimum(codes_arr >> 2, ws_limit)
                    flags_arr = codes_arr & 3
                    keys_arr = (dests_arr << 20) | (runs_arr << 2) | flags_arr
                    uniq_k = np.unique(keys_arr)
                    groups_out: list[tuple[tuple[int, bool, bool, int], int, tuple[bool, np.ndarray]]] = []
                    for uk in uniq_k.tolist():
                        ds = uk >> 20
                        rn = (uk >> 2) & 0x3FFFF
                        dk = (ds, bool((uk >> 1) & 1), bool(uk & 1), rn)
                        groups_out.append((dk, 0, _pack_u32_arr(tids_arr[keys_arr == uk])))
                    mode_non_ws_raw.append(groups_out)
                else:
                    by_dest: dict[tuple[int, bool, bool, int], list[int]] = {}
                    for tid, dest_s in edges_s.items():
                        code = int(step_tbl[tid])
                        rn = code >> 2
                        dk = (dest_s, bool((code >> 1) & 1), bool(code & 1), rn if rn <= ws_limit else ws_limit)
                        by_dest.setdefault(dk, []).append(tid)
                    mode_non_ws_raw.append(
                        [(dk, 0, _pack_edge_group(tids, n_words, intern)) for dk, tids in by_dest.items()]
                    )
                mode_all_ws_raw.append([])
                mode_max_lw.append(0)
            else:
                by_non_ws: dict[tuple[tuple[int, bool, bool, int], int], list[int]] = {}
                by_all_ws: dict[tuple[int, int], list[int]] = {}
                max_lw = 0
                for tid, dest_s in edges_s.items():
                    lw = int(ws_leading[tid])
                    if lw > max_lw:
                        max_lw = lw
                    if lw > ws_limit:
                        continue
                    aw = int(all_ws_len[tid])
                    if aw > 0:
                        by_all_ws.setdefault((dest_s, aw), []).append(tid)
                    else:
                        code = int(step_out_tbl[tid])
                        rn = code >> 2
                        dk = (dest_s, bool((code >> 1) & 1), bool(code & 1), rn if rn <= ws_limit else ws_limit)
                        by_non_ws.setdefault((dk, lw), []).append(tid)
                mode_non_ws_raw.append(
                    [(dk, lw, _pack_edge_group(tids, n_words, intern)) for (dk, lw), tids in by_non_ws.items()]
                )
                mode_all_ws_raw.append(
                    [(ds, w, _pack_edge_group(tids, n_words, intern)) for (ds, w), tids in by_all_ws.items()]
                )
                mode_max_lw.append(max_lw)
            return mid

        start_q = _get_prod((start_s, False, False, 0))
        while bfs_q:
            q = bfs_q.popleft()
            s, in_str, esc, r = prod_meta[q]
            mid = _ensure_mode(s, in_str, esc)
            prod_mode[q] = mid
            rem_ws = ws_limit - r
            for dk, lw, _packed in mode_non_ws_raw[mid]:
                if in_str or lw <= rem_ws:
                    dq = _get_prod(dk)
                    reverse_p[dq].add(q)
            if not in_str:
                for ds, w, _packed in mode_all_ws_raw[mid]:
                    if w <= rem_ws:
                        dq = _get_prod((ds, False, False, r + w))
                        reverse_p[dq].add(q)

        mode_non_ws: list[list[tuple[int, int, tuple[bool, np.ndarray]]]] = [
            [(prod_id[dk], lw, packed) for dk, lw, packed in raw_list if dk in prod_id]
            for raw_list in mode_non_ws_raw
        ]
        final_prod = frozenset(q for q, (s, _, _, _) in enumerate(prod_meta) if s in final_s)
        distance_p: list[int | float] = [math.inf] * len(prod_meta)
        queue_p = deque(final_prod)
        for idx in queue_p:
            distance_p[idx] = 0
        while queue_p:
            idx = queue_p.popleft()
            next_d = distance_p[idx] + 1
            for prev in reverse_p[idx]:
                if distance_p[prev] == math.inf:
                    distance_p[prev] = next_d
                    queue_p.append(prev)

        max_out_p: list[int | float] = []
        for q, (_s, in_str, _esc, r) in enumerate(prod_meta):
            mid = prod_mode[q]
            rem_ws = ws_limit - r
            md_p: int | float = -1
            has_out = False
            for dq, lw, _packed in mode_non_ws[mid]:
                if in_str or lw <= rem_ws:
                    has_out = True
                    d = distance_p[dq]
                    if d > md_p:
                        md_p = d
            if not in_str:
                for ds, w, _packed in mode_all_ws_raw[mid]:
                    if w <= rem_ws:
                        has_out = True
                        dq = prod_id.get((ds, False, False, r + w))
                        d = distance_p[dq] if dq is not None else math.inf
                        if d > md_p:
                            md_p = d
            max_out_p.append(md_p if has_out else (-1 if q in final_prod else math.inf))

        self.start = start_q
        self.final = final_prod
        self.min_steps_to_accept = tuple(distance_p)
        self.max_outgoing_dist = tuple(max_out_p)
        self.groups = []
        self.prod_meta = prod_meta
        self.prod_id = prod_id
        self.prod_mode = prod_mode
        self.mode_non_ws = mode_non_ws
        self.mode_all_ws = mode_all_ws_raw
        self.mode_max_lw = mode_max_lw


def _get_or_compile_budget_graph(
    ltok: Any,
    schema: dict[str, Any],
    *,
    schema_str: str | None = None,
    separators: tuple[str, str] = (",", ":"),
    whitespace_flexible: bool = False,
    new_to_old: np.ndarray | None = None,
    vocab_sig: tuple[Any, ...] | None = None,
    canon_bpe_profile: CanonBPEProfile | None = None,
    eos_token_id: int | None = None,
    ws_profile: WhitespaceProfile | None = None,
    max_whitespace_run: int = 0,
) -> _CompiledBudgetGraph:
    vsz = int(ltok.vocab_size)
    eff_schema_str = schema_str if schema_str is not None else normalize_json_schema(schema)
    eff_vocab_sig = vocab_sig if vocab_sig is not None else _compute_vocab_sig(vsz, new_to_old)
    eff_ws_run = int(max_whitespace_run) if (ws_profile is not None and int(max_whitespace_run) > 0) else 0
    eff_ws_profile = ws_profile if eff_ws_run > 0 else None
    canon_flag = (
        (
            True,
            id(canon_bpe_profile),
            bool(canon_bpe_profile.include_other_valid),
            int(eos_token_id) if eos_token_id is not None else -1,
        )
        if canon_bpe_profile is not None
        else (False, 0, False, -1)
    )
    ws_flag = (eff_ws_run, id(eff_ws_profile)) if eff_ws_profile is not None else (0, 0)
    cache_key = (
        eff_schema_str,
        separators,
        bool(whitespace_flexible),
        (id(ltok), vsz),
        eff_vocab_sig,
        canon_flag,
        ws_flag,
    )

    def _matches_cached(entry: _CompiledBudgetGraph | None) -> bool:
        if entry is None or entry.ltok is not ltok:
            return False
        if entry.canon_bpe_profile is not canon_bpe_profile:
            return False
        if canon_bpe_profile is not None and entry.canon_static_blocked_raw != canon_bpe_profile.static_blocked_ids:
            return False
        if entry.ws_profile is not eff_ws_profile:
            return False
        if eff_ws_profile is not None and entry.ws_leading is not eff_ws_profile.leading_ws:
            return False
        return True

    with _BUDGET_GRAPH_CACHE_LOCK:
        cached = _BUDGET_GRAPH_CACHE.get(cache_key)
        if _matches_cached(cached):
            assert cached is not None
            _BUDGET_GRAPH_CACHE.move_to_end(cache_key)
            return cached

    built = _CompiledBudgetGraph(
        ltok,
        schema,
        separators=separators,
        whitespace_flexible=whitespace_flexible,
        new_to_old=new_to_old,
        canon_bpe_profile=canon_bpe_profile,
        eos_token_id=eos_token_id,
        ws_profile=eff_ws_profile,
        max_whitespace_run=eff_ws_run,
    )
    with _BUDGET_GRAPH_CACHE_LOCK:
        existing = _BUDGET_GRAPH_CACHE.get(cache_key)
        if _matches_cached(existing):
            assert existing is not None
            _BUDGET_GRAPH_CACHE.move_to_end(cache_key)
            return existing
        _BUDGET_GRAPH_CACHE[cache_key] = built
        _BUDGET_GRAPH_CACHE.move_to_end(cache_key)
        while len(_BUDGET_GRAPH_CACHE) > _MAX_BUDGET_GRAPH_CACHE:
            _BUDGET_GRAPH_CACHE.popitem(last=False)
    return built


class BudgetClosureGuard:
    """Minimum remaining *tokens* over the exact filtered product automaton. EOS costs no JSON bytes."""

    def __init__(
        self,
        ltok: Any,
        schema: dict[str, Any],
        max_tokens: int,
        *,
        separators: tuple[str, str] = (",", ":"),
        whitespace_flexible: bool = False,
        new_to_old: np.ndarray | None = None,
        canon_bpe_profile: CanonBPEProfile | None = None,
        eos_token_id: int | None = None,
        ws_profile: WhitespaceProfile | None = None,
        max_whitespace_run: int = 0,
        schema_str: str | None = None,
        vocab_sig: tuple[Any, ...] | None = None,
    ) -> None:
        self.ltok = ltok
        if new_to_old is not None and (np.any(new_to_old < 0) or np.any(new_to_old >= ltok.vocab_size)):
            raise ValueError("Active vocabulary contains out-of-range token IDs")
        self.max_tokens = int(max_tokens)
        if self.max_tokens < 0:
            raise ValueError("max_tokens must be nonnegative")
        self._HISTORY_LIMIT = max(256, self.max_tokens + 1)
        eff_ws_run = int(max_whitespace_run)
        if eff_ws_run < 0:
            raise ValueError(f"max_whitespace_run must be >= 0, got {max_whitespace_run}")
        eff_ws_profile = ws_profile if ws_profile is not None else (get_whitespace_profile(ltok) if eff_ws_run > 0 else None)

        graph = _get_or_compile_budget_graph(
            ltok,
            schema,
            schema_str=schema_str,
            separators=separators,
            whitespace_flexible=whitespace_flexible,
            new_to_old=new_to_old,
            vocab_sig=vocab_sig,
            canon_bpe_profile=canon_bpe_profile,
            eos_token_id=eos_token_id,
            ws_profile=eff_ws_profile,
            max_whitespace_run=eff_ws_run,
        )
        if graph.min_steps_to_accept[graph.start] > self.max_tokens:
            raise ValueError(
                f"Infeasible JSON budget: need {graph.min_steps_to_accept[graph.start]} tokens, got {max_tokens}"
            )
        self._graph = graph
        self.rows = graph.rows
        self.start = graph.start
        self.final = graph.final
        self.min_steps_to_accept = graph.min_steps_to_accept
        self._max_outgoing_dist = graph.max_outgoing_dist
        self._groups = graph.groups
        self._active = graph.active_mask
        self._static_blocked = graph.static_blocked_ids
        self._eos = graph.eos
        self._eos_words = graph.eos_words
        self._has_ws_guard = graph.has_ws_guard
        self._ws_limit = graph.ws_limit
        self._ws_leading = graph.ws_leading
        self._prod_meta = graph.prod_meta
        self._prod_id = graph.prod_id
        self._prod_mode = graph.prod_mode
        self._mode_non_ws = graph.mode_non_ws
        self._mode_all_ws = graph.mode_all_ws
        self._mode_max_lw = graph.mode_max_lw
        self._token_bytes = graph.prefix_index.token_bytes

    def advance(self, state: int, tid: int, remaining: int) -> int | None:
        if state == _STOPPED_STATE:
            return None
        tid = int(tid)
        if not 0 <= tid < self.ltok.vocab_size:
            return None
        if tid in self._eos:
            return _STOPPED_STATE if state in self.final else None
        if (
            remaining <= 0
            or self.ltok.is_special_token(tid)
            or (self._active is not None and not self._active[tid])
            or (self._static_blocked and tid in self._static_blocked)
        ):
            return None
        raw = self._token_bytes(tid)
        if not raw:
            return None
        rows = self.rows
        if not self._has_ws_guard:
            cur = state
            for b in raw:
                cur = rows[cur].get(b)
                if cur is None:
                    return None
            return cur if self.min_steps_to_accept[cur] < remaining else None
        s, in_str, esc, r = self._prod_meta[state]
        assert self._ws_leading is not None
        if not in_str and int(self._ws_leading[tid]) > self._ws_limit - r:
            return None
        cur = s
        for b in raw:
            cur = rows[cur].get(b)
            if cur is None:
                return None
        n_in_str, n_esc, n_run = _advance_ws_bytes(raw, in_str, esc, r)
        n_r = n_run if n_run <= self._ws_limit else self._ws_limit
        dest = self._prod_id.get((cur, n_in_str, n_esc, n_r))
        if dest is None:
            return None
        return dest if self.min_steps_to_accept[dest] < remaining else None

    def _build_feasible_mask(self, state: int, remaining: int, n_mask: int) -> np.ndarray:
        feasible = np.zeros(n_mask, dtype=np.uint32)
        if state == _STOPPED_STATE:
            for w_idx, w_bit in self._eos_words:
                if w_idx < n_mask:
                    feasible[w_idx] |= w_bit
            return feasible
        dist = self.min_steps_to_accept
        if not self._has_ws_guard:
            for dest, (is_sparse, payload) in self._groups[state]:
                if dist[dest] < remaining:
                    if is_sparse:
                        np.bitwise_or.at(feasible, payload >> 5, np.uint32(1) << (payload & 31))
                    else:
                        n_w = min(n_mask, len(payload))
                        feasible[:n_w] |= payload[:n_w]
            if state in self.final:
                for w_idx, w_bit in self._eos_words:
                    if w_idx < n_mask:
                        feasible[w_idx] |= w_bit
            return feasible

        _s, in_str, _esc, r = self._prod_meta[state]
        mid = self._prod_mode[state]
        rem_ws = self._ws_limit - r
        for dq, lw, (is_sparse, payload) in self._mode_non_ws[mid]:
            if (in_str or lw <= rem_ws) and dist[dq] < remaining:
                if is_sparse:
                    np.bitwise_or.at(feasible, payload >> 5, np.uint32(1) << (payload & 31))
                else:
                    n_w = min(n_mask, len(payload))
                    feasible[:n_w] |= payload[:n_w]
        if not in_str:
            prod_id = self._prod_id
            for ds, w, (is_sparse, payload) in self._mode_all_ws[mid]:
                if w <= rem_ws:
                    dq = prod_id.get((ds, False, False, r + w))
                    if dq is not None and dist[dq] < remaining:
                        if is_sparse:
                            np.bitwise_or.at(feasible, payload >> 5, np.uint32(1) << (payload & 31))
                        else:
                            n_w = min(n_mask, len(payload))
                            feasible[:n_w] |= payload[:n_w]
        if state in self.final:
            for w_idx, w_bit in self._eos_words:
                if w_idx < n_mask:
                    feasible[w_idx] |= w_bit
        return feasible

    def restrict(
        self,
        mask: np.ndarray,
        state: int,
        remaining: int,
        *,
        inner_enforces_ws: bool = False,
        inner_enforces_canon: bool = False,
    ) -> np.ndarray | None:
        if state == _STOPPED_STATE:
            feasible = self._build_feasible_mask(state, remaining, len(mask))
            mask &= feasible
            return feasible
        if not self._has_ws_guard:
            if (
                self._active is None
                and (inner_enforces_canon or not self._static_blocked)
                and remaining > self._max_outgoing_dist[state]
            ):
                return None
            feasible = self._build_feasible_mask(state, remaining, len(mask))
            mask &= feasible
            return feasible

        _s, in_str, _esc, r = self._prod_meta[state]
        mid = self._prod_mode[state]
        rem_ws = self._ws_limit - r
        if (
            self._active is None
            and (inner_enforces_canon or not self._static_blocked)
            and (inner_enforces_ws or in_str or self._mode_max_lw[mid] <= rem_ws)
            and remaining > self._max_outgoing_dist[state]
        ):
            return None
        feasible = self._build_feasible_mask(state, remaining, len(mask))
        mask &= feasible
        return feasible


class _MaskMethods:
    """Keep all public mask formats consistent with the guarded pointer API."""

    vocab_size: int

    def unsafe_compute_mask_ptr_with_draft_token(
        self, trg_ptr: int, trg_bytes: int, draft_tokens: Sequence[int]
    ) -> None:
        """Write one row per valid prefix, including the empty prefix.

        As in LLMatcher, trg_bytes is the size of one row. The caller owns
        len(draft_tokens) + 1 rows. Rows after a rejection stay untouched.
        """
        if trg_bytes != ((self.vocab_size + 31) // 32) * 4:
            raise ValueError("Invalid buffer size")
        self.unsafe_compute_mask_ptr(trg_ptr, trg_bytes)
        consumed = 0
        try:
            for tid in draft_tokens:
                if not self.consume_token(tid):
                    break
                consumed += 1
                self.unsafe_compute_mask_ptr(trg_ptr + consumed * trg_bytes, trg_bytes)
        finally:
            rollback_matcher_exact(self, consumed)

    def compute_bitmask(self) -> bytes:
        # LLMatcher.compute_bitmask includes a trailing zero word for
        # aligned vocabularies. Its pointer API also accepts the exact size.
        words = np.zeros(self.vocab_size // 32 + 1, dtype=np.uint32)
        self.unsafe_compute_mask_ptr(words.ctypes.data, ((self.vocab_size + 31) // 32) * 4)
        return words.tobytes()

    def compute_logit_bias(self) -> bytes:
        bits = np.unpackbits(np.frombuffer(self.compute_bitmask(), np.uint8), bitorder="little")
        return (bits[: self.vocab_size] * 200).tobytes()

    def consume_token(self, token: int) -> bool:
        return self.try_consume_tokens([token]) == 1

    def consume_tokens(self, tokens: Sequence[int]) -> bool:
        return consume_tokens_non_poisoning(self, tokens, allow_guard_fail_open=False)


class BudgetClosureGuardedMatcher(_MaskMethods):
    """Keep the native grammar authoritative and rewind budget and state together."""

    def __init__(
        self,
        inner: Any,
        guard: BudgetClosureGuard,
        *,
        inner_enforces_ws: bool = False,
        inner_enforces_canon: bool = False,
    ) -> None:
        self._inner = inner
        self._guard = guard
        self._inner_enforces_ws = bool(inner_enforces_ws)
        self._inner_enforces_canon = bool(inner_enforces_canon)
        self.vocab_size = guard.ltok.vocab_size
        self._states = [guard.start]

    @property
    def remaining(self) -> int:
        return max(0, self._guard.max_tokens + 1 - len(self._states))

    def _prefix(self, tokens: Sequence[int]) -> list[int]:
        states = []
        current = self._states[-1]
        for tid in tokens:
            current = self._guard.advance(current, int(tid), self.remaining - len(states))
            if current is None:
                break
            states.append(current)
        return states

    def validate_tokens(self, tokens: Sequence[int]) -> bool:
        toks = [int(t) for t in tokens]
        if not toks:
            return True
        if len(self._prefix(toks)) != len(toks):
            return False
        raw = self._inner.validate_tokens(toks)
        if isinstance(raw, bool):
            return raw
        return int(raw) == len(toks)

    def try_consume_tokens(self, tokens: Sequence[int]) -> int:
        toks = [int(t) for t in tokens]
        if not toks:
            return 0
        states = self._prefix(toks)
        if not states:
            return 0
        n = int(self._inner.try_consume_tokens(toks[: len(states)]))
        if n > 0:
            self._states.extend(states[:n])
        return n

    def can_rollback(self, n: int) -> bool:
        count = int(n)
        if count < 0 or count >= len(self._states):
            return False
        if count == 0:
            return True
        inner_can = getattr(self._inner, "can_rollback", None)
        if callable(inner_can) and not inner_can(count):
            return False
        return True

    def rollback(self, n: int) -> bool:
        count = int(n)
        if not self.can_rollback(count) or (count and self._inner.rollback(count) is False):
            return False
        if count:
            del self._states[-count:]
        return True

    def reset(self) -> bool:
        if self._inner.reset() is False:
            return False
        self._states = [self._guard.start]
        return True

    def deep_copy(self) -> BudgetClosureGuardedMatcher:
        other = type(self)(
            self._inner.deep_copy(),
            self._guard,
            inner_enforces_ws=self._inner_enforces_ws,
            inner_enforces_canon=self._inner_enforces_canon,
        )
        other._states = self._states.copy()
        return other

    def compute_ff_tokens(self) -> list[int]:
        ff = self._inner.compute_ff_tokens()
        return ff[: len(self._prefix(ff))]

    def unsafe_compute_mask_ptr(self, ptr: int, nbytes: int) -> None:
        self._inner.unsafe_compute_mask_ptr(ptr, nbytes)
        mask = np.ctypeslib.as_array((ctypes.c_uint32 * (nbytes // 4)).from_address(ptr))
        st = self._states[-1]
        rem = self.remaining
        feasible = self._guard.restrict(
            mask,
            st,
            rem,
            inner_enforces_ws=self._inner_enforces_ws,
            inner_enforces_canon=self._inner_enforces_canon,
        )
        if not mask.any() and self._inner.compute_ff_tokens():
            if feasible is None:
                feasible = self._guard._build_feasible_mask(st, rem, len(mask))
            # A canonical forced token can be pruned or cost too much. The
            # native validator may still accept a different segmentation.
            for idx in np.flatnonzero(feasible):
                bits = int(feasible[idx])
                while bits:
                    low = bits & -bits
                    tid = int(idx) * 32 + low.bit_length() - 1
                    raw = self._inner.validate_tokens([tid])
                    if raw if isinstance(raw, bool) else (int(raw) == 1):
                        mask[idx] |= np.uint32(low)
                    bits ^= low

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


# A record contains its header, sorted int32 token IDs, uint32 child offsets,
# forced bytes and the path of forced tokens as one-byte edge ordinals.
_TRIE_HEADER = struct.Struct("=IHB?")  # degree, forced byte count, token count, accepting
_TRIE_OFFSET = struct.Struct("=I")
_TRIE_RAM_LIMIT = 1 << 20


_FINITE_GRAPH_VISIT_CAP: int = 200_000


def _count_probe_visits(
    edges: list[dict[int, int]],
    tokens: list[list[int]],
    start: int,
    cap: int,
) -> int:
    """Exact O(V+E) DAG visit count (capped at `cap + 1`) matching `_compile_finite_graph`'s probed DFS."""
    dp: list[int] = [-1] * len(edges)
    seen_leaves: set[int] = set()
    stack: list[tuple[int, bool]] = [(start, False)]
    while stack:
        st, expanded = stack.pop()
        if dp[st] >= 0:
            continue
        ids = tokens[st]
        if not ids:
            seen_leaves.add(st)
            dp[st] = 0
            continue
        if not expanded:
            stack.append((st, True))
            edge_row = edges[st]
            for tid in ids:
                ch = edge_row[tid]
                if ch != -1 and dp[ch] < 0:
                    stack.append((ch, False))
        else:
            total = 1
            edge_row = edges[st]
            for tid in ids:
                ch = edge_row[tid]
                if ch != -1:
                    total += dp[ch]
                    if total > cap:
                        return cap + 1
            dp[st] = total
    return min(cap + 1, dp[start] + len(seen_leaves))


def _compile_finite_graph(
    ltok: Any,
    values: Sequence[str | bytes],
    reference: Any,
    *,
    static_blocked: AbstractSet[int] | None = None,
) -> tuple[bytes, int, int]:
    """Merge suffixes only after their forced paths and all their children agree."""
    longest = max((len(v.encode() if isinstance(v, str) else v) for v in values), default=0)
    # Reserve histories, views and cursor metadata for the template and B=16.
    # Bound recursive compilation independently of the compressed graph size.
    limit = _TRIE_RAM_LIMIT - 17 * (1536 + 48 * (longest + 2))
    if longest > 256:
        raise _UnsupportedDFA
    rows, start, final = _finite_bytes(values)
    blocked = frozenset(static_blocked) if static_blocked else None
    edges = list(_token_edges(ltok, rows, static_blocked=blocked))
    if blocked:
        # Fail open to native guarded matcher if static blocking empties any non-terminal state
        # (matching CanonBPEStaticGuard fail_open=True and preserving is_stopped() parity).
        for state in range(len(rows)):
            if rows[state] and not edges[state]:
                raise _UnsupportedDFA
    suffixes = []
    whole = []
    for state in range(len(rows)):
        suffix = bytearray()
        idx = state
        while idx not in final and len(rows[idx]) == 1:
            ((byte, idx),) = rows[idx].items()
            suffix.append(byte)
        suffixes.append(bytes(suffix))
        whole.append(not rows[idx])
        if state in final and edges[state]:
            edges[state].update(dict.fromkeys(ltok.eos_tokens, -1))
    tokens = [sorted(row) for row in edges]
    # Offset zero denotes a consumed EOS, distinct from a terminal string.
    data = bytearray(_TRIE_HEADER.pack(0, 0, 0, True))
    intern = {}
    static = {}
    is_canonical = bool(ltok.is_canonical)
    probe = reference.deep_copy() if reference is not None and is_canonical else None
    if probe is not None and _count_probe_visits(edges, tokens, start, _FINITE_GRAPH_VISIT_CAP) > _FINITE_GRAPH_VISIT_CAP:
        raise _UnsupportedDFA
    probe_ff = probe.compute_ff_tokens if probe is not None else None
    probe_try = probe.try_consume_tokens if probe is not None else None
    probe_rb = probe.rollback if probe is not None else None
    pack_hdr = _TRIE_HEADER.pack
    pack_struct = struct.pack
    visits = 0

    def visit(state: int) -> int:
        nonlocal visits
        cached = static.get(state)
        if cached is not None:
            return cached
        visits += 1
        # BPE splits can be exponential even when the minimized trie is tiny.
        if visits > _FINITE_GRAPH_VISIT_CAP:
            raise _UnsupportedDFA
        ids = tokens[state]
        if not ids and state not in final:
            raise _UnsupportedDFA
        suffix = suffixes[state]
        ff = []
        if suffix and is_canonical:
            if probe_ff is not None:
                ff = probe_ff()
            elif whole[state]:
                ff = ltok.tokenize_bytes(suffix)
            else:
                ff = ltok.tokenize_partial(suffix)[0]
        # Record the *whole* native decision, including noncanonical splits.
        # Re-evaluating tokenization on the suffix alone loses left context.
        path = bytearray()
        idx = state
        for tid in ff:
            ordinal = bisect_left(tokens[idx], tid)
            if ordinal >= 256 or tid not in edges[idx] or len(path) == 255:
                raise _UnsupportedDFA
            path.append(ordinal)
            idx = edges[idx][tid]
        children = []
        edge_row = edges[state]
        for tid in ids:
            child = edge_row[tid]
            if child == -1:
                children.append(0)
                continue
            if child not in static and probe_try is not None:
                if probe_try([tid]) != 1:
                    raise _UnsupportedDFA
                children.append(visit(child))
                if not probe_rb(1):
                    raise _UnsupportedDFA
            else:
                children.append(visit(child))
        key = (state, bytes(path), tuple(children))
        offset = intern.get(key)
        if offset is None:
            offset = intern[key] = len(data)
            n_ids = len(ids)
            data.extend(pack_hdr(n_ids, len(suffix), len(path), state in final))
            data.extend(pack_struct(f"={n_ids}i{n_ids}I", *ids, *children))
            data.extend(suffix)
            data.extend(path)
            if len(data) > limit:
                raise _UnsupportedDFA
        if probe is None or not ids:
            static[state] = offset
        return offset

    try:
        root = visit(start)
    finally:
        # Break the recursive closure's cycle so compiler scratch and the
        # native probe are released even on an over-budget fallback.
        visit = None
    return bytes(data), root, len(rows)


class FiniteSetTrieMatcher(_MaskMethods):
    """A shared, immutable token graph with a private, reversible cursor.

    Native forced tokens may depend on the tokenization of the entire prefix.
    Compile every reachable split before merging equivalent continuations.
    GrammarHelper keeps the native matcher when compilation exceeds its bounds.
    """

    def __init__(
        self,
        ltok: Any,
        values: Sequence[str | bytes],
        *,
        reference: Any = None,
        static_blocked: AbstractSet[int] | None = None,
    ) -> None:
        self._data, self._start, states = _compile_finite_graph(
            ltok, values, reference, static_blocked=static_blocked,
        )
        self.vocab_size = ltok.vocab_size
        eos_arr = np.unique(np.asarray(ltok.eos_tokens, dtype=np.int32))
        eos_arr.setflags(write=False)
        self._eos = eos_arr
        self._HISTORY_LIMIT = max(256, states + 1)
        self.reset()

    def _refresh(self) -> None:
        offset = self._states[-1]
        degree, size, count, self._accepting = _TRIE_HEADER.unpack_from(self._data, offset)
        start = offset + _TRIE_HEADER.size
        self._stopped = not degree
        if not degree:
            self._allowed = self._eos
        else:
            if count:
                start += 4 * self._data[start + 8 * degree + size]
            self._allowed = np.frombuffer(self._data, np.int32, 1 if count else degree, start)

    def allowed_token_ids(self) -> np.ndarray:
        """Return sorted, read-only original IDs for this sampling step."""
        return self._allowed

    def unsafe_compute_mask_ptr(self, ptr: int, nbytes: int) -> None:
        if nbytes < (self.vocab_size + 31) // 32 * 4:
            raise ValueError("Token mask buffer too small")
        mask = np.ctypeslib.as_array((ctypes.c_uint32 * (nbytes // 4)).from_address(ptr))
        mask.fill(0)
        ids = self.allowed_token_ids().astype(np.uint32, copy=False)
        np.bitwise_or.at(mask, ids >> 5, np.uint32(1) << (ids & 31))

    def _walk(self, tokens: Sequence[int], commit: bool) -> int:
        state = self._states[-1]
        consumed = 0
        for tid in tokens:
            if not 0 <= tid < self.vocab_size:
                break
            degree = _TRIE_OFFSET.unpack_from(self._data, state)[0]
            start = state + _TRIE_HEADER.size
            ids = memoryview(self._data)[start : start + 4 * degree].cast("i")
            index = bisect_left(ids, int(tid))
            if index == degree or ids[index] != tid:
                break
            state = _TRIE_OFFSET.unpack_from(self._data, start + 4 * (degree + index))[0]
            consumed += 1
            if commit:
                self._states.append(state)
        if commit and consumed:
            self._refresh()
        return consumed

    def validate_tokens(self, tokens: Sequence[int]) -> int:
        return self._walk(tokens, False)

    def try_consume_tokens(self, tokens: Sequence[int]) -> int:
        return self._walk(tokens, True)

    def compute_ff_tokens(self) -> list[int]:
        state = self._states[-1]
        degree, size, count, _ = _TRIE_HEADER.unpack_from(self._data, state)
        pos = state + _TRIE_HEADER.size + 8 * degree + size
        result = []
        for index in self._data[pos : pos + count]:
            degree = _TRIE_OFFSET.unpack_from(self._data, state)[0]
            token = state + _TRIE_HEADER.size + 4 * index
            result.append(_TRIE_OFFSET.unpack_from(self._data, token)[0])
            state = _TRIE_OFFSET.unpack_from(self._data, token + 4 * degree)[0]
        return result

    def compute_ff_bytes(self) -> bytes:
        state = self._states[-1]
        degree, size, _, _ = _TRIE_HEADER.unpack_from(self._data, state)
        pos = state + _TRIE_HEADER.size + 8 * degree
        return self._data[pos : pos + size]

    def is_accepting(self) -> bool:
        return self._accepting

    def is_stopped(self) -> bool:
        return self._stopped

    def stop_reason(self) -> str:
        if self._states[-1] == 0:
            return "EndOfSentence"
        return "NoExtension" if self.is_stopped() else "NotStopped"

    def is_error(self) -> bool:
        return False

    def get_error(self) -> str:
        return ""

    def get_grammar_warnings(self) -> list[str]:
        return []

    def get_capture(self, name: str) -> None:
        return None

    def get_captures(self) -> list[tuple[str, bytes]]:
        return []

    def can_rollback(self, n: int) -> bool:
        return 0 <= n < len(self._states)

    def rollback(self, n: int) -> bool:
        if not self.can_rollback(n):
            return False
        if n:
            del self._states[-n:]
            self._refresh()
        return True

    def reset(self) -> bool:
        self._states = [self._start]
        self._refresh()
        return True

    def deep_copy(self) -> FiniteSetTrieMatcher:
        other = copy.copy(self)
        other._states = self._states.copy()
        return other


class GrammarHelper:
    """Compile a shared grammar and create independent per-request cursors.

    `max_tokens` counts the forced prefix and all generated JSON tokens. It
    enables closure for ordered, required-only closed objects, strings, string
    enums, integers, booleans and null. `finite_set_trie` accelerates top-level
    string enums when no budget was requested. Unsupported schemas, unordered
    keys and other guards keep native behavior. Inspect `budget_guard` to
    distinguish unsupported schemas from an infeasible budget (ValueError).
    """

    @classmethod
    def _resolve_init_params(
        cls,
        tokenizer: Any,
        schema: str | dict[str, Any],
        new_to_old: np.ndarray | None = None,
        *,
        whitespace_flexible: bool | None = False,
        max_whitespace_run: int | None = 0,
        eos_token_id: int | None = None,
        separators: tuple[str, str] | None = None,
        canon_bpe_tier_a: bool = False,
        unordered_object_keys: bool = False,
        max_tokens: int | None = None,
        finite_set_trie: bool = False,
        budget_full_vocab: bool = False,
        _allow_ws_guard_when_fixed: bool = False,
    ) -> dict[str, Any]:
        schema_str = normalize_json_schema(schema)
        ltok = tokenizer.llguidance_tokenizer() if hasattr(tokenizer, "llguidance_tokenizer") else tokenizer
        eff_eos = int(
            eos_token_id
            if eos_token_id is not None
            else getattr(tokenizer, "eos_token_id", getattr(ltok, "eos_token", 0))
        )
        eff_separators = (
            separators
            if separators is not None
            else ((",", ": ") if whitespace_flexible is None else (",", ":"))
        )
        eff_ws_flex = bool(whitespace_flexible)
        if max_whitespace_run is None:
            eff_max_ws = DEFAULT_MAX_WHITESPACE_RUN if eff_ws_flex else 0
        else:
            eff_max_ws = int(max_whitespace_run)
            if eff_max_ws < 0:
                raise ValueError(f"max_whitespace_run must be >= 0 (0 disables), got {max_whitespace_run}")
            if not eff_ws_flex and not _allow_ws_guard_when_fixed:
                eff_max_ws = 0
        eff_max_tokens: int | None = None
        if max_tokens is not None:
            if isinstance(max_tokens, bool):
                raise ValueError(f"max_tokens must be an integer or None, got {max_tokens!r}")
            eff_max_tokens = int(max_tokens)
            if eff_max_tokens < 0:
                raise ValueError("max_tokens must be nonnegative")
        vocab_sig = _compute_vocab_sig(int(ltok.vocab_size), new_to_old)
        return {
            "schema_str": schema_str,
            "ltok": ltok,
            "eos_token_id": eff_eos,
            "separators": eff_separators,
            "whitespace_flexible": eff_ws_flex,
            "max_whitespace_run": eff_max_ws,
            "canon_bpe_tier_a": bool(canon_bpe_tier_a),
            "unordered_object_keys": bool(unordered_object_keys),
            "max_tokens": eff_max_tokens,
            "finite_set_trie": bool(finite_set_trie),
            "budget_full_vocab": bool(budget_full_vocab),
            "vocab_sig": vocab_sig,
        }

    def __init__(
        self,
        tokenizer: Any,
        schema: str | dict[str, Any],
        new_to_old: np.ndarray | None = None,
        *,
        whitespace_flexible: bool | None = False,
        max_whitespace_run: int | None = 0,
        eos_token_id: int | None = None,
        separators: tuple[str, str] | None = None,
        canon_bpe_tier_a: bool = False,
        unordered_object_keys: bool = False,
        max_tokens: int | None = None,
        finite_set_trie: bool = False,
        budget_full_vocab: bool = False,
        _allow_ws_guard_when_fixed: bool = False,
    ) -> None:
        llguidance = _import_llguidance()
        resolved = GrammarHelper._resolve_init_params(
            tokenizer,
            schema,
            new_to_old,
            whitespace_flexible=whitespace_flexible,
            max_whitespace_run=max_whitespace_run,
            eos_token_id=eos_token_id,
            separators=separators,
            canon_bpe_tier_a=canon_bpe_tier_a,
            unordered_object_keys=unordered_object_keys,
            max_tokens=max_tokens,
            finite_set_trie=finite_set_trie,
            budget_full_vocab=budget_full_vocab,
            _allow_ws_guard_when_fixed=_allow_ws_guard_when_fixed,
        )
        self.tokenizer = tokenizer
        self.schema_str: str = resolved["schema_str"]
        if (max_tokens is not None or finite_set_trie) and re.search(r"[\ud800-\udfff]", self.schema_str):
            # The native compiler also requires UTF-8. Reject invalid scalar
            # values before crossing its Python/Rust string boundary.
            raise _UnsupportedDFA("JSON schema contains a surrogate that cannot be encoded as UTF-8")
        self.schema_obj: dict[str, Any] = json.loads(self.schema_str)
        self.ltok = resolved["ltok"]
        self.eos_token_id: int = resolved["eos_token_id"]
        self.separators: tuple[str, str] = resolved["separators"]
        self.whitespace_flexible: bool = resolved["whitespace_flexible"]
        self.max_whitespace_run: int = resolved["max_whitespace_run"]
        self.unordered_object_keys: bool = bool(resolved["unordered_object_keys"])
        self.gram, m = _compile_json_schema_grammar(
            llguidance,
            self.ltok,
            self.schema_str,
            self.schema_obj,
            separators=self.separators,
            whitespace_flexible=self.whitespace_flexible,
            unordered_object_keys=self.unordered_object_keys,
        )
        self.upfront_ff: list[int] = list(m.compute_ff_tokens())
        self.new_to_old, self.k_word, self.k_bit, self._vocab_sig = _resolve_vocab_arrays(
            int(self.ltok.vocab_size),
            new_to_old,
        )
        self._is_identity_vocab: bool = bool(
            len(self.new_to_old) <= int(self.ltok.vocab_size)
            and np.array_equal(
                self.new_to_old,
                np.arange(len(self.new_to_old), dtype=self.new_to_old.dtype),
            )
        )
        n_words = (int(self.ltok.vocab_size) + 31) // 32
        self._mask_lock = threading.Lock()
        self._mask_buf = np.empty(n_words, dtype=np.uint32)
        self._mask_ptr = int(self._mask_buf.ctypes.data)
        self._mask_nbytes = int(self._mask_buf.nbytes)
        self._llguidance = llguidance
        self.canon_bpe_tier_a = bool(resolved["canon_bpe_tier_a"])
        self._canon_bpe_profile: CanonBPEProfile | None = (
            get_canon_bpe_profile(self.ltok, include_other_valid=False) if self.canon_bpe_tier_a else None
        )
        self._ws_profile: WhitespaceProfile | None = (
            get_whitespace_profile(self.ltok) if self.max_whitespace_run > 0 else None
        )

        self.max_tokens: int | None = resolved["max_tokens"]
        self.finite_set_trie: bool = bool(resolved["finite_set_trie"])
        self.budget_full_vocab: bool = bool(resolved["budget_full_vocab"])
        self.budget_guard: BudgetClosureGuard | None = None
        self._finite_matcher: FiniteSetTrieMatcher | None = None
        # Compose BudgetClosureGuard over the exact filtered product automaton
        # (including default WhitespaceGuard & CanonBPEStaticGuard), and compile
        # unwrapped guard-aware FiniteSetTrieMatcher for top-level JSON string enums.
        if self.max_tokens is not None and not (self.unordered_object_keys or m.is_error()):
            try:
                use_full_budget_vocab = (
                    new_to_old is None
                    or self.budget_full_vocab
                    or (self._is_identity_vocab and len(self.new_to_old) == int(self.ltok.vocab_size))
                )
                budget_n2o = None if use_full_budget_vocab else self.new_to_old
                budget_vocab_sig = (
                    _compute_vocab_sig(int(self.ltok.vocab_size), None)
                    if use_full_budget_vocab
                    else self._vocab_sig
                )
                self.budget_guard = BudgetClosureGuard(
                    self.ltok,
                    self.schema_obj,
                    self.max_tokens,
                    separators=self.separators,
                    whitespace_flexible=self.whitespace_flexible,
                    new_to_old=budget_n2o,
                    canon_bpe_profile=self._canon_bpe_profile,
                    eos_token_id=self.eos_token_id,
                    ws_profile=self._ws_profile,
                    max_whitespace_run=self.max_whitespace_run,
                    schema_str=self.schema_str,
                    vocab_sig=budget_vocab_sig,
                )
                probe_inner: Any = m
                has_canon_inner = self._canon_bpe_profile is not None
                has_ws_inner = self._ws_profile is not None and self.max_whitespace_run > 0
                if has_canon_inner:
                    assert self._canon_bpe_profile is not None
                    probe_inner = CanonBPEGuardedMatcher(
                        probe_inner,
                        CanonBPEStaticGuard(
                            self._canon_bpe_profile,
                            eos_token_id=self.eos_token_id,
                            fail_open=False,
                        ),
                        enforce_dynamic=False,
                    )
                if has_ws_inner:
                    assert self._ws_profile is not None
                    probe_inner = WhitespaceGuardedMatcher(
                        probe_inner,
                        WhitespaceGuard(
                            self.max_whitespace_run,
                            self._ws_profile,
                            fail_open=False,
                        ),
                    )
                self.upfront_ff = BudgetClosureGuardedMatcher(
                    probe_inner,
                    self.budget_guard,
                    inner_enforces_ws=has_ws_inner,
                    inner_enforces_canon=has_canon_inner,
                ).compute_ff_tokens()
            except _UnsupportedDFA:
                pass
        elif self.finite_set_trie and not (self.unordered_object_keys or m.is_error()):
            try:
                lits = _json_literals(self.schema_obj)
                # Top-level JSON string literals start & end with '"' (0x22), stay strictly
                # in_string=True across every interior byte, and terminate at zero-extension leaves,
                # so WhitespaceGuard(limit >= 1) is mathematically vacuous whenever EOS fits limit.
                ws_vacuous = True
                if self._ws_profile is not None and self.max_whitespace_run > 0:
                    ws_lead = self._ws_profile.leading_ws
                    vsz = int(self.ltok.vocab_size)
                    ws_vacuous = (
                        all(len(lit) >= 2 and lit[0] == 0x22 and lit[-1] == 0x22 for lit in lits)
                        and all(
                            int(ws_lead[int(tid)]) <= self.max_whitespace_run
                            for tid in self.ltok.eos_tokens
                            if 0 <= int(tid) < vsz
                        )
                    )
                if ws_vacuous:
                    static_blocked: frozenset[int] | None = None
                    if self._canon_bpe_profile is not None and self._canon_bpe_profile.static_blocked_ids:
                        exempt = {int(t) for t in self.ltok.eos_tokens}
                        exempt.add(int(self.eos_token_id))
                        static_blocked = self._canon_bpe_profile.static_blocked_ids - exempt
                    self._finite_matcher = FiniteSetTrieMatcher(
                        self.ltok,
                        lits,
                        reference=m,
                        static_blocked=static_blocked,
                    )
                    self.upfront_ff = self._finite_matcher.compute_ff_tokens()
            except _UnsupportedDFA:
                pass

    def new_matcher(self, *, consume_upfront: bool = True):
        if self._finite_matcher is not None:
            # Guard-aware unwrapped FiniteSetTrieMatcher: CanonBPE static exclusions are compiled
            # into the trie and WhitespaceGuard(limit>=1) is vacuous on top-level JSON string enums,
            # keeping type(m).allowed_token_ids sparse scoring active on default engine configs.
            m: Any = self._finite_matcher.deep_copy()
            if consume_upfront and self.upfront_ff:
                consume_tokens_non_poisoning(
                    m,
                    self.upfront_ff,
                    allow_guard_fail_open=False,
                    vocab_size=int(self.ltok.vocab_size),
                )
            return m
        m = self._llguidance.LLMatcher(self.ltok, self.gram)
        guaranteed = self.budget_guard is not None
        has_canon_inner = self._canon_bpe_profile is not None
        has_ws_inner = self._ws_profile is not None and self.max_whitespace_run > 0
        if has_canon_inner:
            assert self._canon_bpe_profile is not None
            m = CanonBPEGuardedMatcher(
                m,
                CanonBPEStaticGuard(
                    self._canon_bpe_profile,
                    eos_token_id=self.eos_token_id,
                    fail_open=not guaranteed,
                ),
                enforce_dynamic=False,
            )
        if has_ws_inner:
            assert self._ws_profile is not None
            m = WhitespaceGuardedMatcher(
                m,
                WhitespaceGuard(
                    self.max_whitespace_run,
                    self._ws_profile,
                    fail_open=not guaranteed,
                ),
            )
        if self.budget_guard is not None:
            m = BudgetClosureGuardedMatcher(
                m,
                self.budget_guard,
                inner_enforces_ws=has_ws_inner,
                inner_enforces_canon=has_canon_inner,
            )
        if consume_upfront and self.upfront_ff:
            consume_tokens_non_poisoning(
                m,
                self.upfront_ff,
                allow_guard_fail_open=not guaranteed,
                vocab_size=int(self.ltok.vocab_size),
            )
        return m

    def active_valid_mask(self, matcher: Any) -> np.ndarray:
        """Snapshot the current grammar and guard mask in active output-row order."""
        with self._mask_lock:
            matcher.unsafe_compute_mask_ptr(self._mask_ptr, self._mask_nbytes)
            return ((self._mask_buf[self.k_word] >> self.k_bit) & 1) != 0

    def _active_candidate_rows(self, ids: np.ndarray) -> np.ndarray:
        """Map sparse original IDs into scoring order, preserving first-row ties."""
        if self._is_identity_vocab:
            return ids if len(self.new_to_old) == self.ltok.vocab_size else ids[ids < len(self.new_to_old)]
        inverse = getattr(self, "_sparse_inverse", None)
        if inverse is None:
            # Only allocate an inverse on a sparse miss under a pruned head.
            # Build locally so concurrent readers never see partial results.
            inverse = np.full(self.ltok.vocab_size, -1, dtype=np.int32)
            inverse[self.new_to_old] = np.arange(len(self.new_to_old), dtype=np.int32)
            if np.count_nonzero(inverse >= 0) != len(self.new_to_old):
                # An unusual alias mapping can have multiple rows per token.
                return np.flatnonzero(np.isin(self.new_to_old, ids)).astype(np.int32)
            self._sparse_inverse = inverse
        active = inverse[ids]
        return np.sort(active[active >= 0])

    def pick_valid_token(
        self,
        matcher: Any,
        logits_1d: np.ndarray | Callable[[], np.ndarray],
        argmax_idx: int,
        *,
        temperature: float = 0.0,
        top_p: float = 1.0,
        rng: np.random.Generator | None = None,
        fallback_to_full_vocab: bool = False,
        full_logits_1d: np.ndarray | Callable[[], np.ndarray] | None = None,
        full_candidate_logits_fn: Callable[[np.ndarray], np.ndarray | None] | None = None,
        active_candidate_logits_fn: Callable[[np.ndarray], np.ndarray | None] | None = None,
    ) -> tuple[int, bool]:
        vocab_sz = int(self.ltok.vocab_size)
        if temperature <= 0.0:
            if 0 <= argmax_idx < len(self.new_to_old):
                orig_id = int(self.new_to_old[argmax_idx])
                if matcher.validate_tokens([orig_id]):
                    return orig_id, False
            elif fallback_to_full_vocab and 0 <= argmax_idx < vocab_sz:
                if matcher.validate_tokens([int(argmax_idx)]):
                    return int(argmax_idx), False

        # Only use a matcher's own sparse API. An outer guard may delegate
        # attributes to a trie whose candidates do not include that guard.
        if callable(getattr(type(matcher), "allowed_token_ids", None)):
            raw_ids = matcher.allowed_token_ids()
            ids = (
                raw_ids
                if isinstance(raw_ids, np.ndarray) and raw_ids.dtype == np.int32 and raw_ids.ndim == 1
                else np.asarray(raw_ids, dtype=np.int32)
            )
            active = self._active_candidate_rows(ids)
            if active.size >= 1:
                n_act = len(self.new_to_old)
                if callable(logits_1d) and active_candidate_logits_fn is not None:
                    raw = active_candidate_logits_fn(active)
                    if raw is not None and np.shape(raw) == active.shape:
                        orig = active if self._is_identity_vocab else self.new_to_old[active]
                        raw_arr = (
                            raw
                            if isinstance(raw, np.ndarray) and raw.dtype == np.float32
                            else np.asarray(raw, dtype=np.float32)
                        )
                        if temperature <= 0.0:
                            best_c = safe_argmax_1d(raw_arr)
                            picked = int(orig[best_c]) if best_c >= 0 else -1
                        else:
                            picked = _sample_from_logits(
                                raw_arr, orig, temperature=temperature, top_p=top_p, rng=rng,
                            )
                        if picked < 0:
                            eos_ok = (
                                _sorted_contains(orig, self.eos_token_id)
                                if self._is_identity_vocab
                                else bool(np.any(orig == self.eos_token_id))
                            )
                            return (self.eos_token_id if eos_ok else int(orig[0])), True
                        if 0 <= argmax_idx < n_act:
                            masked = not _sorted_contains(active, argmax_idx)
                        elif 0 <= argmax_idx < vocab_sz:
                            masked = not _sorted_contains(ids, argmax_idx)
                        else:
                            masked = active.size < n_act
                        return picked, bool(masked)
                    # The callback declined this row. Fall back to dense logits once.
                    active_candidate_logits_fn = None
                logits_arr = logits_1d() if callable(logits_1d) else logits_1d
                if not isinstance(logits_arr, np.ndarray):
                    logits_arr = np.asarray(logits_arr, dtype=np.float32)
                pruned_logits = (
                    logits_arr[self.new_to_old]
                    if len(logits_arr) >= vocab_sz and n_act < len(logits_arr)
                    else logits_arr
                )
                cand_raw = pruned_logits[active]
                cand_arr = (
                    cand_raw
                    if isinstance(cand_raw, np.ndarray) and cand_raw.dtype == np.float32
                    else np.asarray(cand_raw, dtype=np.float32)
                )
                orig = active if self._is_identity_vocab else self.new_to_old[active]
                if 0 <= argmax_idx < n_act:
                    was_masked = not _sorted_contains(active, argmax_idx)
                elif len(logits_arr) >= vocab_sz and 0 <= argmax_idx < vocab_sz:
                    was_masked = not _sorted_contains(ids, argmax_idx)
                else:
                    raw_best = safe_argmax_1d(pruned_logits)
                    was_masked = True if raw_best < 0 else (not _sorted_contains(active, raw_best))
                if temperature <= 0.0:
                    best_c = safe_argmax_1d(cand_arr)
                    if best_c < 0:
                        eos_ok = (
                            _sorted_contains(orig, self.eos_token_id)
                            if self._is_identity_vocab
                            else bool(np.any(orig == self.eos_token_id))
                        )
                        return (self.eos_token_id if eos_ok else int(orig[0])), True
                    return int(orig[best_c]), bool(was_masked)
                picked = _sample_from_logits(
                    cand_arr, orig, temperature=temperature, top_p=top_p, rng=rng,
                )
                if picked < 0:
                    eos_ok = (
                        _sorted_contains(orig, self.eos_token_id)
                        if self._is_identity_vocab
                        else bool(np.any(orig == self.eos_token_id))
                    )
                    return (self.eos_token_id if eos_ok else int(orig[0])), True
                return picked, bool(was_masked)

        # Single-pass bitmask acquisition: compute `unsafe_compute_mask_ptr()` exactly once under
        # `_mask_lock` across sparse callback, structural dense sparse-word, wide dense, and fallback paths.
        is_id_vocab = getattr(self, "_is_identity_vocab", None)
        if is_id_vocab is None:
            is_id_vocab = bool(
                len(self.new_to_old) <= vocab_sz
                and np.array_equal(
                    self.new_to_old,
                    np.arange(len(self.new_to_old), dtype=self.new_to_old.dtype),
                )
            )
            self._is_identity_vocab = is_id_vocab
        n_act = len(self.new_to_old)
        use_active_cb = callable(logits_1d) and active_candidate_logits_fn is not None

        sparse_cands: np.ndarray | None = None
        allowed: np.ndarray | None = None
        any_allowed = False
        valid_ids: np.ndarray | None = None
        argmax_full_allowed: bool | None = None
        was_masked_fast: bool | None = None
        eos_allowed_fast = False

        with self._mask_lock:
            matcher.unsafe_compute_mask_ptr(self._mask_ptr, self._mask_nbytes)
            if is_id_vocab:
                if n_act > 0:
                    n_act_words = (n_act + 31) >> 5
                    act_words = self._mask_buf[:n_act_words]
                    sparse_word_cap = 4096 if use_active_cb else 512
                    nz_count = int(np.count_nonzero(act_words))
                    if 0 < nz_count <= sparse_word_cap:
                        nz_words = np.flatnonzero(act_words)
                        w_vals = act_words[nz_words]
                        rem_bits = n_act & 31
                        if rem_bits != 0 and int(nz_words[-1]) == n_act_words - 1:
                            w_vals[-1] &= np.uint32((1 << rem_bits) - 1)
                            if w_vals[-1] == 0:
                                nz_words = nz_words[:-1]
                                w_vals = w_vals[:-1]
                        if nz_words.size > 0:
                            any_allowed = True
                            popcnt = int(np.bitwise_count(w_vals).sum())
                            if popcnt <= 4096:
                                wi, bi = np.nonzero(((w_vals[:, None] >> _BIT_SHIFTS_32) & np.uint32(1)) != 0)
                                sparse_cands = ((nz_words[wi] << 5) | bi).astype(np.int32)
                                if 0 <= argmax_idx < n_act:
                                    was_masked_fast = not bool(
                                        (self._mask_buf[argmax_idx >> 5] >> (argmax_idx & 31)) & 1
                                    )
                                elif 0 <= argmax_idx < vocab_sz:
                                    argmax_full_allowed = bool(
                                        (self._mask_buf[argmax_idx >> 5] >> (argmax_idx & 31)) & 1
                                    )
                                eos_orig = int(getattr(self, "eos_token_id", 0))
                                eos_allowed_fast = bool(
                                    0 <= eos_orig < n_act
                                    and ((self._mask_buf[eos_orig >> 5] >> (eos_orig & 31)) & 1)
                                )
                            else:
                                # Fast popcount bailout on >4,096 candidates: unpack once in the same lock.
                                allowed = np.unpackbits(
                                    act_words.view(np.uint8), bitorder="little"
                                )[:n_act].view(np.bool_)
                    elif nz_count > sparse_word_cap:
                        any_allowed = True
                        allowed = np.unpackbits(
                            act_words.view(np.uint8), bitorder="little"
                        )[:n_act].view(np.bool_)
                if not any_allowed and fallback_to_full_vocab:
                    full_bits = np.unpackbits(self._mask_buf.view(np.uint8), bitorder="little")[:vocab_sz]
                    valid_ids = np.flatnonzero(full_bits).astype(np.int32)
                elif any_allowed and sparse_cands is None and not (0 <= argmax_idx < n_act) and 0 <= argmax_idx < vocab_sz:
                    argmax_full_allowed = bool((self._mask_buf[argmax_idx >> 5] >> (argmax_idx & 31)) & 1)
            else:
                allowed = ((self._mask_buf[self.k_word] >> self.k_bit) & 1) != 0
                any_allowed = bool(np.any(allowed))
                if not any_allowed and fallback_to_full_vocab:
                    full_bits = np.unpackbits(self._mask_buf.view(np.uint8), bitorder="little")[:vocab_sz]
                    valid_ids = np.flatnonzero(full_bits).astype(np.int32)
                elif any_allowed and not (0 <= argmax_idx < len(allowed)) and 0 <= argmax_idx < vocab_sz:
                    argmax_full_allowed = bool((self._mask_buf[argmax_idx >> 5] >> (argmax_idx & 31)) & 1)

        if not any_allowed:
            if fallback_to_full_vocab:
                if valid_ids is not None and len(valid_ids) > 0:
                    cand_logits: np.ndarray | None = None
                    if (
                        full_candidate_logits_fn is not None
                        and len(valid_ids) <= 4096
                    ):
                        raw_cand = full_candidate_logits_fn(valid_ids)
                        if raw_cand is not None:
                            cand_arr = np.asarray(raw_cand, dtype=np.float32)
                            if cand_arr.ndim == 1 and len(cand_arr) == len(valid_ids):
                                cand_logits = cand_arr
                    if cand_logits is None:
                        full_arr: np.ndarray | None = None
                        if full_logits_1d is not None:
                            full_arr = np.asarray(
                                full_logits_1d() if callable(full_logits_1d) else full_logits_1d,
                                dtype=np.float32,
                            )
                        else:
                            logits_arr = np.asarray(
                                logits_1d() if callable(logits_1d) else logits_1d,
                                dtype=np.float32,
                            )
                            if len(logits_arr) >= vocab_sz:
                                full_arr = logits_arr
                        if full_arr is not None and len(full_arr) >= vocab_sz:
                            cand_logits = full_arr[valid_ids]
                    if cand_logits is not None:
                        eos_allowed = int(self.eos_token_id) in {int(v) for v in valid_ids}
                        fallback_id = int(self.eos_token_id) if eos_allowed else int(valid_ids[0])
                        if temperature <= 0.0:
                            best_f = safe_argmax_1d(cand_logits)
                            return (int(valid_ids[best_f]) if best_f >= 0 else fallback_id), True
                        picked_f = _sample_from_logits(
                            cand_logits,
                            valid_ids,
                            temperature=temperature,
                            top_p=top_p,
                            rng=rng,
                        )
                        return (picked_f if picked_f >= 0 else fallback_id), True
                    if int(self.eos_token_id) in set(int(v) for v in valid_ids):
                        return self.eos_token_id, True
                    raise ValueError(
                        "Pruned vocabulary yielded no grammar-allowed tokens; fallback_to_full_vocab=True "
                        "requires `full_logits_1d` (or unpruned `logits_1d`) to score full-vocab candidates."
                    )
            return self.eos_token_id, True

        if sparse_cands is not None:
            fallback_tok = (
                int(getattr(self, "eos_token_id", 0))
                if eos_allowed_fast
                else int(sparse_cands[0])
            )
            if use_active_cb:
                assert active_candidate_logits_fn is not None
                raw_active = active_candidate_logits_fn(sparse_cands)
                if raw_active is not None:
                    cand_arr = (
                        raw_active
                        if isinstance(raw_active, np.ndarray) and raw_active.dtype == np.float32
                        else np.asarray(raw_active, dtype=np.float32)
                    )
                    if cand_arr.ndim == 1 and len(cand_arr) == sparse_cands.size:
                        if was_masked_fast is not None:
                            wm_cb = was_masked_fast
                        elif argmax_full_allowed is not None:
                            wm_cb = not argmax_full_allowed
                        else:
                            wm_cb = sparse_cands.size < n_act
                        if temperature <= 0.0:
                            best_c = safe_argmax_1d(cand_arr)
                            return (
                                int(sparse_cands[best_c]) if best_c >= 0 else fallback_tok
                            ), bool(wm_cb if best_c >= 0 else True)
                        picked_c = _sample_from_logits(
                            cand_arr,
                            sparse_cands,
                            temperature=temperature,
                            top_p=top_p,
                            rng=rng,
                        )
                        return (
                            picked_c if picked_c >= 0 else fallback_tok
                        ), bool(wm_cb if picked_c >= 0 else True)
            # Dense structural L1-resident sparse-word path (or declined active_candidate_logits_fn):
            # reuse `sparse_cands` directly without recomputing the mask.
            logits_arr = logits_1d() if callable(logits_1d) else logits_1d
            if not isinstance(logits_arr, np.ndarray):
                logits_arr = np.asarray(logits_arr, dtype=np.float32)
            pruned_logits = (
                logits_arr[:n_act]
                if len(logits_arr) >= vocab_sz and n_act < len(logits_arr)
                else logits_arr
            )
            if was_masked_fast is not None:
                was_masked_sp = was_masked_fast
            elif len(logits_arr) >= vocab_sz and argmax_full_allowed is not None:
                was_masked_sp = not argmax_full_allowed
            else:
                raw_best = safe_argmax_1d(pruned_logits)
                was_masked_sp = True if raw_best < 0 else (not _sorted_contains(sparse_cands, raw_best))
            cand_raw = pruned_logits[sparse_cands]
            cand_arr = (
                cand_raw
                if isinstance(cand_raw, np.ndarray) and cand_raw.dtype == np.float32
                else np.asarray(cand_raw, dtype=np.float32)
            )
            if temperature <= 0.0:
                best_c = safe_argmax_1d(cand_arr)
                return (
                    int(sparse_cands[best_c]) if best_c >= 0 else fallback_tok
                ), bool(was_masked_sp if best_c >= 0 else True)
            picked_c = _sample_from_logits(
                cand_arr,
                sparse_cands,
                temperature=temperature,
                top_p=top_p,
                rng=rng,
            )
            return (
                picked_c if picked_c >= 0 else fallback_tok
            ), bool(was_masked_sp if picked_c >= 0 else True)

        assert allowed is not None

        def _nan_safe_valid_fallback(mask: np.ndarray) -> int:
            eos_orig = int(self.eos_token_id)
            if is_id_vocab:
                if 0 <= eos_orig < len(mask) and bool(mask[eos_orig]):
                    return eos_orig
                valid_new = np.flatnonzero(mask)
                return int(valid_new[0]) if len(valid_new) > 0 else eos_orig
            eos_new_matches = np.flatnonzero(self.new_to_old == eos_orig)
            if len(eos_new_matches) > 0:
                eos_new = int(eos_new_matches[0])
                if 0 <= eos_new < len(mask) and bool(mask[eos_new]):
                    return eos_orig
            valid_new = np.flatnonzero(mask)
            if len(valid_new) > 0:
                return int(self.new_to_old[int(valid_new[0])])
            return eos_orig

        if not is_id_vocab and use_active_cb:
            assert active_candidate_logits_fn is not None
            n_allowed = int(np.count_nonzero(allowed))
            if 1 <= n_allowed <= 4096:
                allowed_active_indices = np.flatnonzero(allowed).astype(np.int32)
                raw_active = active_candidate_logits_fn(allowed_active_indices)
                if raw_active is not None:
                    cand_arr = np.asarray(raw_active, dtype=np.float32)
                    if cand_arr.ndim == 1 and len(cand_arr) == n_allowed:
                        if 0 <= argmax_idx < len(allowed):
                            was_masked_c = not bool(allowed[argmax_idx])
                        elif argmax_full_allowed is not None:
                            was_masked_c = not argmax_full_allowed
                        else:
                            was_masked_c = n_allowed < len(allowed)
                        cand_orig_ids = self.new_to_old[allowed_active_indices]
                        if temperature <= 0.0:
                            best_c = safe_argmax_1d(cand_arr)
                            if best_c < 0:
                                return _nan_safe_valid_fallback(allowed), True
                            return int(cand_orig_ids[best_c]), bool(was_masked_c)
                        picked_c = _sample_from_logits(
                            cand_arr,
                            cand_orig_ids,
                            temperature=temperature,
                            top_p=top_p,
                            rng=rng,
                        )
                        if picked_c < 0:
                            return _nan_safe_valid_fallback(allowed), True
                        return picked_c, bool(was_masked_c)

        logits_arr = logits_1d() if callable(logits_1d) else logits_1d
        if not isinstance(logits_arr, np.ndarray):
            logits_arr = np.asarray(logits_arr, dtype=np.float32)
        pruned_logits = (
            (logits_arr[:n_act] if is_id_vocab else logits_arr[self.new_to_old])
            if len(logits_arr) >= vocab_sz and n_act < len(logits_arr)
            else logits_arr
        )
        if 0 <= argmax_idx < len(allowed):
            was_masked = not bool(allowed[argmax_idx])
        elif len(logits_arr) >= vocab_sz and argmax_full_allowed is not None:
            was_masked = not argmax_full_allowed
        else:
            raw_best = safe_argmax_1d(pruned_logits)
            was_masked = True if raw_best < 0 else (not bool(allowed[raw_best]))
        # Mask forbidden rows strictly to -inf (never finite -1e9), avoiding flatnonzero+gather regression.
        pl = (
            pruned_logits
            if isinstance(pruned_logits, np.ndarray) and pruned_logits.dtype == np.float32
            else np.asarray(pruned_logits, dtype=np.float32)
        )
        masked_logits = np.where(allowed, pl, np.float32(-np.inf))
        if temperature <= 0.0:
            best = safe_argmax_1d(masked_logits)
            if best < 0 or not bool(allowed[best]):
                return _nan_safe_valid_fallback(allowed), True
            return int(best if is_id_vocab else self.new_to_old[best]), bool(was_masked)
        picked = _sample_from_logits(
            masked_logits, self.new_to_old, temperature=temperature, top_p=top_p, rng=rng
        )
        if picked < 0 or (
            not bool(allowed[0])
            and picked == int(self.new_to_old[0])
            and not bool(np.any(masked_logits > -np.inf))
        ):
            return _nan_safe_valid_fallback(allowed), True
        return picked, bool(was_masked)

    def validate_token_sequence(self, full_ids: Sequence[int]) -> bool:
        """Verify that `full_ids` is strictly accepted from initial state and stops in an accepting state."""
        m = self._llguidance.LLMatcher(self.ltok, self.gram)
        vsz = int(self.ltok.vocab_size)
        idx = 0
        n = len(full_ids)
        while idx < n:
            ff = m.compute_ff_tokens()
            if ff and list(full_ids[idx : idx + len(ff)]) == ff:
                if not consume_tokens_non_poisoning(m, ff, allow_guard_fail_open=True, vocab_size=vsz):
                    return False
                idx += len(ff)
                continue
            tid = int(full_ids[idx])
            if tid < 0 or tid >= vsz or not m.validate_tokens([tid]):
                return False
            if not consume_tokens_non_poisoning(m, [tid], allow_guard_fail_open=True, vocab_size=vsz):
                return False
            idx += 1
        return bool(m.is_stopped() and m.is_accepting())


class GrammarHelperCache:
    """Thread-safe bounded LRU (`max_entries=64`, `<= 4 MiB`) cache for compiled `GrammarHelper` instances."""

    def __init__(self, max_entries: int = DEFAULT_GRAMMAR_CACHE_ENTRIES) -> None:
        if isinstance(max_entries, bool) or int(max_entries) < 1:
            raise ValueError(f"max_entries must be a positive integer, got {max_entries!r}")
        self.max_entries: int = int(max_entries)
        self._lock = threading.Lock()
        self._entries: OrderedDict[tuple[Any, ...], GrammarHelper] = OrderedDict()
        self._hits: int = 0
        self._misses: int = 0

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    def approx_bytes(self) -> int:
        """Approximate resident numpy/mask/DFA/trie byte footprint across cached entries (deduplicating shared tables)."""
        with self._lock:
            seen_ids: set[int] = set()
            total = 0

            def _add_arr(arr: Any) -> None:
                nonlocal total
                if isinstance(arr, np.ndarray) and id(arr) not in seen_ids:
                    seen_ids.add(id(arr))
                    total += int(arr.nbytes)

            def _add_buf(buf: Any) -> None:
                nonlocal total
                if isinstance(buf, (bytes, bytearray, memoryview)) and id(buf) not in seen_ids:
                    seen_ids.add(id(buf))
                    total += len(buf)

            for gh in self._entries.values():
                _add_arr(getattr(gh, "_mask_buf", None))
                _add_arr(getattr(gh, "k_word", None))
                _add_arr(getattr(gh, "k_bit", None))
                bg = getattr(gh, "budget_guard", None)
                if bg is not None:
                    graph = getattr(bg, "_graph", None)
                    if graph is not None:
                        _add_arr(getattr(graph, "active_mask", None))
                        for row_groups in getattr(graph, "groups", ()):
                            for _dest, (_is_idx, arr) in row_groups:
                                _add_arr(arr)
                        for m_groups in getattr(graph, "mode_non_ws", ()):
                            for _dq, _lw, (_is_idx, arr) in m_groups:
                                _add_arr(arr)
                        for m_groups in getattr(graph, "mode_all_ws", ()):
                            for _ds, _w, (_is_idx, arr) in m_groups:
                                _add_arr(arr)
                    else:
                        _add_arr(getattr(bg, "_active", None))
                fm = getattr(gh, "_finite_matcher", None)
                if fm is not None:
                    _add_buf(getattr(fm, "_data", None))
                    _add_arr(getattr(fm, "_eos", None))
            return total

    def stats(self) -> dict[str, int]:
        with self._lock:
            size = len(self._entries)
            hits = self._hits
            misses = self._misses
        return {
            "size": size,
            "max_entries": self.max_entries,
            "hits": hits,
            "misses": misses,
            "approx_bytes": self.approx_bytes(),
        }

    def get_or_compile(
        self,
        tokenizer: Any,
        schema: str | dict[str, Any],
        new_to_old: np.ndarray | None = None,
        *,
        helper_cls: type[GrammarHelper] = GrammarHelper,
        whitespace_flexible: Any = _UNSET,
        separators: Any = _UNSET,
        max_whitespace_run: Any = _UNSET,
        eos_token_id: Any = _UNSET,
        canon_bpe_tier_a: Any = _UNSET,
        unordered_object_keys: Any = _UNSET,
        max_tokens: Any = _UNSET,
        finite_set_trie: Any = _UNSET,
        budget_full_vocab: Any = _UNSET,
        **extra_kwargs: Any,
    ) -> GrammarHelper:
        """Return a cached `helper_cls` for `(schema, layout, guard, vocab_sig)` or compile outside the lock."""
        resolve_fn = getattr(helper_cls, "_resolve_init_params", GrammarHelper._resolve_init_params)
        init_names, init_has_varkw = _callable_accepted_kwargs(helper_cls.__init__)
        resolve_names, resolve_has_varkw = _callable_accepted_kwargs(resolve_fn)

        resolve_kw: dict[str, Any] = {}
        init_kw: dict[str, Any] = {}
        if whitespace_flexible is not _UNSET:
            resolve_kw["whitespace_flexible"] = whitespace_flexible
            init_kw["whitespace_flexible"] = whitespace_flexible
        if max_whitespace_run is not _UNSET:
            resolve_kw["max_whitespace_run"] = max_whitespace_run
            init_kw["max_whitespace_run"] = max_whitespace_run
        if eos_token_id is not _UNSET:
            resolve_kw["eos_token_id"] = eos_token_id
            init_kw["eos_token_id"] = eos_token_id
        if separators is not _UNSET:
            resolve_kw["separators"] = separators
            if separators is not None or "separators" in init_names or init_has_varkw:
                init_kw["separators"] = separators
        if canon_bpe_tier_a is not _UNSET and canon_bpe_tier_a is not None:
            accepts_canon = "canon_bpe_tier_a" in init_names or init_has_varkw
            if not accepts_canon:
                if bool(canon_bpe_tier_a):
                    raise ValueError(
                        f"canon_bpe_tier_a=True is strictly Gemma-4-only (Row 190); unsupported by {helper_cls.__name__}"
                    )
            else:
                init_kw["canon_bpe_tier_a"] = bool(canon_bpe_tier_a)
                if "canon_bpe_tier_a" in resolve_names or resolve_has_varkw:
                    resolve_kw["canon_bpe_tier_a"] = bool(canon_bpe_tier_a)
        if unordered_object_keys is not _UNSET and unordered_object_keys is not None:
            accepts_unordered = "unordered_object_keys" in init_names or init_has_varkw
            if not accepts_unordered:
                if bool(unordered_object_keys):
                    raise ValueError(f"unordered_object_keys=True is unsupported by {helper_cls.__name__}")
            else:
                init_kw["unordered_object_keys"] = bool(unordered_object_keys)
                if "unordered_object_keys" in resolve_names or resolve_has_varkw:
                    resolve_kw["unordered_object_keys"] = bool(unordered_object_keys)

        if max_tokens is not _UNSET and max_tokens is not None:
            accepts_mt = "max_tokens" in init_names or init_has_varkw
            if not accepts_mt:
                raise ValueError(f"max_tokens is unsupported by {helper_cls.__name__}")
            init_kw["max_tokens"] = max_tokens
            if "max_tokens" in resolve_names or resolve_has_varkw:
                resolve_kw["max_tokens"] = max_tokens
        if finite_set_trie is not _UNSET and finite_set_trie is not None:
            accepts_fst = "finite_set_trie" in init_names or init_has_varkw
            if not accepts_fst:
                if bool(finite_set_trie):
                    raise ValueError(f"finite_set_trie=True is unsupported by {helper_cls.__name__}")
            else:
                init_kw["finite_set_trie"] = bool(finite_set_trie)
                if "finite_set_trie" in resolve_names or resolve_has_varkw:
                    resolve_kw["finite_set_trie"] = bool(finite_set_trie)
        if budget_full_vocab is not _UNSET and budget_full_vocab is not None:
            accepts_bfv = "budget_full_vocab" in init_names or init_has_varkw
            if not accepts_bfv:
                if bool(budget_full_vocab):
                    raise ValueError(f"budget_full_vocab=True is unsupported by {helper_cls.__name__}")
            else:
                init_kw["budget_full_vocab"] = bool(budget_full_vocab)
                if "budget_full_vocab" in resolve_names or resolve_has_varkw:
                    resolve_kw["budget_full_vocab"] = bool(budget_full_vocab)

        for ek, ev in extra_kwargs.items():
            init_kw[ek] = ev
            if ek in resolve_names or resolve_has_varkw:
                resolve_kw[ek] = ev

        resolved = resolve_fn(tokenizer, schema, new_to_old, **resolve_kw)
        ltok = resolved["ltok"]
        extra_key = tuple(sorted((k, _canonicalize_cache_val(v)) for k, v in extra_kwargs.items()))
        cache_key = (
            helper_cls,
            resolved["schema_str"],
            resolved["whitespace_flexible"],
            resolved["separators"],
            resolved["max_whitespace_run"],
            resolved["eos_token_id"],
            resolved["canon_bpe_tier_a"],
            bool(resolved.get("unordered_object_keys", False)),
            resolved.get("max_tokens", None),
            bool(resolved.get("finite_set_trie", False)),
            bool(resolved.get("budget_full_vocab", False)),
            resolved["vocab_sig"],
            (id(ltok), int(ltok.vocab_size)),
            extra_key,
        )
        with self._lock:
            existing = self._entries.get(cache_key)
            if existing is not None and existing.ltok is ltok:
                self._entries.move_to_end(cache_key)
                self._hits += 1
                return existing

        compiled = helper_cls(tokenizer, resolved["schema_str"], new_to_old, **init_kw)

        with self._lock:
            existing = self._entries.get(cache_key)
            if existing is not None and existing.ltok is ltok:
                self._entries.move_to_end(cache_key)
                self._hits += 1
                return existing
            self._misses += 1
            self._entries[cache_key] = compiled
            self._entries.move_to_end(cache_key)
            while len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)
            return compiled


def pick_valid_token_safe(
    g_slot: Any,
    model: Any,
    matcher: Any,
    logits_1d: np.ndarray | Callable[[], np.ndarray],
    argmax_j: int,
    *,
    x_row_mx: Any | None = None,
    temperature: float = 0.0,
    top_p: float = 1.0,
    rng: np.random.Generator | None = None,
) -> tuple[int, bool]:
    """Invoke `pick_valid_token` with lazy `O(K)` / full-vocab logit fallback when pruned vocab misses."""
    can_full = (
        x_row_mx is not None
        and getattr(model, "remapper", None) is not None
        and hasattr(model, "compute_full_vocab_logits_1d")
    )
    can_cand = can_full and callable(getattr(model, "compute_candidate_vocab_logits_1d", None))
    lazy_full = (lambda: model.compute_full_vocab_logits_1d(x_row_mx, apply_softcap=True)) if can_full else None
    lazy_cand = (
        (lambda valid_ids: model.compute_candidate_vocab_logits_1d(x_row_mx, valid_ids, apply_softcap=True))
        if can_cand
        else None
    )
    try:
        return g_slot.pick_valid_token(
            matcher,
            logits_1d,
            argmax_j,
            temperature=temperature,
            top_p=top_p,
            rng=rng,
            fallback_to_full_vocab=can_full,
            full_logits_1d=lazy_full,
            full_candidate_logits_fn=lazy_cand,
        )
    except TypeError:
        try:
            return g_slot.pick_valid_token(
                matcher,
                logits_1d,
                argmax_j,
                temperature=temperature,
                top_p=top_p,
                rng=rng,
                fallback_to_full_vocab=can_full,
                full_logits_1d=lazy_full,
            )
        except TypeError:
            if temperature > 0.0:
                return g_slot.pick_valid_token(
                    matcher, logits_1d, argmax_j, temperature=temperature, top_p=top_p, rng=rng
                )
            return g_slot.pick_valid_token(matcher, logits_1d, argmax_j)


def find_whitespace_guards(matcher: Any) -> list[Any]:
    """Locate all wrapped `WhitespaceGuard` instances across `_inner`, `kind_m`, and `std_m` links."""
    guards: list[Any] = []
    seen_m: set[int] = set()
    seen_g: set[int] = set()
    stack: list[Any] = [matcher]
    while stack:
        cur = stack.pop()
        if cur is None or id(cur) in seen_m:
            continue
        seen_m.add(id(cur))
        guard = getattr(cur, "whitespace_guard", None)
        if (
            guard is not None
            and hasattr(guard, "_history")
            and hasattr(guard, "in_string")
            and id(guard) not in seen_g
        ):
            seen_g.add(id(guard))
            guards.append(guard)
        for child_attr in ("_inner", "kind_m", "std_m"):
            child = getattr(cur, child_attr, None)
            if child is not None:
                stack.append(child)
    return guards


@contextmanager
def preserve_whitespace_guards(matcher: Any, *, enabled: bool = True) -> Iterator[None]:
    """Save/restore all nested `WhitespaceGuard._history` (and live state on error) across zero-clone probes.

    Prevents `_HISTORY_LIMIT=256` erosion on long guarded JSON streams without masking active exceptions.
    Asserts live-state invariance only when the wrapped probe exits normally.
    """
    guards = find_whitespace_guards(matcher) if (enabled and matcher is not None) else []
    if not guards:
        yield
        return
    saved = [(g, (g.in_string, g.escaped, g.run), list(g._history)) for g in guards]
    succeeded = False
    try:
        yield
        succeeded = True
    finally:
        for g, pre_live, pre_hist in saved:
            g._history[:] = pre_hist
            if not succeeded:
                g.in_string, g.escaped, g.run = pre_live
    for g, pre_live, _ in saved:
        if (g.in_string, g.escaped, g.run) != pre_live:
            raise RuntimeError("WhitespaceGuard live state drifted across speculative rollback")


class MatcherRoundTx:
    """Atomic round transaction for a grammar matcher (`zero-clone` fast path + `deep_copy` cap fallback)."""

    __slots__ = (
        "_orig",
        "work",
        "_using_live",
        "_has_zc",
        "_zc_consumed",
        "_staged_tokens",
        "_guard_snaps",
        "_vocab_limit",
    )

    def __init__(self, matcher: Any | None, *, vocab_size: int | None = None) -> None:
        self._orig = matcher
        self._zc_consumed = 0
        self._staged_tokens: list[int] = []
        self._guard_snaps: list[tuple[Any, tuple[Any, Any, Any], list[Any]]] = []
        self._has_zc = False
        self._vocab_limit: int | None = _resolve_vocab_limit(matcher, vocab_size)
        if matcher is None:
            self.work = None
            self._using_live = False
        elif supports_zero_clone_rollback(matcher, 1):
            self.work = matcher
            self._using_live = True
            self._has_zc = True
            self._guard_snaps = [
                (g, (g.in_string, g.escaped, g.run), list(g._history))
                for g in find_whitespace_guards(matcher)
            ]
        elif supports_deep_copy(matcher):
            self.work = matcher.deep_copy()
            self._using_live = False
        else:
            self.work = matcher
            self._using_live = True

    def _restore_guards(self) -> None:
        for g, pre_live, pre_hist in self._guard_snaps:
            g.in_string, g.escaped, g.run = pre_live
            g._history[:] = pre_hist

    def _promote_to_copy_if_needed(self, add_count: int) -> None:
        if not self._using_live or self.work is None or not self._has_zc:
            return
        needed = self._zc_consumed + add_count
        if supports_zero_clone_rollback(self._orig, needed):
            return
        if not supports_deep_copy(self._orig):
            raise RuntimeError(
                f"Grammar matcher rollback capacity exceeded ({needed} tokens) without deep_copy support"
            )
        if self._zc_consumed > 0:
            rollback_matcher_exact(self._orig, self._zc_consumed)
        self._restore_guards()
        self._zc_consumed = 0
        self._using_live = False
        clone = self._orig.deep_copy()
        if self._staged_tokens:
            ok = consume_tokens_non_poisoning(
                clone,
                self._staged_tokens,
                allow_guard_fail_open=True,
                vocab_size=self._vocab_limit,
            )
            if not ok:
                raise RuntimeError("Cloned grammar matcher failed to replay staged tokens")
        self.work = clone

    @staticmethod
    def _unwrap_base_matcher(matcher: Any) -> Any:
        """Unwrap guard / sync wrappers (`kind_m`, `_inner`) down to the unguarded base matcher."""
        cur = matcher
        seen: set[int] = set()
        while cur is not None and id(cur) not in seen:
            seen.add(id(cur))
            kind_m = getattr(cur, "kind_m", None)
            if kind_m is not None:
                cur = kind_m
                continue
            inner = getattr(cur, "_inner", None)
            if inner is not None:
                cur = inner
                continue
            break
        return cur

    @classmethod
    def _base_matcher_accepts_token(
        cls,
        work: Any,
        tok_id: int,
        *,
        vocab_size: int | None = None,
    ) -> bool:
        """Non-destructively verify whether the unguarded base matcher accepts `tok_id`."""
        tid = int(tok_id)
        if tid < 0:
            return False
        eff_vlim = _resolve_vocab_limit(work, vocab_size)
        if eff_vlim is not None and tid >= eff_vlim:
            return False
        base = cls._unwrap_base_matcher(work)
        if base is None or base is work:
            return False
        if eff_vlim is None:
            bm = _raw_bitmask_bytes(base)
            if bm is not None:
                n_bits = len(bm) * 8
                if tid >= n_bits:
                    return False
                if tid >= max(0, n_bits - 32) and not _bitmask_token_allowed(bm, tid):
                    return False
        val_fn = getattr(base, "validate_tokens", None)
        if callable(val_fn):
            raw = val_fn([tid])
            return raw if isinstance(raw, bool) else (int(raw) == 1)
        try_fn = getattr(base, "try_consume_tokens", None)
        rb_fn = getattr(base, "rollback", None)
        if callable(try_fn) and callable(rb_fn):
            n_probe = int(try_fn([tid]))
            if n_probe == 1:
                rollback_matcher_exact(base, 1)
                return True
            return False
        return False

    def _consume_live_zc_span(self, toks: list[int]) -> None:
        """Consume `toks` via non-poisoning `try_consume_tokens`, permitting guard-only fail-open / forced FF commits."""
        eff_vlim = _resolve_vocab_limit(self.work, self._vocab_limit)
        for tid in toks:
            if tid < 0 or (eff_vlim is not None and tid >= eff_vlim):
                raise RuntimeError(
                    f"Grammar matcher rejected out-of-range token {tid} (vocab_limit={eff_vlim})"
                )
        tail_check_below: int | None = None
        if eff_vlim is None:
            bm = _raw_bitmask_bytes(self.work)
            if bm is not None:
                n_bits = len(bm) * 8
                for tid in toks:
                    if tid >= n_bits:
                        raise RuntimeError(
                            f"Grammar matcher rejected out-of-range token {tid} (bitmask_bits={n_bits})"
                        )
                safe_below = max(0, n_bits - 32)
                if any(tid >= safe_below for tid in toks):
                    tail_check_below = safe_below
        pos = 0
        total = len(toks)
        while pos < total:
            if tail_check_below is not None:
                if toks[pos] >= tail_check_below:
                    cur_bm = _raw_bitmask_bytes(self.work)
                    if cur_bm is not None and not _bitmask_token_allowed(cur_bm, toks[pos]):
                        raise RuntimeError(
                            f"Grammar matcher failed to consume token {toks[pos]} (consumed {pos}/{total})"
                        )
                    rem = [toks[pos]]
                else:
                    end = pos + 1
                    while end < total and toks[end] < tail_check_below:
                        end += 1
                    rem = toks[pos:end]
            else:
                rem = toks[pos:]
            n_ok = int(self.work.try_consume_tokens(rem))
            if n_ok > 0:
                self._zc_consumed += n_ok
                self._staged_tokens.extend(rem[:n_ok])
                pos += n_ok
                if pos >= total:
                    return
                if n_ok == len(rem):
                    continue
            rem_tok = toks[pos]
            if self._base_matcher_accepts_token(self.work, rem_tok, vocab_size=eff_vlim):
                ok = self.work.consume_token(rem_tok)
                if ok is False:
                    raise RuntimeError(
                        f"Grammar matcher failed to commit guard-overridden token {rem_tok} (consumed {pos}/{total})"
                    )
                self._zc_consumed += 1
                self._staged_tokens.append(rem_tok)
                pos += 1
            else:
                raise RuntimeError(
                    f"Grammar matcher failed to consume token {rem_tok} (consumed {pos}/{total})"
                )

    def consume_token(self, tok_id: int) -> None:
        if self.work is None:
            return
        tid = int(tok_id)
        self._promote_to_copy_if_needed(1)
        if self._using_live and self._has_zc:
            self._consume_live_zc_span([tid])
        else:
            ok = consume_tokens_non_poisoning(
                self.work,
                [tid],
                allow_guard_fail_open=True,
                vocab_size=self._vocab_limit,
            )
            if not ok:
                raise RuntimeError(f"Grammar matcher failed to consume token {tid}")
            self._staged_tokens.append(tid)

    def consume_tokens(self, tok_ids: Sequence[int]) -> None:
        if self.work is None or not tok_ids:
            return
        toks = [int(t) for t in tok_ids]
        self._promote_to_copy_if_needed(len(toks))
        if self._using_live and self._has_zc:
            self._consume_live_zc_span(toks)
        else:
            ok = consume_tokens_non_poisoning(
                self.work,
                toks,
                allow_guard_fail_open=True,
                vocab_size=self._vocab_limit,
            )
            if not ok:
                raise RuntimeError(f"Grammar matcher failed to consume token span of length {len(toks)}")
            self._staged_tokens.extend(toks)

    def rollback(self) -> None:
        if self._using_live and self._has_zc and self._orig is not None:
            if self._zc_consumed > 0 and supports_zero_clone_rollback(self._orig, self._zc_consumed):
                rollback_matcher_exact(self._orig, self._zc_consumed)
            self._restore_guards()
        self._zc_consumed = 0
        self._staged_tokens.clear()

    def commit(self) -> Any:
        self._zc_consumed = 0
        self._staged_tokens.clear()
        return self.work


_BENIGN_STRUCTURAL_MARKERS: tuple[str, ...] = (
    "\\frac",
    "frac{",
    "\\sqrt",
    "sqrt{",
    "\\left",
    "\\right",
    "\\begin",
    "\\end",
    "\\text",
    "\\cdot",
    "\\times",
    "\\sum",
    "\\prod",
    "\\int",
    "\\lim",
    "\\log",
    "\\sin",
    "\\cos",
    "\\tan",
    "\\boxed",
    "}{",
    "^{",
    "_{",
    "\\\\",
    "$$",
    "<td",
    "</td",
    "<tr",
    "</tr",
    "<th",
    "</th",
    "|",
    "if ",
    "elif ",
    "else:",
    "return",
    "for ",
    "while ",
    "def ",
    "case ",
    '": ',
    '", "',
    '":{',
    '":[',
)


def _is_benign_structural_motif(txt: str) -> bool:
    """Return True for valid LaTeX math, Markdown/HTML tables, code, JSON, or punctuation motifs."""
    if not txt:
        return False
    low = txt.lower()
    if any(m in low for m in _BENIGN_STRUCTURAL_MARKERS):
        return True
    compact = "".join(txt.split())
    if not compact:
        return True
    if all(not ch.isalpha() for ch in compact):
        return True
    return False


def compute_loop_breaker_penalties(
    token_ids: Sequence[int] | None,
    *,
    window: int = 96,
    min_prior_hits: int = 4,
    base_penalty: float = 8.0,
    stop_token_ids: frozenset[int] = frozenset(),
    decode_fn: Callable[[Sequence[int]], str] | None = None,
) -> dict[int, float]:
    """Return `{next_token_id: penalty}` on cyclic (`p=1..8`) or dense 4-gram degenerate repeat loops (`A4_v2`).

    When `decode_fn` is provided, Part 2 (non-consecutive 4-gram penalty) spares benign structural
    LaTeX/Markdown/table/code/JSON motifs while Part 1 still breaks exact back-to-back periodic cycles.
    """
    if not token_ids:
        return {}
    n = len(token_ids)
    out: dict[int, float] = {}

    # 1. Exact consecutive periodic suffix detector (`p=1..8`)
    if n >= 6:
        tail = [int(t) for t in token_ids[-min(n, 32) :]]
        nt = len(tail)
        if nt >= 6 and all(t == tail[-1] for t in tail[-6:-1]):
            d = tail[-1]
            if d not in stop_token_ids:
                out[d] = max(out.get(d, 0.0), float(base_penalty) * 2.0)
        if nt >= 8 and tail[-2:] == tail[-4:-2] == tail[-6:-4] == tail[-8:-6]:
            d = tail[-2]
            if d not in stop_token_ids:
                out[d] = max(out.get(d, 0.0), float(base_penalty) * 2.0)
        for p in range(3, 9):
            if nt >= 3 * p:
                pat = tail[-p:]
                if tail[-2 * p : -p] == pat and tail[-3 * p : -2 * p] == pat:
                    d = pat[0]
                    if d not in stop_token_ids:
                        out[d] = max(out.get(d, 0.0), float(base_penalty) * 2.0)

    # 2. Trailing-window 4-gram frequency check (fires on `(min_prior_hits + 1)`-th occurrence)
    if n >= (3 + min_prior_hits):
        start = max(0, n - int(window))
        a, b, c = int(token_ids[-3]), int(token_ids[-2]), int(token_ids[-1])
        if c in token_ids[start : n - 1]:
            hits: dict[int, int] = {}
            for i in range(start, n - 3):
                if int(token_ids[i]) == a and int(token_ids[i + 1]) == b and int(token_ids[i + 2]) == c:
                    d = int(token_ids[i + 3])
                    if d not in stop_token_ids:
                        hits[d] = hits.get(d, 0) + 1
            for d, cnt in hits.items():
                if cnt >= min_prior_hits:
                    if decode_fn is not None and _is_benign_structural_motif(decode_fn((a, b, c, d))):
                        continue
                    pen = float(base_penalty) * float(min(cnt - min_prior_hits + 1, 3))
                    out[d] = max(out.get(d, 0.0), pen)
    return out


def apply_loop_breaker_penalties_1d(
    row_logits: np.ndarray,
    penalties: dict[int, float],
    old_to_new: np.ndarray | None = None,
) -> tuple[np.ndarray, int]:
    """Copy a 1D logit vector, subtract `penalties` in active-vocab space, and return `(adjusted, argmax_idx)`."""
    adj = np.array(row_logits, copy=True)
    n_o2n = int(len(old_to_new)) if old_to_new is not None else -1
    v_len = int(adj.shape[0])
    for orig_id, pen in penalties.items():
        idx = int(old_to_new[orig_id]) if (old_to_new is not None and 0 <= orig_id < n_o2n) else int(orig_id)
        if 0 <= idx < v_len:
            adj[idx] = np.float32(float(adj[idx]) - float(pen))
    return adj, safe_argmax_1d(adj)


_TABLE_MARKUP_MARKERS: tuple[str, ...] = ("<td", "</td", "<tr", "</tr", "<th", "</th", "|")
_SEPARATOR_PUNCT_CHARS: frozenset[str] = frozenset({"-", "=", "_", ".", ":", "|"})
_DIGIT_RUN_RE = re.compile(r"\d+")
_MULTI_WS_RE = re.compile(r"\s+")
_ALPHA_WORD_RE = re.compile(r"[a-z]{2,}")


def _is_table_or_separator_pattern(txt: str) -> bool:
    """Return True for HTML/GFM table markup or pure Markdown/table divider punctuation."""
    if any(m in txt for m in _TABLE_MARKUP_MARKERS):
        return True
    compact = "".join(txt.split())
    return bool(compact) and set(compact).issubset(_SEPARATOR_PUNCT_CHARS)


def _has_incrementing_line_loop(tail_txt: str) -> bool:
    """Detect incrementing-counter clause/list hallucination loops (e.g. `14. ... 15. ... 23. ...`).

    Normalizes digit runs to `#` so incrementing numbers cannot defeat repetition detection,
    while requiring long prose lines (`>= 28` chars, `>= 3` alphabetic words), `>= 6` repeats,
    `>= 280` repeated characters, and majority tail dominance to avoid false positives on
    legitimate numbered lists, indexes, or forms.
    """
    lines = [ln.strip() for ln in tail_txt.splitlines() if ln.strip()]
    if len(lines) < 6:
        return False
    counts: dict[str, int] = {}
    for ln in lines:
        norm = _MULTI_WS_RE.sub(" ", _DIGIT_RUN_RE.sub("#", ln)).strip().lower()
        if len(norm) < 28 or _is_table_or_separator_pattern(norm):
            continue
        if len(_ALPHA_WORD_RE.findall(norm)) < 3:
            continue
        cnt = counts.get(norm, 0) + 1
        counts[norm] = cnt
        if cnt >= 6 and (cnt * len(norm)) >= 280 and cnt >= (0.5 * len(lines)):
            return True
    return False


def _token_tail_repeat_4gram_rate(token_ids: Sequence[int], *, tail_len: int = 256) -> float:
    """Fraction of repeated 4-grams in the trailing `tail_len` tokens (catches longer-period loops)."""
    n = len(token_ids)
    if n < 16:
        return 0.0
    sub = token_ids[max(0, n - int(tail_len)) :]
    m = len(sub) - 3
    if m <= 0:
        return 0.0
    seen: set[tuple[int, int, int, int]] = set()
    dups = 0
    for i in range(m):
        gram = (int(sub[i]), int(sub[i + 1]), int(sub[i + 2]), int(sub[i + 3]))
        if gram in seen:
            dups += 1
        else:
            seen.add(gram)
    return float(dups) / float(m)


def detect_catastrophic_token_loop(
    token_ids: Sequence[int],
    *,
    min_repeats: int = 16,
    max_period: int = 8,
    decode_fn: Callable[[Sequence[int]], str] | None = None,
    table_min_repeats: int = 40,
    tail_window: int = 128,
    min_tail_tokens: int = 192,
    tail_repeat_rate_threshold: float = 0.60,
    table_tail_repeat_rate_threshold: float = 0.82,
    long_max_period: int = 64,
) -> tuple[int, int] | None:
    """Detect extreme consecutive periodic collapse (`p=1..max_period`) or long-period tail collapse.

    Returns `(period, consecutive_repeats)` (or `(0, len(token_ids))` for aperiodic/tail-4gram collapse)
    without false-flagging normal dense HTML/GFM table markup, else `None`.
    """
    n = len(token_ids)
    req_base = max(4, int(min_repeats))
    if n < req_base:
        return None
    req_tbl = max(req_base, int(table_min_repeats))
    for p in range(1, max(1, int(max_period)) + 1):
        if n < p * req_base:
            continue
        pat = [int(t) for t in token_ids[n - p : n]]
        reps = 1
        pos = n - 2 * p
        while pos >= 0:
            ok = True
            for j in range(p):
                if int(token_ids[pos + j]) != pat[j]:
                    ok = False
                    break
            if not ok:
                break
            reps += 1
            if reps >= req_tbl:
                break
            pos -= p
        if reps >= req_base:
            if decode_fn is not None and reps < req_tbl:
                txt = decode_fn(pat).lower()
                if _is_table_or_separator_pattern(txt):
                    continue
            return (p, reps)

    eff_min_tail = max(int(min_tail_tokens), int(tail_window), 16)
    if n >= eff_min_tail:
        win = max(16, int(tail_window))
        long_win = win * 2
        rep4 = _token_tail_repeat_4gram_rate(token_ids, tail_len=win)
        eval_win = win
        if n >= long_win:
            rep4_long = _token_tail_repeat_4gram_rate(token_ids, tail_len=long_win)
            if rep4_long > rep4:
                rep4 = rep4_long
                eval_win = long_win
        long_match: tuple[int, int] | None = None
        last_tok = int(token_ids[n - 1])
        for p in range(max(1, int(max_period)) + 1, int(long_max_period) + 1):
            if n < 3 * p:
                break
            if int(token_ids[n - 1 - p]) != last_tok:
                continue
            pat = [int(t) for t in token_ids[n - p : n]]
            reps = 1
            pos = n - 2 * p
            while pos >= 0:
                ok = True
                for j in range(p):
                    if int(token_ids[pos + j]) != pat[j]:
                        ok = False
                        break
                if not ok:
                    break
                reps += 1
                pos -= p
            if reps >= 3 and (p * reps) >= 144:
                long_match = (p, reps)
                break

        inc_line_loop = False
        tail_txt_lower: str | None = None
        if long_match is None and rep4 < float(tail_repeat_rate_threshold) and rep4 >= 0.30 and decode_fn is not None:
            chk_win = min(n, max(eval_win, long_win))
            tail_txt_raw = decode_fn(token_ids[-chk_win:])
            tail_txt_lower = tail_txt_raw.lower()
            if not any(m in tail_txt_lower for m in _TABLE_MARKUP_MARKERS):
                inc_line_loop = _has_incrementing_line_loop(tail_txt_raw)

        if long_match is not None or rep4 >= float(tail_repeat_rate_threshold) or inc_line_loop:
            has_table_markup = False
            if decode_fn is not None:
                if tail_txt_lower is None:
                    tail_txt_lower = decode_fn(token_ids[-min(n, eval_win) :]).lower()
                has_table_markup = any(m in tail_txt_lower for m in _TABLE_MARKUP_MARKERS)
            if not has_table_markup:
                return long_match if long_match is not None else (0, n)
            if long_match is not None and long_match[1] >= 6 and (long_match[0] * long_match[1]) >= eff_min_tail:
                return long_match
            if rep4 >= float(table_tail_repeat_rate_threshold):
                return (0, n)
    return None


def is_repeat_loop_abort(
    token_ids: Sequence[int],
    *,
    min_consecutive_4gram: int = 5,
    decode_fn: Callable[[Sequence[int]], str] | None = None,
) -> bool:
    """Return True only on genuine consecutive periodic cycles or catastrophic tail/line loops (`fs-noar`).

    Unlike naive non-consecutive 4-gram counting (which falsely aborts LaTeX `\\frac{1}{`,
    Markdown tables, and Python `if` chains), requires either:
      1. Exact back-to-back repetition of the trailing 4-gram (`>= min_consecutive_4gram` times,
         sparing table/separator punctuation via `decode_fn`), OR
      2. Catastrophic loop detection via `detect_catastrophic_token_loop` (`p=1..64`, tail
         4-gram collapse over >=192 tokens, or incrementing-line hallucination loops).
    """
    n = len(token_ids)
    k = max(2, int(min_consecutive_4gram))
    if n >= 4 * k:
        gram = [int(t) for t in token_ids[n - 4 : n]]
        if all(
            [int(t) for t in token_ids[n - 4 * (r + 1) : n - 4 * r]] == gram
            for r in range(1, k)
        ):
            if decode_fn is None or not _is_table_or_separator_pattern(decode_fn(gram).lower()):
                return True
    return detect_catastrophic_token_loop(token_ids, decode_fn=decode_fn) is not None


class SyncMatcher:
    """Keep a document's narrow matcher aligned with a shared standard matcher without mutating on peek.

    `kind_m` always decides validity, stop state, and accepting state. `compute_ff_tokens()` returns the
    standard matcher's forced prefix whenever it is a prefix of `kind_m`'s forced tokens while synced,
    without mutating `_synced` so speculative peeks and rollbacks preserve exact synchronization history.
    """

    __slots__ = ("kind_m", "std_m", "_synced", "_sync_history")

    def __init__(self, kind_m: Any, std_m: Any) -> None:
        self.kind_m = kind_m
        self.std_m = std_m
        self._synced = std_m is not None
        self._sync_history: list[tuple[bool, bool]] = []

    def _record_consumed(self, tokens: Sequence[int]) -> None:
        toks = [int(t) for t in tokens]
        n = len(toks)
        if n <= 0:
            return
        if self._synced and self.std_m is not None:
            s = int(self.std_m.try_consume_tokens(toks))
            for i in range(n):
                prev_synced = self._synced
                std_did = prev_synced and (i < s)
                self._sync_history.append((prev_synced, std_did))
                if not std_did:
                    self._synced = False
        else:
            for _ in range(n):
                self._sync_history.append((False, False))

    def try_consume_tokens(self, tokens: Sequence[int]) -> int:
        toks = [int(t) for t in tokens]
        if not toks:
            return 0
        eff_vlim = _resolve_vocab_limit(self.kind_m)
        allowed_len = 0
        for tid in toks:
            if tid < 0 or (eff_vlim is not None and tid >= eff_vlim):
                break
            allowed_len += 1
        if allowed_len == 0:
            return 0
        sub = toks[:allowed_len]
        if eff_vlim is None:
            bm = _raw_bitmask_bytes(self.kind_m)
            if bm is not None:
                n_bits = len(bm) * 8
                safe_below = max(0, n_bits - 32)
                trim = 0
                for tid in sub:
                    if tid >= n_bits:
                        break
                    trim += 1
                sub = sub[:trim]
                if not sub:
                    return 0
                if any(tid >= safe_below for tid in sub):
                    consumed = 0
                    for tid in sub:
                        if tid >= safe_below:
                            cur_bm = _raw_bitmask_bytes(self.kind_m)
                            if cur_bm is not None and not _bitmask_token_allowed(cur_bm, tid):
                                break
                        if int(self.kind_m.try_consume_tokens([tid])) != 1:
                            break
                        consumed += 1
                    if consumed > 0:
                        self._record_consumed(sub[:consumed])
                    return consumed
        n = int(self.kind_m.try_consume_tokens(sub))
        if n <= 0:
            return 0
        self._record_consumed(sub[:n])
        return n

    def consume_token(self, tok_id: int) -> bool:
        tid = int(tok_id)
        ok = consume_tokens_non_poisoning(self.kind_m, [tid], allow_guard_fail_open=True)
        if ok:
            self._record_consumed([tid])
        return ok

    def consume_tokens(self, tokens: Sequence[int]) -> bool:
        toks = [int(t) for t in tokens]
        if not toks:
            return True
        ok = consume_tokens_non_poisoning(self.kind_m, toks, allow_guard_fail_open=True)
        if ok:
            self._record_consumed(toks)
        return ok

    def can_rollback(self, count: int) -> bool:
        n = int(count)
        if n <= 0:
            return True
        if n > len(self._sync_history):
            return False
        kind_can = getattr(self.kind_m, "can_rollback", None)
        if callable(kind_can) and not kind_can(n):
            return False
        popped = self._sync_history[-n:]
        std_rb = sum(1 for _, did_std in popped if did_std)
        if std_rb > 0 and self.std_m is not None:
            std_can = getattr(self.std_m, "can_rollback", None)
            if callable(std_can) and not std_can(std_rb):
                return False
        return True

    def rollback(self, count: int) -> bool:
        n = int(count)
        if n <= 0:
            return True
        if not self.can_rollback(n):
            return False
        popped = self._sync_history[-n:]
        std_rb = sum(1 for _, did_std in popped if did_std)
        if self.kind_m.rollback(n) is False:
            return False
        if std_rb > 0 and self.std_m is not None:
            if self.std_m.rollback(std_rb) is False:
                # `kind_m` already rolled back `n` tokens; truncate history and mark desynced
                # so `std_m` is never treated as aligned with `kind_m`.
                del self._sync_history[-n:]
                self._synced = False
                return False
        del self._sync_history[-n:]
        self._synced = popped[0][0]
        return True

    def compute_ff_tokens(self) -> list[int]:
        k_ff = list(self.kind_m.compute_ff_tokens())
        if not self._synced or self.std_m is None or not k_ff:
            return k_ff
        s_ff = list(self.std_m.compute_ff_tokens())
        if len(s_ff) <= len(k_ff) and k_ff[: len(s_ff)] == s_ff:
            return s_ff
        return k_ff

    def unsafe_compute_mask_ptr(self, ptr: int, nbytes: int) -> None:
        self.kind_m.unsafe_compute_mask_ptr(ptr, nbytes)

    def validate_tokens(self, tokens: Sequence[int]) -> bool:
        toks = [int(t) for t in tokens]
        if not toks:
            return True
        eff_vlim = _resolve_vocab_limit(self.kind_m)
        if any(t < 0 or (eff_vlim is not None and t >= eff_vlim) for t in toks):
            return False
        if eff_vlim is None:
            bm = _raw_bitmask_bytes(self.kind_m)
            if bm is not None:
                n_bits = len(bm) * 8
                if any(t >= n_bits for t in toks):
                    return False
                if len(toks) == 1 and toks[0] >= max(0, n_bits - 32) and not _bitmask_token_allowed(bm, toks[0]):
                    return False
        raw = self.kind_m.validate_tokens(toks)
        if isinstance(raw, bool):
            return raw
        return int(raw) == len(toks)

    def is_stopped(self) -> bool:
        return bool(self.kind_m.is_stopped())

    def is_accepting(self) -> bool:
        return bool(self.kind_m.is_accepting())

    def deep_copy(self) -> SyncMatcher:
        """Return an independent `SyncMatcher` cloning `kind_m`, `std_m`, and sync state."""
        kind_copy = self.kind_m.deep_copy() if self.kind_m is not None else None
        std_copy = self.std_m.deep_copy() if self.std_m is not None else None
        cloned = type(self)(kind_copy, std_copy)
        cloned._synced = self._synced
        cloned._sync_history = list(self._sync_history)
        return cloned

    def __getattr__(self, name: str) -> Any:
        return getattr(self.kind_m, name)


def compute_rolling_doc_order(
    suf_ids_list: Sequence[Sequence[int]],
    *,
    b_slots: int = 256,
    sort_by_length: bool = True,
) -> list[int]:
    """Longest-first admission order (preserving input order on ties) when docs outnumber slots."""
    n_docs = len(suf_ids_list)
    if n_docs == 0:
        return []
    eff_b_slots = max(1, min(int(b_slots), n_docs))
    if sort_by_length and n_docs > eff_b_slots:
        return sorted(range(n_docs), key=lambda d: -len(suf_ids_list[d]))
    return list(range(n_docs))


GrammarCacheKey = (
    str
    | tuple[tuple[str, str], str]
    | tuple[tuple[str, str], bool, str]
    | tuple[tuple[str, str], bool, bool, str]
)


def _helper_identity(helper: Any) -> tuple[Any, ...]:
    return (
        getattr(helper, "schema_str", None),
        getattr(helper, "separators", (",", ":")),
        bool(getattr(helper, "whitespace_flexible", False)),
        int(getattr(helper, "max_whitespace_run", 0) or 0),
        getattr(helper, "eos_token_id", None),
        bool(getattr(helper, "canon_bpe_tier_a", False)),
        bool(getattr(helper, "unordered_object_keys", False)),
        getattr(helper, "max_tokens", None),
        bool(getattr(helper, "finite_set_trie", False)),
    )


class PerDocGrammarHelper:
    """Unified per-document JSON grammar router supporting both `from_schemas` and `doc_schema_keys + schema_for_key`.

    - **Helper-list / `from_schemas` mode** (`doc_helpers: Sequence[GrammarHelper | None]`):
      Routes each document index to its compiled `GrammarHelper`, automatically selecting a shared
      `std_helper` and wrapping compatible narrow matchers in `SyncMatcher` when `sync_ff_with_std=True`.
    - **Key-mapped / `schema_for_key` mode** (`gh_std, doc_order, *, doc_schema_keys, schema_for_key`):
      Drop-in `GrammarHelper` for rolling decode that lazily compiles narrower schemas keyed by
      `doc_schema_keys[doc_idx]`, preserves caller `grammar_cache` keying, and hands out per-doc matchers.
    """

    def __init__(
        self,
        doc_helpers_or_std: Sequence[Any | None] | Any,
        doc_order: Sequence[int] = (),
        *,
        std_helper: Any | None = None,
        doc_schema_keys: dict[int, str] | None = None,
        schema_for_key: Callable[[str], str] | None = None,
        grammar_cache: dict[GrammarCacheKey, tuple[Any, list[int]]] | None = None,
        sync_ff_with_std: bool | None = None,
    ) -> None:
        if schema_for_key is not None or not isinstance(doc_helpers_or_std, Sequence):
            if schema_for_key is None:
                raise TypeError(
                    "PerDocGrammarHelper requires either a Sequence of doc helpers or `schema_for_key`"
                )
            self._init_keyed_mode(
                doc_helpers_or_std,
                doc_order=doc_order,
                doc_schema_keys=doc_schema_keys,
                schema_for_key=schema_for_key,
                grammar_cache=grammar_cache,
                sync_ff_with_std=bool(sync_ff_with_std) if sync_ff_with_std is not None else False,
            )
        else:
            self._init_helpers_mode(
                doc_helpers_or_std,
                std_helper=std_helper,
                sync_ff_with_std=True if sync_ff_with_std is None else bool(sync_ff_with_std),
            )

    def _init_helpers_mode(
        self,
        doc_helpers: Sequence[Any | None],
        *,
        std_helper: Any | None = None,
        sync_ff_with_std: bool = True,
    ) -> None:
        self._mode = "helpers"
        self._doc_helpers: list[Any | None] = list(doc_helpers)
        self._sync_ff_with_std = bool(sync_ff_with_std)

        group_map: dict[tuple[Any, ...], int] = {}
        unique_helpers: list[Any] = []
        unique_first: dict[int, int] = {}
        unique_counts: dict[int, int] = {}
        self._schema_groups: list[int | None] = []
        for idx, h in enumerate(self._doc_helpers):
            if h is None:
                self._schema_groups.append(None)
                continue
            ident = _helper_identity(h)
            gid = group_map.get(ident)
            if gid is None:
                gid = len(group_map)
                group_map[ident] = gid
                unique_helpers.append(h)
                unique_first[gid] = idx
                unique_counts[gid] = 0
            unique_counts[gid] += 1
            self._schema_groups.append(gid)

        if std_helper is not None:
            self.std_helper: Any | None = std_helper
        elif unique_helpers:
            best_h = unique_helpers[0]
            best_key = (-1, -1, 0, 0)
            for gid, cand in enumerate(unique_helpers):
                cand_up = cand.upfront_ff
                if cand_up:
                    prefix_docs = sum(
                        1
                        for h in self._doc_helpers
                        if h is not None
                        and len(cand_up) <= len(h.upfront_ff)
                        and h.upfront_ff[: len(cand_up)] == cand_up
                    )
                else:
                    prefix_docs = 0
                score = (
                    prefix_docs,
                    unique_counts[gid],
                    -len(cand_up),
                    -unique_first[gid],
                )
                if score > best_key:
                    best_key = score
                    best_h = cand
            self.std_helper = best_h
        else:
            self.std_helper = None

        self._gh_std = self.std_helper
        self.tok = getattr(self.std_helper, "tokenizer", None) if self.std_helper is not None else None
        self.tokenizer = self.tok
        self.ltok = getattr(self.std_helper, "ltok", None) if self.std_helper is not None else None
        self.upfront_ff = list(self.std_helper.upfront_ff) if self.std_helper is not None else []
        self.new_to_old = getattr(self.std_helper, "new_to_old", None) if self.std_helper is not None else None
        self.canon_bpe_tier_a = bool(getattr(self.std_helper, "canon_bpe_tier_a", False))
        self.unordered_object_keys = bool(getattr(self.std_helper, "unordered_object_keys", False))
        self._doc_order: list[int] = list(range(len(self._doc_helpers)))
        self._cursor = 0
        self.dispatched_doc_indices: list[int] = []

        self._std_ident = _helper_identity(self.std_helper) if self.std_helper is not None else None
        self._sync_idents: set[tuple[Any, ...]] = set()
        if self._sync_ff_with_std and self.std_helper is not None:
            std_up = self.std_helper.upfront_ff
            if std_up:
                n_std = len(std_up)
                for h in unique_helpers:
                    ident = _helper_identity(h)
                    if ident == self._std_ident:
                        continue
                    if len(h.upfront_ff) >= n_std and h.upfront_ff[:n_std] == std_up:
                        self._sync_idents.add(ident)

    def _init_keyed_mode(
        self,
        gh_std: Any,
        *,
        doc_order: Sequence[int] = (),
        doc_schema_keys: dict[int, str] | None = None,
        schema_for_key: Callable[[str], str],
        grammar_cache: dict[GrammarCacheKey, tuple[Any, list[int]]] | None = None,
        sync_ff_with_std: bool = False,
    ) -> None:
        llguidance = _import_llguidance()
        self._mode = "keyed"
        self._llguidance = llguidance
        self._gh_std = gh_std
        self.std_helper = gh_std
        self.tok = getattr(gh_std, "tok", getattr(gh_std, "tokenizer", None))
        self.tokenizer = self.tok
        self.ltok = gh_std.ltok
        self.upfront_ff = gh_std.upfront_ff
        self.new_to_old = gh_std.new_to_old
        self._schema_for_key = schema_for_key
        self._separators = getattr(gh_std, "separators", (",", ":"))
        self._whitespace_flexible = bool(getattr(gh_std, "whitespace_flexible", False))
        self._max_whitespace_run = int(getattr(gh_std, "max_whitespace_run", 0) or 0)
        self._eos_token_id = getattr(
            gh_std,
            "eos_token_id",
            getattr(self.tok, "eos_token_id", getattr(self.ltok, "eos_token", None)),
        )
        self._canon_bpe_tier_a = bool(getattr(gh_std, "canon_bpe_tier_a", False))
        self.canon_bpe_tier_a = self._canon_bpe_tier_a
        self._unordered_object_keys = bool(getattr(gh_std, "unordered_object_keys", False))
        self.unordered_object_keys = self._unordered_object_keys
        self._canon_bpe_profile = getattr(gh_std, "_canon_bpe_profile", None) if self._canon_bpe_tier_a else None
        if self._canon_bpe_tier_a and self._canon_bpe_profile is None:
            self._canon_bpe_profile = get_canon_bpe_profile(self.ltok, include_other_valid=False)
        self._ws_profile = get_whitespace_profile(self.ltok) if self._max_whitespace_run > 0 else None
        self._compiler = llguidance.JsonCompiler(
            separators=self._separators,
            whitespace_flexible=self._whitespace_flexible,
        )
        self._grammar_cache: dict[GrammarCacheKey, tuple[Any, list[int]]] = (
            grammar_cache if grammar_cache is not None else {}
        )
        self._doc_order = list(doc_order)
        self._doc_schema_keys: dict[int, str] = dict(doc_schema_keys or {})
        self._cursor = 0
        self.dispatched_doc_indices: list[int] = []
        self._doc_helpers = []
        self._schema_groups = []
        self._sync_idents = set()

        self._use_standard_upfront: set[str] = set()
        for key in set(self._doc_schema_keys.values()):
            gram, up_ff = self.get_grammar_entry(key)
            if sync_ff_with_std and (
                up_ff[: len(self.upfront_ff)] == self.upfront_ff
                or llguidance.LLMatcher(self.ltok, gram).validate_tokens(self.upfront_ff) == len(self.upfront_ff)
            ):
                self._use_standard_upfront.add(key)

    @classmethod
    def from_schemas(
        cls,
        tokenizer: Any,
        schemas: Sequence[str | dict[str, Any] | None],
        new_to_old: np.ndarray | None = None,
        *,
        whitespace_flexible: Any = _UNSET,
        max_whitespace_run: Any = _UNSET,
        eos_token_id: Any = _UNSET,
        separators: Any = _UNSET,
        canon_bpe_tier_a: Any = _UNSET,
        unordered_object_keys: Any = _UNSET,
        max_tokens: Any = _UNSET,
        finite_set_trie: Any = _UNSET,
        std_schema: str | dict[str, Any] | None = None,
        sync_ff_with_std: bool = True,
        helper_cls: type[GrammarHelper] = GrammarHelper,
        grammar_cache: GrammarHelperCache | None = None,
    ) -> "PerDocGrammarHelper":
        compiled: dict[str, GrammarHelper] = {}

        def compile_one(schema: str | dict[str, Any]) -> GrammarHelper:
            key = normalize_json_schema(schema)
            helper = compiled.get(key)
            if helper is None:
                if grammar_cache is not None:
                    helper = grammar_cache.get_or_compile(
                        tokenizer,
                        key,
                        new_to_old,
                        helper_cls=helper_cls,
                        whitespace_flexible=whitespace_flexible,
                        separators=separators,
                        max_whitespace_run=max_whitespace_run,
                        eos_token_id=eos_token_id,
                        canon_bpe_tier_a=canon_bpe_tier_a,
                        unordered_object_keys=unordered_object_keys,
                        max_tokens=max_tokens,
                        finite_set_trie=finite_set_trie,
                    )
                else:
                    init_names, init_has_varkw = _callable_accepted_kwargs(helper_cls.__init__)
                    init_kw: dict[str, Any] = {}
                    if whitespace_flexible is not _UNSET:
                        init_kw["whitespace_flexible"] = whitespace_flexible
                    if max_whitespace_run is not _UNSET:
                        init_kw["max_whitespace_run"] = max_whitespace_run
                    if eos_token_id is not _UNSET:
                        init_kw["eos_token_id"] = eos_token_id
                    if separators is not _UNSET and (separators is not None or "separators" in init_names or init_has_varkw):
                        init_kw["separators"] = separators
                    if canon_bpe_tier_a is not _UNSET and canon_bpe_tier_a is not None:
                        if "canon_bpe_tier_a" in init_names or init_has_varkw:
                            init_kw["canon_bpe_tier_a"] = bool(canon_bpe_tier_a)
                        elif bool(canon_bpe_tier_a):
                            raise ValueError(
                                f"canon_bpe_tier_a=True is strictly Gemma-4-only (Row 190); unsupported by {helper_cls.__name__}"
                            )
                    if unordered_object_keys is not _UNSET and unordered_object_keys is not None:
                        if "unordered_object_keys" in init_names or init_has_varkw:
                            init_kw["unordered_object_keys"] = bool(unordered_object_keys)
                        elif bool(unordered_object_keys):
                            raise ValueError(f"unordered_object_keys=True is unsupported by {helper_cls.__name__}")
                    if max_tokens is not _UNSET and max_tokens is not None:
                        if "max_tokens" in init_names or init_has_varkw:
                            init_kw["max_tokens"] = max_tokens
                        else:
                            raise ValueError(f"max_tokens is unsupported by {helper_cls.__name__}")
                    if finite_set_trie is not _UNSET and finite_set_trie is not None:
                        if "finite_set_trie" in init_names or init_has_varkw:
                            init_kw["finite_set_trie"] = bool(finite_set_trie)
                        elif bool(finite_set_trie):
                            raise ValueError(f"finite_set_trie=True is unsupported by {helper_cls.__name__}")
                    helper = helper_cls(tokenizer, key, new_to_old, **init_kw)
                compiled[key] = helper
            return helper

        doc_helpers = [None if s is None else compile_one(s) for s in schemas]
        std_helper = None if std_schema is None else compile_one(std_schema)
        return cls(doc_helpers, std_helper=std_helper, sync_ff_with_std=sync_ff_with_std)

    def get_grammar_entry(self, key: str) -> tuple[Any, list[int]]:
        """`(compiled grammar, its upfront fast-forward tokens)` for a schema key (keyed mode)."""
        if self._mode != "keyed":
            raise RuntimeError("get_grammar_entry is only available in schema_for_key mode")
        cache_key: GrammarCacheKey
        if self._unordered_object_keys:
            cache_key = (self._separators, self._whitespace_flexible, True, key)
        elif self._whitespace_flexible:
            cache_key = (self._separators, True, key)
        else:
            cache_key = key if self._separators == (",", ":") else (self._separators, key)
        entry = self._grammar_cache.get(cache_key)
        if entry is None:
            schema_str = normalize_json_schema(self._schema_for_key(key))
            schema_obj: Any = None
            if self._unordered_object_keys:
                try:
                    schema_obj = json.loads(schema_str)
                except (TypeError, ValueError):
                    schema_obj = None
            gram, probe_m = _compile_json_schema_grammar(
                self._llguidance,
                self.ltok,
                schema_str,
                schema_obj,
                separators=self._separators,
                whitespace_flexible=self._whitespace_flexible,
                unordered_object_keys=self._unordered_object_keys,
                json_compiler=self._compiler,
            )
            up_ff = list(probe_m.compute_ff_tokens())
            entry = (gram, up_ff)
            self._grammar_cache[cache_key] = entry
        return entry

    def __len__(self) -> int:
        if self._mode == "helpers":
            return len(self._doc_helpers)
        return len(self._doc_order)

    def helper_for_doc(self, doc_idx: int) -> Any | None:
        if self._mode == "helpers":
            return self._doc_helpers[int(doc_idx)]
        return self._gh_std

    def schema_group_for_doc(self, doc_idx: int) -> int | None:
        if self._mode == "helpers":
            return self._schema_groups[int(doc_idx)]
        key = self._doc_schema_keys.get(int(doc_idx))
        return 0 if key is None else (hash(key) & 0x7FFFFFFF)

    def uses_sync_for_doc(self, doc_idx: int) -> bool:
        if self._mode == "helpers":
            h = self._doc_helpers[int(doc_idx)]
            return h is not None and _helper_identity(h) in self._sync_idents
        key = self._doc_schema_keys.get(int(doc_idx))
        return key is not None and key in self._use_standard_upfront

    def upfront_ff_for_doc(self, doc_idx: int) -> list[int]:
        d_i = int(doc_idx)
        if self._mode == "keyed":
            key = self._doc_schema_keys.get(d_i)
            if key is None or key in self._use_standard_upfront:
                return list(self._gh_std.upfront_ff)
            return list(self.get_grammar_entry(key)[1])
        h = self._doc_helpers[d_i]
        if h is None:
            return []
        if _helper_identity(h) in self._sync_idents:
            assert self.std_helper is not None
            return list(self.std_helper.upfront_ff)
        return list(h.upfront_ff)

    def new_matcher_for_doc(self, doc_idx: int, *, consume_upfront: bool = True) -> Any | None:
        d_i = int(doc_idx)
        if self._mode == "keyed":
            self._cursor += 1
            self.dispatched_doc_indices.append(d_i)
            key = self._doc_schema_keys.get(d_i)
            if key is not None:
                gram, up_ff = self.get_grammar_entry(key)
                m: Any = self._llguidance.LLMatcher(self.ltok, gram)
                if self._canon_bpe_profile is not None:
                    m = CanonBPEGuardedMatcher(
                        m,
                        CanonBPEStaticGuard(self._canon_bpe_profile, eos_token_id=self._eos_token_id),
                        enforce_dynamic=False,
                    )
                if self._ws_profile is not None and self._max_whitespace_run > 0:
                    m = WhitespaceGuardedMatcher(m, WhitespaceGuard(self._max_whitespace_run, self._ws_profile))
                if key in self._use_standard_upfront:
                    if consume_upfront and self.upfront_ff:
                        consume_tokens_non_poisoning(
                            m, self.upfront_ff, allow_guard_fail_open=True, vocab_size=int(self.ltok.vocab_size)
                        )
                    std_m = (
                        self._gh_std.new_matcher()
                        if consume_upfront
                        else self._gh_std.new_matcher(consume_upfront=False)
                    )
                    return SyncMatcher(m, std_m)
                if consume_upfront and up_ff:
                    consume_tokens_non_poisoning(
                        m, up_ff, allow_guard_fail_open=True, vocab_size=int(self.ltok.vocab_size)
                    )
                return m
            return (
                self._gh_std.new_matcher()
                if consume_upfront
                else self._gh_std.new_matcher(consume_upfront=False)
            )

        h = self._doc_helpers[d_i]
        if h is None:
            return None
        if _helper_identity(h) in self._sync_idents:
            assert self.std_helper is not None
            kind_m = h.new_matcher(consume_upfront=False)
            std_m = self.std_helper.new_matcher(consume_upfront=False)
            sm = SyncMatcher(kind_m, std_m)
            if consume_upfront and self.std_helper.upfront_ff:
                consume_tokens_non_poisoning(
                    sm,
                    self.std_helper.upfront_ff,
                    allow_guard_fail_open=True,
                    vocab_size=int(self.std_helper.ltok.vocab_size),
                )
            return sm
        return h.new_matcher(consume_upfront=consume_upfront)

    def new_matcher(self, *, consume_upfront: bool = True) -> Any:
        if self._cursor < len(self._doc_order):
            doc_idx = self._doc_order[self._cursor]
            if self._mode == "helpers":
                self._cursor += 1
                self.dispatched_doc_indices.append(int(doc_idx))
            return self.new_matcher_for_doc(doc_idx, consume_upfront=consume_upfront)
        self._cursor += 1
        return self._gh_std.new_matcher(consume_upfront=consume_upfront)

    def pick_valid_token(
        self,
        matcher: Any,
        logits_1d: Any,
        argmax_idx: int,
        *args: Any,
        **kwargs: Any,
    ) -> tuple[int, bool]:
        return self._gh_std.pick_valid_token(matcher, logits_1d, argmax_idx, *args, **kwargs)

    def validate_token_sequence(self, full_ids: Sequence[int]) -> bool:
        return bool(self._gh_std.validate_token_sequence(full_ids))

    def validate_token_sequence_for_doc(self, doc_idx: int, full_ids: Sequence[int]) -> bool:
        h = self.helper_for_doc(doc_idx)
        if h is None:
            return True
        return bool(h.validate_token_sequence(full_ids))


_CANON_PROFILE_LOCK = threading.Lock()
_CANON_PROFILE_CACHE: OrderedDict[tuple[int, int, bool], "CanonBPEProfile"] = OrderedDict()
_MAX_CANON_PROFILE_CACHE = 4

# Structural/whitespace bytes that safely anchor JSON pre-tokenizer reset barriers.
_CANON_BARRIER_LEAD_BYTES = frozenset((0x20, 0x09, 0x0A, 0x0D, 0x7B, 0x7D, 0x5B, 0x5D, 0x2C, 0x3A, 0x22))


def take_ff_prefix(matcher: Any, stop_token_ids: AbstractSet[int] = frozenset()) -> list[int]:
    """Return `matcher.compute_ff_tokens()` truncated strictly BEFORE the first stop token."""
    out: list[int] = []
    for raw_t in matcher.compute_ff_tokens():
        tid = int(raw_t)
        if tid in stop_token_ids:
            break
        out.append(tid)
    return out


def _effective_rollback_cap(matcher: Any, requested_cap: int) -> int:
    """Bound speculative rollback depth by the minimum `H_buf - W_max` across any wrapped guards."""
    cap = max(0, int(requested_cap))
    seen: set[int] = set()
    stack: list[Any] = [matcher]
    while stack:
        cur = stack.pop()
        if cur is None or id(cur) in seen:
            continue
        seen.add(id(cur))
        if isinstance(cur, FiniteSetTrieMatcher):
            cap = min(cap, cur._HISTORY_LIMIT)
        for g_attr in ("_guard", "whitespace_guard", "canon_guard"):
            guard = getattr(cur, g_attr, None)
            if guard is None:
                continue
            h_lim = getattr(guard, "_HISTORY_LIMIT", None)
            if isinstance(h_lim, int) and h_lim > 0:
                buf_lim = getattr(guard, "_buf_limit", None)
                w_max = int(getattr(guard, "max_window_tokens", 0) or 0)
                safe_depth = max(0, buf_lim - w_max) if (isinstance(buf_lim, int) and buf_lim > 0) else h_lim
                cap = min(cap, safe_depth)
        for child_attr in ("_inner", "kind_m", "std_m"):
            child = getattr(cur, child_attr, None)
            if child is not None:
                stack.append(child)
    return cap


def _iter_wrapped_matchers(matcher: Any) -> list[Any]:
    nodes: list[Any] = []
    seen: set[int] = set()
    stack: list[Any] = [matcher]
    while stack:
        cur = stack.pop()
        if cur is None or id(cur) in seen:
            continue
        seen.add(id(cur))
        nodes.append(cur)
        for child_attr in ("_inner", "kind_m", "std_m"):
            child = getattr(cur, child_attr, None)
            if child is not None:
                stack.append(child)
    return nodes


def supports_deep_copy(matcher: Any) -> bool:
    """Return True iff `matcher` and every wrapped inner matcher expose callable `deep_copy`."""
    if matcher is None:
        return False
    return all(callable(getattr(node, "deep_copy", None)) for node in _iter_wrapped_matchers(matcher))


def supports_zero_clone_rollback(matcher: Any, required_depth: int = 1) -> bool:
    """Return True iff `matcher` and every wrapped inner matcher support `try_consume_tokens` + `rollback`."""
    if matcher is None:
        return False
    for node in _iter_wrapped_matchers(matcher):
        if not (
            callable(getattr(node, "try_consume_tokens", None))
            and callable(getattr(node, "rollback", None))
        ):
            return False
    req = max(0, int(required_depth))
    if req == 0:
        return True
    return _effective_rollback_cap(matcher, req) >= req


def rollback_matcher_exact(matcher: Any, count: int) -> None:
    """Roll back `count` consumed tokens on `matcher`, failing closed on explicit `False`."""
    n = int(count)
    if n <= 0:
        return
    res = matcher.rollback(n)
    if res is False:
        raise RuntimeError(f"Grammar matcher rollback({n}) returned False.")


def _has_guard_wrapper(matcher: Any) -> bool:
    for node in _iter_wrapped_matchers(matcher):
        if (
            getattr(node, "_guard", None) is not None
            or getattr(node, "whitespace_guard", None) is not None
            or getattr(node, "canon_guard", None) is not None
        ):
            return True
    return False


def _guarded_vocab_limit(matcher: Any) -> int | None:
    lim: int | None = None
    for node in _iter_wrapped_matchers(matcher):
        for v_attr in ("_vocab_size", "vocab_size"):
            vsz = getattr(node, v_attr, None)
            if isinstance(vsz, int) and not isinstance(vsz, bool) and vsz > 0:
                lim = vsz if lim is None else min(lim, vsz)
        for g_attr in ("_guard", "whitespace_guard", "canon_guard"):
            guard = getattr(node, g_attr, None)
            prof = getattr(guard, "profile", None) if guard is not None else None
            vsz = getattr(prof, "vocab_size", None) if prof is not None else None
            if isinstance(vsz, int) and not isinstance(vsz, bool) and vsz > 0:
                lim = vsz if lim is None else min(lim, vsz)
    return lim


def _resolve_vocab_limit(matcher: Any, vocab_size: int | None = None) -> int | None:
    lim = _guarded_vocab_limit(matcher)
    if vocab_size is not None and not isinstance(vocab_size, bool):
        v = int(vocab_size)
        if v > 0:
            lim = v if lim is None else min(lim, v)
    return lim


def _raw_bitmask_bytes(matcher: Any) -> bytes | None:
    """Return raw `LLMatcher.compute_bitmask()` bytes for bare matchers lacking an explicit vocab limit."""
    base = MatcherRoundTx._unwrap_base_matcher(matcher)
    if base is None:
        return None
    fn = getattr(base, "compute_bitmask", None)
    if not callable(fn):
        return None
    bm = fn()
    if isinstance(bm, (bytes, bytearray, memoryview)):
        return bytes(bm)
    return None


def _bitmask_token_allowed(bm: bytes, tid: int) -> bool:
    if tid < 0 or tid >= (len(bm) * 8):
        return False
    return bool((bm[tid >> 3] >> (tid & 7)) & 1)


def validate_token_non_poisoning(
    matcher: Any,
    tok_id: int,
    *,
    vocab_size: int | None = None,
) -> bool:
    """Non-destructively validate a single token without throwing `OverflowError` or poisoning `LLMatcher`."""
    tid = int(tok_id)
    if tid < 0:
        return False
    eff_vlim = _resolve_vocab_limit(matcher, vocab_size)
    if eff_vlim is not None:
        if tid >= eff_vlim:
            return False
    else:
        bm = _raw_bitmask_bytes(matcher)
        if bm is not None:
            n_bits = len(bm) * 8
            if tid >= n_bits:
                return False
            if tid >= max(0, n_bits - 32) and not _bitmask_token_allowed(bm, tid):
                return False
    val_fn = getattr(matcher, "validate_tokens", None)
    if callable(val_fn):
        raw = val_fn([tid])
        return raw if isinstance(raw, bool) else (int(raw) == 1)
    if supports_zero_clone_rollback(matcher, 1):
        with preserve_whitespace_guards(matcher):
            n = int(matcher.try_consume_tokens([tid]))
            if n == 1:
                rollback_matcher_exact(matcher, 1)
                return True
        return False
    return False


def consume_tokens_non_poisoning(
    matcher: Any,
    tokens: Sequence[int],
    *,
    allow_guard_fail_open: bool = True,
    vocab_size: int | None = None,
) -> bool:
    """Atomically consume all `tokens` via non-poisoning `try_consume_tokens`, rolling back partial hits.

    Never invokes raw `LLMatcher.consume_token(s)` on grammar-invalid tokens or forwards out-of-range
    (`t < 0` or `t >= eff_vlim`) tokens into `llguidance` (which permanently sets `is_error() == True`
    / `stop_reason() == "InternalError"`, even after `rollback()`). When `allow_guard_fail_open=True`
    and `matcher` wraps a guard (`WhitespaceGuardedMatcher` / `CanonBPEGuardedMatcher`), permits
    committing tokens that the unguarded base matcher explicitly validates (e.g., forced Lark FF runs
    or deadlock-avoidance fail-open picks) while failing closed without poisoning on invalid tokens.
    """
    toks = [int(t) for t in tokens]
    total = len(toks)
    if total == 0:
        return True
    eff_vlim = _resolve_vocab_limit(matcher, vocab_size)
    if any(t < 0 or (eff_vlim is not None and t >= eff_vlim) for t in toks):
        return False
    if eff_vlim is None:
        bm = _raw_bitmask_bytes(matcher)
        if bm is not None:
            n_bits = len(bm) * 8
            if any(t >= n_bits for t in toks):
                return False
            safe_below = max(0, n_bits - 32)
            if any(t >= safe_below for t in toks):
                if total == 1:
                    if not _bitmask_token_allowed(bm, toks[0]):
                        return False
                else:
                    # Step around final-word padding indices `[vocab_size, n_bits)` so an OOV
                    # token can never reach raw `LLMatcher.try_consume_tokens`.
                    consumed = 0
                    try:
                        for tid in toks:
                            if tid >= safe_below:
                                cur_bm = _raw_bitmask_bytes(matcher)
                                if cur_bm is not None and not _bitmask_token_allowed(cur_bm, tid):
                                    break
                            if not consume_tokens_non_poisoning(
                                matcher,
                                [tid],
                                allow_guard_fail_open=allow_guard_fail_open,
                                vocab_size=None,
                            ):
                                break
                            consumed += 1
                    except BaseException:
                        if consumed > 0:
                            rollback_matcher_exact(matcher, consumed)
                        raise
                    if consumed == total:
                        return True
                    if consumed > 0:
                        rollback_matcher_exact(matcher, consumed)
                    return False

    try_fn = getattr(matcher, "try_consume_tokens", None)
    if not callable(try_fn):
        if total == 1:
            return bool(matcher.consume_token(toks[0]))
        return bool(matcher.consume_tokens(toks))

    has_direct_try = any("try_consume_tokens" in cls.__dict__ for cls in type(matcher).__mro__)
    has_direct_consume = any(
        ("consume_token" in cls.__dict__ or "consume_tokens" in cls.__dict__)
        for cls in type(matcher).__mro__
    )
    if has_direct_consume and not has_direct_try:
        # Proxy overrides `consume_token(s)` without defining `try_consume_tokens` (delegated via
        # `__getattr__`): pre-validate each token without poisoning `LLMatcher` while honoring
        # `allow_guard_fail_open` and still invoking the proxy's `consume_token(s)` hook on valid tokens.
        has_guard = _has_guard_wrapper(matcher)
        pos = 0
        try:
            for tok in toks:
                if has_guard and not allow_guard_fail_open:
                    val_fn = getattr(matcher, "validate_tokens", None)
                    if callable(val_fn):
                        raw_ok = val_fn([tok])
                        if not (raw_ok if isinstance(raw_ok, bool) else int(raw_ok) == 1):
                            break
                    else:
                        if int(try_fn([tok])) != 1:
                            break
                        rollback_matcher_exact(matcher, 1)
                elif not MatcherRoundTx._base_matcher_accepts_token(matcher, tok, vocab_size=eff_vlim):
                    break
                if not bool(matcher.consume_token(tok)):
                    break
                pos += 1
        except BaseException:
            if pos > 0:
                rollback_matcher_exact(matcher, pos)
            raise
        if pos == total:
            return True
        if pos > 0:
            rollback_matcher_exact(matcher, pos)
        return False

    n_ok = int(try_fn(toks))
    if n_ok == total:
        return True

    pos = max(0, min(n_ok, total))
    try:
        if allow_guard_fail_open and _has_guard_wrapper(matcher):
            while pos < total:
                if pos > n_ok:
                    step_ok = int(try_fn(toks[pos:]))
                    if step_ok > 0:
                        pos += min(step_ok, total - pos)
                        if pos >= total:
                            return True
                rem_tok = toks[pos]
                if not MatcherRoundTx._base_matcher_accepts_token(matcher, rem_tok, vocab_size=eff_vlim):
                    break
                if not bool(matcher.consume_token(rem_tok)):
                    break
                pos += 1
            if pos >= total:
                return True
    except BaseException:
        if pos > 0:
            rollback_matcher_exact(matcher, pos)
        raise

    if pos > 0:
        rollback_matcher_exact(matcher, pos)
    return False


def grammar_is_accepting(matcher: Any) -> bool:
    """Return True iff `matcher` exposes callable `is_accepting() -> True` and is not errored.

    Fail-closed on `None`, errored matchers (`is_error() == True`), non-accepting
    matchers, and matchers lacking a callable `is_accepting` method.
    """
    if matcher is None:
        return False
    accepting_fn = getattr(matcher, "is_accepting", None)
    if not callable(accepting_fn):
        return False
    is_error_fn = getattr(matcher, "is_error", None)
    if callable(is_error_fn) and bool(is_error_fn()):
        return False
    return bool(accepting_fn())


_grammar_is_accepting = grammar_is_accepting


def grammar_is_clean_stop(matcher: Any) -> bool:
    """Return True iff `matcher` has cleanly stopped in an accepting grammar state.

    Fail-closed on `None`, active (non-stopped) matchers, errored matchers
    (`is_error() == True`), non-accepting stopped matchers (`is_stopped() == True`
    with `is_accepting() == False`), and matchers lacking callable `is_stopped` or
    `is_accepting` methods.
    """
    if matcher is None:
        return False
    stopped_fn = getattr(matcher, "is_stopped", None)
    if not callable(stopped_fn) or not bool(stopped_fn()):
        return False
    return grammar_is_accepting(matcher)


def resolve_grammar_termination(
    matcher: Any,
    *,
    emitted_len: int,
    max_tokens: int,
    hit_eos: bool,
    consume_ok: bool = True,
) -> str:
    """Classify terminal decode `finish_reason` (`"stop"` vs `"length"`) under optional grammar constraints.

    Semantics:
    - Over-cap (`emitted_len > max_tokens`): always `"length"` (e.g. clipped `upfront_ff`).
    - Failed consume (`not consume_ok`) or errored matcher (`is_error() == True`): always `"length"`.
    - EOS (`hit_eos`): `"stop"` iff unconstrained (`matcher is None`) or `grammar_is_accepting(matcher)`;
      dead-end EOS fallbacks on non-accepting grammar states return `"length"`.
    - Clean stop without EOS: `"stop"` iff `grammar_is_clean_stop(matcher)`
      (`is_stopped() and is_accepting()` and not errored).
    - Truncation / cap hit (`emitted_len >= max_tokens` without a clean stop) or non-accepting
      grammar halt (`is_stopped()` without `is_accepting()` or lacking `is_accepting`) -> `"length"`.
    """
    if int(emitted_len) > int(max_tokens):
        return "length"
    if not bool(consume_ok):
        return "length"
    if matcher is not None:
        is_error_fn = getattr(matcher, "is_error", None)
        if callable(is_error_fn) and bool(is_error_fn()):
            return "length"
    if bool(hit_eos):
        return "stop" if (matcher is None or grammar_is_accepting(matcher)) else "length"
    if grammar_is_clean_stop(matcher):
        return "stop"
    return "length"


def _has_active_dynamic_guard(matcher: Any) -> bool:
    """Check for an actively restricting budget, whitespace limit, or dynamic CanonBPE guard."""
    for cur in _iter_wrapped_matchers(matcher):
        for g_attr in ("_guard", "whitespace_guard", "canon_guard"):
            guard = getattr(cur, g_attr, None)
            if guard is None:
                continue
            if isinstance(guard, BudgetClosureGuard):
                states = getattr(cur, "_states", None)
                rem = getattr(cur, "remaining", None)
                if states and isinstance(rem, int):
                    st = states[-1]
                    if (
                        st == _STOPPED_STATE
                        or guard._active is not None
                        or (not getattr(cur, "_inner_enforces_canon", False) and bool(guard._static_blocked))
                        or (not getattr(cur, "_inner_enforces_ws", False) and guard._has_ws_guard)
                        or rem <= guard._max_outgoing_dist[st]
                    ):
                        return True
                    continue
                return True
            if getattr(guard, "_buf_limit", None) is not None:
                return True
            ws_limit = getattr(guard, "limit", None)
            if (
                isinstance(ws_limit, int)
                and not getattr(guard, "in_string", False)
                and int(getattr(guard, "run", 0)) >= ws_limit
            ):
                return True
    return False


def matcher_has_any_pruned_token(
    matcher: Any,
    json_gram: Any,
    new_to_old: np.ndarray | None,
) -> bool:
    """Return True if at least one token in `new_to_old` is legal under `matcher`.

    Skips full 152K-262K vocab bitmask scans when the vocabulary is unpruned and no dynamic guard
    is actively restricting tokens (`~137x-197x` speedup on unpruned speculative tree/linear drafting).
    """
    if json_gram is None:
        return True
    mask_lock = getattr(json_gram, "_mask_lock", None)
    mask_ptr = getattr(json_gram, "_mask_ptr", None)
    mask_nbytes = getattr(json_gram, "_mask_nbytes", None)
    mask_buf = getattr(json_gram, "_mask_buf", None)
    k_word = getattr(json_gram, "k_word", None)
    k_bit = getattr(json_gram, "k_bit", None)
    if (
        mask_lock is not None
        and mask_ptr is not None
        and mask_nbytes is not None
        and mask_buf is not None
        and k_word is not None
        and k_bit is not None
    ):
        ltok = getattr(json_gram, "ltok", None)
        full_v = getattr(ltok, "vocab_size", None) if ltok is not None else None
        gram_n2o = getattr(json_gram, "new_to_old", None)
        unpruned_caller = (new_to_old is None) or (full_v is not None and len(new_to_old) >= int(full_v))
        unpruned_gram = (gram_n2o is None) or (full_v is not None and len(gram_n2o) >= int(full_v))
        if full_v is not None and unpruned_caller and unpruned_gram and not _has_active_dynamic_guard(matcher):
            return True
        with mask_lock:
            matcher.unsafe_compute_mask_ptr(mask_ptr, mask_nbytes)
            allowed = ((mask_buf[k_word] >> k_bit) & 1) != 0
            return bool(np.any(allowed))
    probe_fn = getattr(json_gram, "has_any_allowed", None)
    if callable(probe_fn):
        return bool(probe_fn(matcher))
    return True


def _incomplete_utf8_tail_len(raw: bytes) -> int:
    """Return byte length (`> 0`) of a trailing incomplete/invalid UTF-8 sequence, or `0` if complete/ASCII."""
    n = len(raw)
    if n == 0 or raw[-1] < 0x80:
        return 0
    cont = 0
    idx = n - 1
    while idx >= 0 and cont < 4 and (raw[idx] & 0xC0) == 0x80:
        cont += 1
        idx -= 1
    if idx < 0:
        return min(n, 3)
    lead = raw[idx]
    if lead < 0x80:
        return 0
    if 0xC2 <= lead <= 0xDF:
        expected = 2
    elif 0xE0 <= lead <= 0xEF:
        expected = 3
    elif 0xF0 <= lead <= 0xF4:
        expected = 4
    else:
        return n - idx
    tail = n - idx
    return tail if tail < expected else 0


def _ends_with_incomplete_utf8(raw: bytes) -> bool:
    return _incomplete_utf8_tail_len(raw) > 0


def _is_valid_utf8(raw: bytes) -> bool:
    try:
        raw.decode("utf-8")
        return True
    except UnicodeDecodeError:
        return False


def _is_unused_placeholder_token(txt: str) -> bool:
    if txt == "[multimodal]":
        return True
    return txt.startswith("<unused") and txt.endswith(">") and len(txt) > 8 and txt[7:-1].isdigit()


class CanonBPEProfile:
    """Precomputed static Canonical-BPE exclusion bitmask (`~32 KiB`) and compact token-byte table.

    Tier-A default static exclusion (`include_other_valid=False`) bans ONLY unambiguously dead /
    non-canonical vocabulary artifacts:
      - Duplicate byte-fallback aliases (e.g. Gemma-4's `110` `<0xNN>` tokens; Qwen3.5: `0`)
      - Unmarked `<unusedN>` + `[multimodal]` placeholders (e.g. Gemma-4's `6,227 + 1 = 6,228`; Qwen3.5: `0`).

    Explicitly PRESERVED by default:
      - Gemma-4's `70` SentencePiece user-defined HTML/OCR layout tokens (`IDs 168..237`: `<table>`,
        `<tr>`, `<td>`, `</table>`, `<h1>..<h6>`, `<bbox>`, `</bbox>`, etc., plus other valid tokens)
      - All partial/invalid UTF-8 multibyte fragments (preventing multi-token UTF-8 regressions)
      - All special and EOS tokens.
    """

    __slots__ = (
        "ltok",
        "vocab_size",
        "words",
        "last_word_mask",
        "include_other_valid",
        "static_blocked_mask",
        "static_blocked_ids",
        "dup_alias_ids",
        "unused_ids",
        "other_valid_noncanon_ids",
        "dup_alias_count",
        "unused_count",
        "other_valid_noncanon_count",
        "partial_utf8_preserved_count",
        "_flat_bytes",
        "_offsets",
        "_lead_is_barrier",
    )

    def __init__(self, ltok: Any, *, include_other_valid: bool = False) -> None:
        self.ltok = ltok
        self.include_other_valid = bool(include_other_valid)
        vocab_size = int(ltok.vocab_size)
        self.vocab_size = vocab_size
        self.words = (vocab_size + 31) // 32
        used = vocab_size % 32
        self.last_word_mask = np.uint32(0xFFFFFFFF if used == 0 else ((1 << used) - 1))

        decode_bytes = ltok.decode_bytes
        tokenize_bytes = ltok.tokenize_bytes
        is_special = getattr(ltok, "is_special_token", lambda _tid: False)
        eos_tok = getattr(ltok, "eos_token", None)
        eos_id = int(eos_tok) if eos_tok is not None else -1

        flat = bytearray()
        offsets = np.empty(vocab_size + 1, dtype=np.uint32)
        lead_barrier = np.zeros(vocab_size, dtype=np.bool_)
        by_bytes: dict[bytes, list[int]] = {}
        special_flags = np.zeros(vocab_size, dtype=np.bool_)

        for tid in range(vocab_size):
            offsets[tid] = len(flat)
            spec = bool(is_special(tid)) or (tid == eos_id)
            special_flags[tid] = spec
            raw = bytes(decode_bytes([tid]))
            if raw:
                flat.extend(raw)
                if raw[0] in _CANON_BARRIER_LEAD_BYTES:
                    lead_barrier[tid] = True
                if not spec and len(raw) <= 4:
                    by_bytes.setdefault(raw, []).append(tid)
        offsets[vocab_size] = len(flat)

        self._flat_bytes = bytes(flat)
        self._offsets = offsets
        self._lead_is_barrier = lead_barrier

        dup_aliases: set[int] = set()
        for raw, ids in by_bytes.items():
            if len(ids) > 1:
                re_c = list(tokenize_bytes(raw))
                canon_id = int(re_c[0]) if len(re_c) == 1 else ids[0]
                for x in ids:
                    if x != canon_id:
                        dup_aliases.add(x)

        dup_list: list[int] = []
        unused_list: list[int] = []
        other_list: list[int] = []
        partial_utf8_cnt = 0

        for tid in range(vocab_size):
            s0 = int(offsets[tid])
            s1 = int(offsets[tid + 1])
            if s0 == s1 or bool(special_flags[tid]):
                continue
            raw = self._flat_bytes[s0:s1]
            re_t = list(tokenize_bytes(raw))
            if len(re_t) != 1 or int(re_t[0]) != tid:
                if _is_valid_utf8(raw):
                    if tid in dup_aliases:
                        dup_list.append(tid)
                    else:
                        txt = raw.decode("utf-8")
                        if _is_unused_placeholder_token(txt):
                            unused_list.append(tid)
                        else:
                            other_list.append(tid)
                else:
                    partial_utf8_cnt += 1

        blocked_ids = list(dup_list) + list(unused_list)
        if self.include_other_valid:
            blocked_ids.extend(other_list)

        mask = np.zeros(self.words, dtype=np.uint32)
        if blocked_ids:
            arr = np.asarray(blocked_ids, dtype=np.int64)
            np.bitwise_or.at(mask, arr >> 5, np.uint32(1) << (arr & 31).astype(np.uint32))
        mask.setflags(write=False)

        self.static_blocked_mask = mask
        self.static_blocked_ids = frozenset(blocked_ids)
        self.dup_alias_ids = frozenset(dup_list)
        self.unused_ids = frozenset(unused_list)
        self.other_valid_noncanon_ids = frozenset(other_list)
        self.dup_alias_count = len(dup_list)
        self.unused_count = len(unused_list)
        self.other_valid_noncanon_count = len(other_list)
        self.partial_utf8_preserved_count = partial_utf8_cnt

    def token_bytes(self, token_id: int) -> bytes:
        tid = int(token_id)
        if 0 <= tid < self.vocab_size:
            return self._flat_bytes[int(self._offsets[tid]) : int(self._offsets[tid + 1])]
        return b""

    def is_barrier_token(self, token_id: int) -> bool:
        tid = int(token_id)
        if 0 <= tid < self.vocab_size:
            return bool(self._lead_is_barrier[tid])
        return False

    @property
    def cached_mask_bytes(self) -> int:
        return int(self.static_blocked_mask.nbytes)

    @property
    def total_profile_bytes(self) -> int:
        return (
            int(self.static_blocked_mask.nbytes)
            + len(self._flat_bytes)
            + int(self._offsets.nbytes)
            + int(self._lead_is_barrier.nbytes)
        )


def get_canon_bpe_profile(ltok: Any, *, include_other_valid: bool = False) -> CanonBPEProfile:
    """Return process-cached `CanonBPEProfile` for `ltok`."""
    key = (id(ltok), int(ltok.vocab_size), bool(include_other_valid))
    with _CANON_PROFILE_LOCK:
        prof = _CANON_PROFILE_CACHE.get(key)
        if prof is not None and prof.ltok is ltok:
            _CANON_PROFILE_CACHE.move_to_end(key)
            return prof
    prof = CanonBPEProfile(ltok, include_other_valid=include_other_valid)
    with _CANON_PROFILE_LOCK:
        _CANON_PROFILE_CACHE[key] = prof
        _CANON_PROFILE_CACHE.move_to_end(key)
        while len(_CANON_PROFILE_CACHE) > _MAX_CANON_PROFILE_CACHE:
            _CANON_PROFILE_CACHE.popitem(last=False)
    return prof


def _restrict_static_canon_mask_u32(
    profile: CanonBPEProfile,
    mask_u32: np.ndarray,
    *,
    eos_token_id: int = -1,
    fail_open: bool = True,
) -> bool:
    """Clear Tier-A static blocked bits in place, preserving `eos_token_id` and optionally failing open."""
    if not profile.static_blocked_ids:
        return False
    blocked = profile.static_blocked_mask
    n_words = min(len(mask_u32), len(blocked))
    if n_words == 0:
        return False
    survivors = mask_u32[:n_words] & (~blocked[:n_words])
    if 0 <= eos_token_id < profile.vocab_size:
        ew = eos_token_id >> 5
        if ew < n_words:
            ebit = np.uint32(1) << np.uint32(eos_token_id & 31)
            if int(mask_u32[ew]) & int(ebit):
                survivors[ew] |= ebit
    if n_words == profile.words:
        survivors[n_words - 1] &= profile.last_word_mask
    if not bool(np.any(survivors != 0)):
        if fail_open:
            return False
        mask_u32[:n_words] = 0
        return True
    mask_u32[:n_words] = survivors
    return True


class CanonBPEStaticGuard:
    """Zero-history Tier-A static Canonical-BPE guard (`~32 KiB` shared bitmask).

    Designed for opt-in production hygiene on tokenizers with dead/duplicate byte-fallback or
    `<unusedN>` artifacts (e.g., Gemma-4's `6,338` dead/duplicate tokens) while explicitly
    preserving SentencePiece HTML/OCR layout tokens (`IDs 168..237`). Adds zero per-token
    history allocation and zero rollback depth ceiling (`H_buf = inf`).
    """

    __slots__ = ("profile", "eos_token_id", "fail_open")

    def __init__(
        self,
        profile: CanonBPEProfile,
        *,
        eos_token_id: int | None = None,
        fail_open: bool = True,
    ) -> None:
        self.profile = profile
        raw_eos = eos_token_id if eos_token_id is not None else getattr(profile.ltok, "eos_token", None)
        self.eos_token_id = int(raw_eos) if raw_eos is not None else -1
        self.fail_open = bool(fail_open)

    def reset(self) -> None:
        return None

    def deep_copy(self) -> CanonBPEStaticGuard:
        return type(self)(self.profile, eos_token_id=self.eos_token_id, fail_open=self.fail_open)

    def accept(self, token_id: int) -> None:
        _ = token_id

    def accept_many(self, token_ids: Sequence[int]) -> None:
        _ = token_ids

    def can_rollback(self, count: int) -> bool:
        _ = count
        return True

    def rollback(self, count: int) -> bool:
        _ = count
        return True

    def is_static_blocked(self, token_id: int) -> bool:
        tid = int(token_id)
        if tid == self.eos_token_id:
            return False
        return tid in self.profile.static_blocked_ids

    def is_canonical_next(self, token_id: int) -> bool:
        return not self.is_static_blocked(token_id)

    def is_canonical_sequence(self, token_ids: Sequence[int]) -> bool:
        return not any(self.is_static_blocked(t) for t in token_ids)

    def restrict_mask_u32(self, mask_u32: np.ndarray) -> bool:
        return _restrict_static_canon_mask_u32(
            self.profile, mask_u32, eos_token_id=self.eos_token_id, fail_open=self.fail_open
        )


class CanonBPEGuard:
    """Two-tier Canonical-BPE guard with pre-tokenizer reset-barrier bounded left-ripple check.

    Retains `_HISTORY_LIMIT + max_window_tokens` (`268`) entries so Axiom A3 holds strictly for
    every speculative rollback depth `L_spec <= _HISTORY_LIMIT` (`256`), preserving a full
    `max_window_tokens` lookbehind window even after rolling back 256 tokens.

    When closing a multi-token UTF-8 character (`inc_utf8 == True`), performs a differential
    comparison anchored before the trailing incomplete UTF-8 span (`stable_bytes`), so any
    left-edge truncation artifact cancels identically on both sides.
    """

    _HISTORY_LIMIT = 256
    __slots__ = (
        "profile",
        "max_window_tokens",
        "max_window_bytes",
        "eos_token_id",
        "_buf_limit",
        "_tokens",
        "_evicted",
        "_cached_anchor_len",
        "_cached_anchor_bytes",
        "_cached_anchor_re",
        "_cached_stable_bytes",
        "_cached_stable_re",
        "_cached_open_toks",
        "_cached_inc_utf8",
    )

    def __init__(
        self,
        profile: CanonBPEProfile,
        *,
        max_window_tokens: int = 12,
        max_window_bytes: int = 128,
        eos_token_id: int | None = None,
    ) -> None:
        if int(max_window_tokens) < 2:
            raise ValueError(f"max_window_tokens must be >= 2, got {max_window_tokens}")
        self.profile = profile
        self.max_window_tokens = int(max_window_tokens)
        self.max_window_bytes = max(16, int(max_window_bytes))
        raw_eos = eos_token_id if eos_token_id is not None else getattr(profile.ltok, "eos_token", None)
        self.eos_token_id = int(raw_eos) if raw_eos is not None else -1
        # Retain `HISTORY_LIMIT + max_window_tokens` so `rollback(256)` still leaves >= `max_window_tokens`.
        self._buf_limit = self._HISTORY_LIMIT + self.max_window_tokens
        self._tokens: list[int] = []
        self._evicted: bool = False
        self._cached_anchor_len: int = -1
        self._cached_anchor_bytes: bytes = b""
        self._cached_anchor_re: list[int] = []
        self._cached_stable_bytes: bytes = b""
        self._cached_stable_re: list[int] = []
        self._cached_open_toks: list[int] = []
        self._cached_inc_utf8: bool = False

    def _invalidate_cache(self) -> None:
        self._cached_anchor_len = -1
        self._cached_anchor_bytes = b""
        self._cached_anchor_re = []
        self._cached_stable_bytes = b""
        self._cached_stable_re = []
        self._cached_open_toks = []
        self._cached_inc_utf8 = False

    def reset(self) -> None:
        self._tokens.clear()
        self._evicted = False
        self._invalidate_cache()

    def deep_copy(self) -> CanonBPEGuard:
        cloned = type(self)(
            self.profile,
            max_window_tokens=self.max_window_tokens,
            max_window_bytes=self.max_window_bytes,
            eos_token_id=self.eos_token_id,
        )
        cloned._tokens = list(self._tokens)
        cloned._evicted = self._evicted
        return cloned

    def accept(self, token_id: int) -> None:
        self._tokens.append(int(token_id))
        if len(self._tokens) > self._buf_limit:
            del self._tokens[: len(self._tokens) - self._buf_limit]
            self._evicted = True
        self._invalidate_cache()

    def accept_many(self, token_ids: Sequence[int]) -> None:
        if not token_ids:
            return
        self._tokens.extend(int(t) for t in token_ids)
        if len(self._tokens) > self._buf_limit:
            del self._tokens[: len(self._tokens) - self._buf_limit]
            self._evicted = True
        self._invalidate_cache()

    def can_rollback(self, count: int) -> bool:
        n = int(count)
        if n <= 0:
            return True
        if n > len(self._tokens):
            return False
        if self._evicted and (len(self._tokens) - n) < self.max_window_tokens:
            return False
        return True

    def rollback(self, count: int) -> bool:
        n = int(count)
        if n <= 0:
            return True
        if not self.can_rollback(n):
            return False
        del self._tokens[-n:]
        self._invalidate_cache()
        return True

    def is_static_blocked(self, token_id: int) -> bool:
        tid = int(token_id)
        if tid == self.eos_token_id:
            return False
        return tid in self.profile.static_blocked_ids

    def _select_anchor_slice(self, tokens: Sequence[int]) -> list[int]:
        """Select a bounded suffix `[cut:n]` anchored at a certified reset barrier (`<= W_max`)."""
        n = len(tokens)
        if n == 0:
            return []
        lo = max(0, n - self.max_window_tokens)
        prof = self.profile
        start = lo
        if n >= 2:
            for idx in range(lo, n - 1):
                if prof.is_barrier_token(tokens[idx]):
                    start = idx
                    break
        byte_sum = 0
        cut = n
        for idx in range(n - 1, start - 1, -1):
            blen = len(prof.token_bytes(tokens[idx]))
            if cut < n and (byte_sum + blen) > self.max_window_bytes:
                break
            byte_sum += blen
            cut = idx
        return [int(t) for t in tokens[cut:n]]

    def _split_incomplete_utf8_span(self, w_toks: list[int]) -> tuple[bytes, list[int], list[int]]:
        """Split `w_toks` into `(stable_bytes, stable_re, open_toks)` prior to the trailing open UTF-8 char."""
        prof = self.profile
        split_idx = len(w_toks) - 1
        while split_idx > 0:
            pref_b = b"".join(prof.token_bytes(t) for t in w_toks[:split_idx])
            if not _ends_with_incomplete_utf8(pref_b):
                return (
                    pref_b,
                    [int(t) for t in prof.ltok.tokenize_bytes(pref_b)] if pref_b else [],
                    w_toks[split_idx:],
                )
            split_idx -= 1
        return b"", [], list(w_toks)

    def _ensure_anchor_cache(self) -> tuple[bytes, list[int], bool, bytes, list[int], list[int]]:
        if self._cached_anchor_len == len(self._tokens):
            return (
                self._cached_anchor_bytes,
                self._cached_anchor_re,
                self._cached_inc_utf8,
                self._cached_stable_bytes,
                self._cached_stable_re,
                self._cached_open_toks,
            )
        w_toks = self._select_anchor_slice(self._tokens)
        if not w_toks:
            self._cached_anchor_len = len(self._tokens)
            self._cached_anchor_bytes = b""
            self._cached_anchor_re = []
            self._cached_inc_utf8 = False
            self._cached_stable_bytes = b""
            self._cached_stable_re = []
            self._cached_open_toks = []
            return b"", [], False, b"", [], []
        w_bytes = b"".join(self.profile.token_bytes(t) for t in w_toks)
        inc_utf8 = _ends_with_incomplete_utf8(w_bytes)
        if inc_utf8:
            base_re: list[int] = []
            stable_b, stable_re, open_toks = self._split_incomplete_utf8_span(w_toks)
        else:
            base_re = [int(t) for t in self.profile.ltok.tokenize_bytes(w_bytes)]
            stable_b, stable_re, open_toks = w_bytes, base_re, []
        self._cached_anchor_len = len(self._tokens)
        self._cached_anchor_bytes = w_bytes
        self._cached_anchor_re = base_re
        self._cached_inc_utf8 = inc_utf8
        self._cached_stable_bytes = stable_b
        self._cached_stable_re = stable_re
        self._cached_open_toks = open_toks
        return w_bytes, base_re, inc_utf8, stable_b, stable_re, open_toks

    def is_canonical_next(self, token_id: int) -> bool:
        """Return True iff appending `token_id` preserves canonical BPE under the bounded guard."""
        tid = int(token_id)
        if tid == self.eos_token_id or tid < 0 or tid >= self.profile.vocab_size:
            return True
        is_special = getattr(self.profile.ltok, "is_special_token", None)
        if callable(is_special) and bool(is_special(tid)):
            return True
        if tid in self.profile.static_blocked_ids:
            return False
        v_bytes = self.profile.token_bytes(tid)
        if not v_bytes:
            return True

        w_bytes, base_re, inc_utf8, _stable_b, stable_re, open_toks = self._ensure_anchor_cache()
        comb = w_bytes + v_bytes
        if _ends_with_incomplete_utf8(comb):
            return True
        ext_re = [int(t) for t in self.profile.ltok.tokenize_bytes(comb)]
        if inc_utf8:
            expected_tail = open_toks + [tid]
            return (
                len(ext_re) == len(stable_re) + len(expected_tail)
                and ext_re[: len(stable_re)] == stable_re
                and ext_re[len(stable_re) :] == expected_tail
            )
        return len(ext_re) == len(base_re) + 1 and ext_re[-1] == tid and ext_re[:-1] == base_re

    def is_canonical_sequence(self, token_ids: Sequence[int]) -> bool:
        """Return True iff every token in `token_ids` preserves canonical BPE sequentially."""
        if not token_ids:
            return True
        if len(token_ids) == 1:
            return self.is_canonical_next(int(token_ids[0]))
        saved_len = len(self._tokens)
        if saved_len + len(token_ids) <= self._buf_limit:
            pushed = 0
            try:
                for raw_tid in token_ids:
                    tid = int(raw_tid)
                    if not self.is_canonical_next(tid):
                        return False
                    self.accept(tid)
                    pushed += 1
                return True
            finally:
                if pushed > 0:
                    self.rollback(pushed)
        probe = CanonBPEGuard(
            self.profile,
            max_window_tokens=self.max_window_tokens,
            max_window_bytes=self.max_window_bytes,
            eos_token_id=self.eos_token_id,
        )
        probe._tokens = list(self._tokens[-self.max_window_tokens :])
        for raw_tid in token_ids:
            tid = int(raw_tid)
            if not probe.is_canonical_next(tid):
                return False
            probe.accept(tid)
        return True

    def restrict_mask_u32(self, mask_u32: np.ndarray) -> bool:
        return _restrict_static_canon_mask_u32(self.profile, mask_u32, eos_token_id=self.eos_token_id)


class CanonBPEGuardedMatcher:
    """Drop-in `LLMatcher` wrapper conforming strictly to `grammar.py`'s 10-method `__slots__` protocol.

    Matches `WhitespaceGuardedMatcher` fail-open semantics:
      - `unsafe_compute_mask_ptr`, `validate_tokens`, and `try_consume_tokens` enforce the guard.
      - `consume_token` and `consume_tokens` delegate to `_inner` and record accepted tokens in
        `_guard` without rejecting fail-open mask picks or deterministic `compute_ff_tokens()` runs.
      - Defaults to `enforce_dynamic=False` (opt-in Tier-A static hygiene only).
    """

    __slots__ = ("_inner", "_guard", "_enforce_dynamic")

    def __init__(
        self,
        inner: Any,
        guard: CanonBPEStaticGuard | CanonBPEGuard,
        *,
        enforce_dynamic: bool = False,
    ) -> None:
        if enforce_dynamic and not isinstance(guard, CanonBPEGuard):
            raise TypeError("CanonBPEGuardedMatcher(enforce_dynamic=True) requires CanonBPEGuard")
        self._inner = inner
        self._guard = guard
        self._enforce_dynamic = bool(enforce_dynamic)

    @property
    def canon_guard(self) -> CanonBPEStaticGuard | CanonBPEGuard:
        return self._guard

    def validate_tokens(self, tokens: Sequence[int]) -> bool:
        toks = [int(t) for t in tokens]
        if not toks:
            return True
        vsz = self._guard.profile.vocab_size
        if any(t < 0 or t >= vsz for t in toks):
            return False
        if self._enforce_dynamic:
            if not self._guard.is_canonical_sequence(toks):
                return False
        else:
            if any(self._guard.is_static_blocked(tid) for tid in toks):
                return False
        raw = self._inner.validate_tokens(toks)
        if isinstance(raw, bool):
            return raw
        return int(raw) == len(toks)

    def try_consume_tokens(self, tokens: Sequence[int]) -> int:
        toks = [int(t) for t in tokens]
        if not toks:
            return 0
        vsz = self._guard.profile.vocab_size
        if len(toks) == 1:
            t0 = toks[0]
            if t0 < 0 or t0 >= vsz:
                return 0
            if self._enforce_dynamic:
                if not self._guard.is_canonical_next(t0):
                    return 0
            elif self._guard.is_static_blocked(t0):
                return 0
            n = int(self._inner.try_consume_tokens(toks))
            if n == 1:
                self._guard.accept(t0)
            return n
        allowed_len = 0
        if self._enforce_dynamic:
            assert isinstance(self._guard, CanonBPEGuard)
            if len(self._guard._tokens) + len(toks) <= self._guard._buf_limit:
                try:
                    for tid in toks:
                        if tid < 0 or tid >= vsz or not self._guard.is_canonical_next(tid):
                            break
                        self._guard.accept(tid)
                        allowed_len += 1
                finally:
                    if allowed_len > 0:
                        self._guard.rollback(allowed_len)
            else:
                probe = CanonBPEGuard(
                    self._guard.profile,
                    max_window_tokens=self._guard.max_window_tokens,
                    max_window_bytes=self._guard.max_window_bytes,
                    eos_token_id=self._guard.eos_token_id,
                )
                probe._tokens = list(self._guard._tokens[-self._guard.max_window_tokens :])
                for tid in toks:
                    if tid < 0 or tid >= vsz or not probe.is_canonical_next(tid):
                        break
                    probe.accept(tid)
                    allowed_len += 1
        else:
            for tid in toks:
                if tid < 0 or tid >= vsz or self._guard.is_static_blocked(tid):
                    break
                allowed_len += 1
        if allowed_len == 0:
            return 0
        n = int(self._inner.try_consume_tokens(toks[:allowed_len]))
        if n > 0:
            self._guard.accept_many(toks[: min(n, allowed_len)])
        return n

    def consume_token(self, tok_id: int) -> bool:
        """Delegate through non-poisoning commit so fail-open picks commit without poisoning."""
        tid = int(tok_id)
        ok = consume_tokens_non_poisoning(
            self._inner,
            [tid],
            allow_guard_fail_open=True,
            vocab_size=self._guard.profile.vocab_size,
        )
        if ok:
            self._guard.accept(tid)
        return ok

    def consume_tokens(self, tokens: Sequence[int]) -> bool:
        """Delegate through non-poisoning commit so forced FF commits atomically without poisoning."""
        toks = [int(t) for t in tokens]
        if not toks:
            return True
        ok = consume_tokens_non_poisoning(
            self._inner,
            toks,
            allow_guard_fail_open=True,
            vocab_size=self._guard.profile.vocab_size,
        )
        if ok:
            self._guard.accept_many(toks)
        return ok

    def can_rollback(self, count: int) -> bool:
        n = int(count)
        if n <= 0:
            return True
        guard_can = getattr(self._guard, "can_rollback", None)
        if callable(guard_can):
            if not guard_can(n):
                return False
        elif hasattr(self._guard, "_tokens") and n > len(self._guard._tokens):
            return False
        inner_can = getattr(self._inner, "can_rollback", None)
        if callable(inner_can) and not inner_can(n):
            return False
        return True

    def rollback(self, count: int) -> bool:
        n = int(count)
        if n <= 0:
            return True
        if not self.can_rollback(n):
            return False
        if self._inner.rollback(n) is False:
            return False
        return self._guard.rollback(n) is not False

    def compute_ff_tokens(self) -> list[int]:
        return list(self._inner.compute_ff_tokens())

    def unsafe_compute_mask_ptr(self, ptr: int, nbytes: int) -> None:
        self._inner.unsafe_compute_mask_ptr(ptr, nbytes)
        n_words = int(nbytes) // 4
        if n_words > 0:
            c_arr = (ctypes.c_uint32 * n_words).from_address(int(ptr))
            mask_view = np.ctypeslib.as_array(c_arr)
            self._guard.restrict_mask_u32(mask_view)

    def compute_bitmask(self) -> bytes:
        vsz = self._guard.profile.vocab_size
        words = np.zeros(vsz // 32 + 1, dtype=np.uint32)
        self.unsafe_compute_mask_ptr(words.ctypes.data, ((vsz + 31) // 32) * 4)
        return words.tobytes()

    def compute_logit_bias(self) -> bytes:
        vsz = self._guard.profile.vocab_size
        bits = np.unpackbits(np.frombuffer(self.compute_bitmask(), np.uint8), bitorder="little")
        return (bits[:vsz] * 200).tobytes()

    def is_stopped(self) -> bool:
        return bool(self._inner.is_stopped())

    def is_accepting(self) -> bool:
        return bool(self._inner.is_accepting())

    def reset(self) -> bool:
        if self._inner.reset() is False:
            return False
        self._guard.reset()
        return True

    def deep_copy(self) -> CanonBPEGuardedMatcher:
        inner_copy = self._inner.deep_copy() if self._inner is not None else None
        return type(self)(
            inner_copy,
            self._guard.deep_copy(),
            enforce_dynamic=self._enforce_dynamic,
        )

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def _snapshot_pld_state(pld: Any) -> Any:
    if pld is None:
        return None
    snap_fn = getattr(pld, "snapshot_state", None)
    if callable(snap_fn):
        return snap_fn()
    if all(hasattr(pld, attr) for attr in ("_cursor", "_self_indexed_upto", "_self_anchors", "_self_index")):
        return (
            int(pld._cursor),
            int(pld._self_indexed_upto),
            list(pld._self_anchors),
            dict(pld._self_index),
        )
    return None


def _restore_pld_state(pld: Any, snap: Any) -> None:
    if pld is None or snap is None:
        return
    restore_fn = getattr(pld, "restore_state", None)
    if callable(restore_fn):
        restore_fn(snap)
        return
    cursor, upto, anchors, self_idx = snap
    pld._cursor = int(cursor)
    pld._self_indexed_upto = int(upto)
    pld._self_anchors = list(anchors)
    pld._self_index = dict(self_idx)


class ZeroCloneGaaDSpeculativeVerifier:
    """Zero-clone Grammar-as-a-Drafter (`GaaD`) speculative drafter & in-place verifier.

    Eliminates `LLMatcher.deep_copy()` during both speculative draft planning
    (`build_gaad_draft_plan`: atomic non-poisoning `try_consume_tokens` + `try/finally: rollback`)
    and multi-token verification (`verify_plan_in_place`: in-place advance +
    `except BaseException: rollback`), enforcing bisimulation axioms (A1-A3) across raw and
    wrapped matchers (`WhitespaceGuardedMatcher`, `SyncMatcher`, `CanonBPEGuardedMatcher`).
    """

    __slots__ = (
        "stop_token_ids",
        "vocab_size",
        "old_to_new",
        "new_to_old",
        "json_gram",
        "max_rollback_depth",
    )

    def __init__(
        self,
        stop_token_ids: AbstractSet[int] = frozenset(),
        *,
        vocab_size: int | None = None,
        new_to_old: np.ndarray | None = None,
        old_to_new: np.ndarray | None = None,
        json_gram: Any = None,
        max_rollback_depth: int = 128,
    ) -> None:
        if int(max_rollback_depth) < 1:
            raise ValueError(f"max_rollback_depth must be >= 1, got {max_rollback_depth}")
        self.stop_token_ids = frozenset(int(t) for t in stop_token_ids)
        if vocab_size is not None:
            self.vocab_size: int | None = int(vocab_size)
        else:
            ltok = getattr(json_gram, "ltok", None) if json_gram is not None else None
            inferred_vsz = getattr(ltok, "vocab_size", None) if ltok is not None else None
            self.vocab_size = (
                int(inferred_vsz)
                if isinstance(inferred_vsz, int) and not isinstance(inferred_vsz, bool) and inferred_vsz > 0
                else None
            )
        self.new_to_old = new_to_old
        self.old_to_new = old_to_new
        self.json_gram = json_gram
        self.max_rollback_depth = int(max_rollback_depth)

    def _token_in_bounds(self, tok: int) -> bool:
        if tok in self.stop_token_ids or tok < 0:
            return False
        if self.vocab_size is not None and tok >= self.vocab_size:
            return False
        if self.old_to_new is not None and (tok >= len(self.old_to_new) or int(self.old_to_new[tok]) < 0):
            return False
        return True

    def _has_pruned_token(self, matcher: Any) -> bool:
        return matcher_has_any_pruned_token(matcher, self.json_gram, self.new_to_old)

    def filter_drafts_zero_clone(
        self,
        drafts: Sequence[int],
        matcher: Any,
        *,
        max_len: int | None = None,
        stop_on_ff: bool = True,
    ) -> list[int]:
        """Drop-in zero-clone replacement for `filter_drafts_with_grammar` (exact bisimulation)."""
        if not drafts:
            return []
        limit = len(drafts) if max_len is None else max(0, int(max_len))
        if limit == 0:
            return []
        if matcher is None:
            out: list[int] = []
            for raw_dt in drafts[:limit]:
                dt = int(raw_dt)
                if not self._token_in_bounds(dt):
                    break
                out.append(dt)
            return out
        if matcher.is_stopped():
            return []
        if not self._has_pruned_token(matcher):
            return []

        cap = min(limit, _effective_rollback_cap(matcher, self.max_rollback_depth))
        if cap <= 0:
            return []
        safe: list[int] = []
        consumed = 0
        try:
            for raw_dt in drafts[:cap]:
                dt = int(raw_dt)
                if not self._token_in_bounds(dt):
                    break
                n_acc = int(matcher.try_consume_tokens([dt]))
                if n_acc != 1:
                    break
                consumed += 1
                if matcher.is_stopped():
                    break
                if stop_on_ff and take_ff_prefix(matcher, self.stop_token_ids):
                    break
                if not self._has_pruned_token(matcher):
                    break
                safe.append(dt)
        finally:
            if consumed > 0:
                rollback_matcher_exact(matcher, consumed)
        return safe

    def build_gaad_draft_plan(
        self,
        matcher: Any,
        sim_ctx: Sequence[int],
        propose_fn: Callable[[Sequence[int], int], Sequence[int]],
        *,
        max_model_tokens: int = 6,
        max_total_tokens: int = 12,
        pld_drafter: Any = None,
    ) -> list[tuple[int, bool]]:
        """Build interleaved `(token_id, is_forced_ff)` draft plan with ZERO `deep_copy()` calls.

        Guarantees both `matcher` state (`try/finally: rollback`) and optional `pld_drafter`
        `_cursor`/`_self_index` state are restored cleanly on exit (including on exceptions).
        """
        if matcher is None or matcher.is_stopped():
            return []
        eff_total = min(int(max_total_tokens), _effective_rollback_cap(matcher, self.max_rollback_depth))
        eff_model = max(0, int(max_model_tokens))
        if eff_total <= 0:
            return []

        pld_snap = _snapshot_pld_state(pld_drafter)
        plan: list[tuple[int, bool]] = []
        ctx = [int(t) for t in sim_ctx]
        model_used = 0
        consumed = 0
        try:
            while len(plan) < eff_total and not matcher.is_stopped():
                ff = take_ff_prefix(matcher, self.stop_token_ids)
                if ff:
                    clean_take: list[int] = []
                    for t in ff[: eff_total - len(plan)]:
                        if not self._token_in_bounds(t):
                            break
                        clean_take.append(t)
                    if not clean_take:
                        break
                    if not consume_tokens_non_poisoning(
                        matcher, clean_take, allow_guard_fail_open=True, vocab_size=self.vocab_size
                    ):
                        break
                    consumed += len(clean_take)
                    for t in clean_take:
                        plan.append((t, True))
                        ctx.append(t)
                    continue

                if model_used >= eff_model:
                    break
                if not self._has_pruned_token(matcher):
                    break
                rem_m = min(eff_model - model_used, eff_total - len(plan))
                cands = propose_fn(ctx, rem_m)
                if not cands:
                    break
                added_any = False
                for raw_dt in cands:
                    if model_used >= eff_model or len(plan) >= eff_total:
                        break
                    dt = int(raw_dt)
                    if not self._token_in_bounds(dt):
                        break
                    if int(matcher.try_consume_tokens([dt])) != 1:
                        break
                    consumed += 1
                    plan.append((dt, False))
                    ctx.append(dt)
                    model_used += 1
                    added_any = True
                    if matcher.is_stopped():
                        break
                    if take_ff_prefix(matcher, self.stop_token_ids):
                        break
                    if not self._has_pruned_token(matcher):
                        break
                if not added_any:
                    break
        finally:
            if consumed > 0:
                rollback_matcher_exact(matcher, consumed)
            _restore_pld_state(pld_drafter, pld_snap)
        return plan

    def verify_plan_in_place(
        self,
        matcher: Any,
        pending_tokens: Sequence[int],
        draft_plan: Sequence[tuple[int, bool]],
        pick_token_fn: Callable[[int, Any, list[int]], int],
        *,
        emitted_history: Sequence[int],
        max_new_tokens: int,
    ) -> dict[str, Any]:
        """Verify `draft_plan` IN-PLACE on live `matcher` with ZERO `deep_copy()` calls.

        Preconditions:
          - `len(pending_tokens) >= 1` (anchor token + any committed FF prefix).
          - `pick_token_fn(slot_idx, matcher, emitted_history)` MUST return either a token in
            `stop_token_ids` or a grammar-valid token for the current `matcher` state (e.g. via
            `GrammarHelper.pick_valid_token`); returning a grammar-invalid token raises
            `RuntimeError` and atomically rolls back without poisoning `LLMatcher`.
        """
        m_pend = len(pending_tokens)
        if m_pend < 1:
            raise ValueError("verify_plan_in_place requires len(pending_tokens) >= 1")
        draft_toks = [int(t) for t, _ in draft_plan]
        k_len = len(draft_toks)
        rem_cap = max(0, int(max_new_tokens))

        if rem_cap == 0 or matcher.is_stopped():
            return {
                "emitted": [],
                "next_pending": [],
                "accepted_drafts": 0,
                "ff_accepted_in_window": 0,
                "ff_appended_tail": 0,
                "logit_evals": 0,
                "kv_keep_inputs": m_pend,
                "kv_rewound_cols": k_len,
                "stopped": True,
            }

        emitted: list[int] = []
        hist = [int(t) for t in emitted_history]
        next_pending: list[int] = []
        accepted_drafts = 0
        ff_accepted_in_window = 0
        ff_appended_tail = 0
        logit_evals = 0
        stopped = False
        matcher_consumed = 0

        def _commit_ff_tokens(ff_slice: list[int]) -> int:
            nonlocal matcher_consumed
            if not ff_slice:
                return 0
            if not consume_tokens_non_poisoning(
                matcher, ff_slice, allow_guard_fail_open=True, vocab_size=self.vocab_size
            ):
                raise RuntimeError(f"Deterministic FF consume failed on {len(ff_slice)} tokens")
            matcher_consumed += len(ff_slice)
            return len(ff_slice)

        try:
            j = 0
            while j < k_len and len(emitted) < rem_cap:
                if matcher.is_stopped():
                    stopped = True
                    break

                ff_cur = take_ff_prefix(matcher, self.stop_token_ids)
                if ff_cur:
                    n_in = 0
                    while (
                        n_in < len(ff_cur)
                        and (j + n_in) < k_len
                        and draft_toks[j + n_in] == ff_cur[n_in]
                        and (len(emitted) + n_in) < rem_cap
                    ):
                        n_in += 1
                    if n_in > 0:
                        ff_in = ff_cur[:n_in]
                        _commit_ff_tokens(ff_in)
                        emitted.extend(ff_in)
                        hist.extend(ff_in)
                        accepted_drafts += n_in
                        ff_accepted_in_window += n_in
                    ff_rem = ff_cur[n_in : max(n_in, min(len(ff_cur), n_in + (rem_cap - len(emitted))))]
                    if ff_rem:
                        _commit_ff_tokens(ff_rem)
                        emitted.extend(ff_rem)
                        hist.extend(ff_rem)
                        ff_appended_tail += len(ff_rem)
                    if matcher.is_stopped() or len(emitted) >= rem_cap:
                        stopped = True
                        break
                    if ff_rem:
                        next_pending = list(ff_rem)
                        break
                    j += n_in
                    continue

                logit_evals += 1
                target_tok = int(pick_token_fn(j, matcher, hist))
                if target_tok in self.stop_token_ids:
                    stopped = True
                    break
                if (
                    target_tok < 0
                    or (self.vocab_size is not None and target_tok >= self.vocab_size)
                    or not consume_tokens_non_poisoning(
                        matcher, [target_tok], allow_guard_fail_open=True, vocab_size=self.vocab_size
                    )
                ):
                    raise RuntimeError(f"pick_token_fn returned grammar-invalid token {target_tok}")
                matcher_consumed += 1
                emitted.append(target_tok)
                hist.append(target_tok)

                if target_tok == draft_toks[j]:
                    accepted_drafts += 1
                    if matcher.is_stopped() or len(emitted) >= rem_cap:
                        stopped = True
                        break
                    j += 1
                    continue

                if matcher.is_stopped() or len(emitted) >= rem_cap:
                    stopped = True
                    break
                next_pending = [target_tok]
                ff_after = take_ff_prefix(matcher, self.stop_token_ids)
                if ff_after and len(emitted) < rem_cap:
                    used = ff_after[: rem_cap - len(emitted)]
                    _commit_ff_tokens(used)
                    emitted.extend(used)
                    hist.extend(used)
                    ff_appended_tail += len(used)
                    next_pending.extend(used)
                if matcher.is_stopped() or len(emitted) >= rem_cap:
                    stopped = True
                    next_pending = []
                break
            else:
                if not stopped and not matcher.is_stopped() and len(emitted) < rem_cap:
                    ff_end = take_ff_prefix(matcher, self.stop_token_ids)
                    if ff_end:
                        used = ff_end[: rem_cap - len(emitted)]
                        _commit_ff_tokens(used)
                        emitted.extend(used)
                        hist.extend(used)
                        ff_appended_tail += len(used)
                        if matcher.is_stopped() or len(emitted) >= rem_cap:
                            stopped = True
                        else:
                            next_pending = list(used)
                    else:
                        logit_evals += 1
                        bonus_tok = int(pick_token_fn(k_len, matcher, hist))
                        if bonus_tok in self.stop_token_ids:
                            stopped = True
                        else:
                            if (
                                bonus_tok < 0
                                or (self.vocab_size is not None and bonus_tok >= self.vocab_size)
                                or not consume_tokens_non_poisoning(
                                    matcher, [bonus_tok], allow_guard_fail_open=True, vocab_size=self.vocab_size
                                )
                            ):
                                raise RuntimeError(f"bonus pick_token_fn returned grammar-invalid token {bonus_tok}")
                            matcher_consumed += 1
                            emitted.append(bonus_tok)
                            hist.append(bonus_tok)
                            if matcher.is_stopped() or len(emitted) >= rem_cap:
                                stopped = True
                            else:
                                next_pending = [bonus_tok]
                                ff_bonus = take_ff_prefix(matcher, self.stop_token_ids)
                                if ff_bonus and len(emitted) < rem_cap:
                                    used = ff_bonus[: rem_cap - len(emitted)]
                                    _commit_ff_tokens(used)
                                    emitted.extend(used)
                                    hist.extend(used)
                                    ff_appended_tail += len(used)
                                    next_pending.extend(used)
                                if matcher.is_stopped() or len(emitted) >= rem_cap:
                                    stopped = True
                                    next_pending = []
        except BaseException:
            if matcher_consumed > 0:
                rollback_matcher_exact(matcher, matcher_consumed)
            raise

        kv_keep_inputs = m_pend + accepted_drafts
        return {
            "emitted": emitted,
            "next_pending": next_pending,
            "accepted_drafts": accepted_drafts,
            "ff_accepted_in_window": ff_accepted_in_window,
            "ff_appended_tail": ff_appended_tail,
            "logit_evals": logit_evals,
            "kv_keep_inputs": kv_keep_inputs,
            "kv_rewound_cols": k_len - accepted_drafts,
            "stopped": stopped,
        }


GaaDZeroCloneVerifier = ZeroCloneGaaDSpeculativeVerifier


__all__ = [
    "BudgetClosureGuard",
    "BudgetClosureGuardedMatcher",
    "FiniteSetTrieMatcher",
    "CanonBPEGuard",
    "CanonBPEGuardedMatcher",
    "CanonBPEProfile",
    "CanonBPEStaticGuard",
    "DEFAULT_GRAMMAR_CACHE_ENTRIES",
    "DEFAULT_MAX_UNORDERED_DFA_STATES",
    "DEFAULT_MAX_UNORDERED_EXACT_KEYS",
    "DEFAULT_MAX_WHITESPACE_RUN",
    "GaaDZeroCloneVerifier",
    "GrammarCacheKey",
    "GrammarHelper",
    "GrammarHelperCache",
    "MatcherRoundTx",
    "PerDocGrammarHelper",
    "SyncMatcher",
    "WhitespaceGuard",
    "WhitespaceGuardedMatcher",
    "WhitespaceProfile",
    "ZeroCloneGaaDSpeculativeVerifier",
    "apply_loop_breaker_penalties_1d",
    "compute_loop_breaker_penalties",
    "compute_rolling_doc_order",
    "consume_tokens_non_poisoning",
    "detect_catastrophic_token_loop",
    "find_whitespace_guards",
    "gather_topk_stats_mlx",
    "get_canon_bpe_profile",
    "get_whitespace_profile",
    "grammar_is_accepting",
    "grammar_is_clean_stop",
    "is_repeat_loop_abort",
    "json_schema_to_unordered_lark",
    "matcher_has_any_pruned_token",
    "normalize_json_schema",
    "pick_valid_token_safe",
    "preserve_whitespace_guards",
    "resolve_grammar_termination",
    "rollback_matcher_exact",
    "safe_argmax_1d",
    "sample_unconstrained",
    "supports_deep_copy",
    "supports_zero_clone_rollback",
    "take_ff_prefix",
    "try_sample_topk_row",
    "validate_json_against_schema",
    "validate_token_non_poisoning",
]
