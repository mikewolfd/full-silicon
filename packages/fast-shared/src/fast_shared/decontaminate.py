#!/usr/bin/env python3
"""Exact-normalized + 13-gram + short-substring SFT decontamination across 6 local outcome benchmarks.

Prevents benchmark test-set leakage before LoRA / QLoRA / SFT training.
Reads ONLY local cached benchmark artifacts under ``~/.cache/fast-silicon/outcome-benchmarks/``:
  1. ``math_500`` (``math_500/test.jsonl``)
  2. ``mmlu_redux_2`` (``mmlu_redux_2/*/data-*.arrow``)
  3. ``liquidai_extraction`` (``liquidai_extraction/*.parquet``)
  4. ``jsonschemabench`` (``jsonschemabench/*/*.parquet``)
  5. ``bfcl_v3`` (``bfcl_v3/BFCL_v3_*.json``)
  6. ``ifbench_test`` (``ifbench_test/**/*.parquet``)

Zero network downloads, zero GPU usage, fails gracefully when optional benchmark caches
are absent on a fresh machine (unless ``strict_missing=True``).
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence as SequenceABC
import contextlib
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import math
from numbers import Integral, Real
import os
from pathlib import Path
import re
import sys
from typing import Any, Callable, Iterable, Sequence
import unicodedata
import uuid

DEFAULT_BENCHMARK_ROOT = Path.home() / ".cache/fast-silicon/outcome-benchmarks"
DEFAULT_NGRAM_SIZE = 13
DEFAULT_MIN_EXACT_CHARS = 24

SUPPORTED_BENCHMARKS: tuple[str, ...] = (
    "math_500",
    "mmlu_redux_2",
    "liquidai_extraction",
    "jsonschemabench",
    "bfcl_v3",
    "ifbench_test",
)

_WS_RE = re.compile(r"\s+")
# CJK Unified Ideographs / Ext-A / Compat / Hiragana / Katakana tokenize per character
# so non-spaced Chinese/Japanese text produces real tokens & 13-grams.
_CJK_RANGES = r"\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"
# Preserve script combining marks (Latin, Hebrew, Arabic, Devanagari, Thai) inside words.
_COMBINING_MARKS = (
    r"\u0300-\u036f"
    r"\u0591-\u05c7"
    r"\u0610-\u065f\u0670"
    r"\u0900-\u0903\u093a-\u094f\u0951-\u0957\u0962-\u0963"
    r"\u0e31\u0e34-\u0e3a\u0e47-\u0e4e"
)
_WORD_RE = re.compile(
    rf"[{_CJK_RANGES}]|(?:[^\W_{_CJK_RANGES}][{_COMBINING_MARKS}]*)+"
)
_GEMMA_TURN_RE = re.compile(r"<\|turn>(?:system|developer|user|model|assistant)\s*\n(.*?)<turn\|>", flags=re.DOTALL)
_SPECIAL_TOKEN_RE = re.compile(
    r"<(?:bos|eos|pad|\|endoftext\||\|im_start\||\|im_end\||\|think\|)>"
    r"|<\|(?:turn|thought|channel)>|<(?:turn|thought|channel)\|>"
)
_MIN_SAFE_ALNUM_CHARS = 8
_MIN_SAFE_ALNUM_RETENTION = 0.70


def normalize_text(text: str) -> str:
    """Canonical lowercase NFKC whitespace-collapsed normalization."""
    s = unicodedata.normalize("NFKC", text).lower()
    return _WS_RE.sub(" ", s).strip()


def normalize_alnum(text: str) -> str:
    """Unicode-aware word/CJK token string robust to punctuation/LaTeX spacing shifts."""
    s = unicodedata.normalize("NFKC", text).lower()
    return " ".join(_WORD_RE.findall(s))


def word_tokens(text: str) -> list[str]:
    """Extract normalized Unicode word & CJK tokens for n-gram decontamination."""
    return _WORD_RE.findall(unicodedata.normalize("NFKC", text).lower())


def _is_safe_alnum_key(norm: str, alnum: str, toks: Sequence[str]) -> bool:
    """Reject tiny, digits-only, or overly lossy (>30% dropped) keys from `exact_alnum_map`."""
    if not alnum or len(alnum) < _MIN_SAFE_ALNUM_CHARS:
        return False
    non_ws_alnum = "".join(toks)
    if not non_ws_alnum or non_ws_alnum.isdigit():
        return False
    non_ws_norm = _WS_RE.sub("", norm)
    if not non_ws_norm:
        return False
    return len(non_ws_alnum) >= (_MIN_SAFE_ALNUM_RETENTION * len(non_ws_norm))


def iter_word_ngrams(tokens: Sequence[str], n: int = DEFAULT_NGRAM_SIZE) -> Iterable[tuple[str, ...]]:
    """Yield all contiguous word ``n``-grams from ``tokens``."""
    if n <= 0 or len(tokens) < n:
        return
    for i in range(len(tokens) - n + 1):
        yield tuple(tokens[i : i + n])


@dataclass(frozen=True)
class BenchmarkRef:
    """Provenance tag for a cached evaluation item."""

    benchmark: str
    item_id: str
    norm_text: str
    alnum_text: str


@dataclass
class ContaminationMatch:
    """Structured match explaining why a candidate SFT record was flagged."""

    rule: str  # "exact_normalized" | "exact_substring" | "ngram_13"
    benchmark: str
    item_id: str
    snippet: str

    def to_dict(self) -> dict[str, str]:
        return {
            "rule": self.rule,
            "benchmark": self.benchmark,
            "item_id": self.item_id,
            "snippet": self.snippet,
        }


def _non_cache_files(base_dir: Path, pattern: str, *, recursive: bool = True) -> list[Path]:
    if not base_dir.is_dir():
        return []
    it = base_dir.rglob(pattern) if recursive else base_dir.glob(pattern)
    out: list[Path] = []
    for p in sorted(it):
        if not p.is_file():
            continue
        rel_parts = p.relative_to(base_dir).parts
        if ".cache" in rel_parts:
            continue
        out.append(p)
    return out


def _read_jsonl_or_list(path: Path) -> list[dict[str, Any]]:
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        return []
    if raw.startswith("["):
        parsed = json.loads(raw)
        return [r for r in parsed if isinstance(r, dict)] if isinstance(parsed, list) else []
    rows: list[dict[str, Any]] = []
    for line in raw.splitlines():
        s = line.strip()
        if s:
            obj = json.loads(s)
            if isinstance(obj, dict):
                rows.append(obj)
    return rows


def _extract_bfcl_question_text(question_obj: Any) -> str:
    """Flatten BFCL v3 nested turn-message structures into a single text string."""
    if isinstance(question_obj, str):
        return question_obj.strip()
    parts: list[str] = []
    if isinstance(question_obj, list):
        for turn in question_obj:
            if isinstance(turn, list):
                for msg in turn:
                    if isinstance(msg, dict) and isinstance(msg.get("content"), str):
                        c = msg["content"].strip()
                        if c:
                            parts.append(c)
                    elif isinstance(msg, str) and msg.strip():
                        parts.append(msg.strip())
            elif isinstance(turn, dict) and isinstance(turn.get("content"), str):
                c = turn["content"].strip()
                if c:
                    parts.append(c)
            elif isinstance(turn, str) and turn.strip():
                parts.append(turn.strip())
    return "\n".join(parts)


@dataclass
class DecontaminationIndex:
    """In-memory exact + 13-gram + fast short-substring decontamination index over local outcome benchmarks."""

    ngram_size: int = DEFAULT_NGRAM_SIZE
    min_exact_chars: int = DEFAULT_MIN_EXACT_CHARS
    exact_norm_map: dict[str, BenchmarkRef] = field(default_factory=dict)
    exact_alnum_map: dict[str, BenchmarkRef] = field(default_factory=dict)
    ngram_map: dict[tuple[str, ...], BenchmarkRef] = field(default_factory=dict)
    item_counts: dict[str, int] = field(default_factory=dict)
    loaded_benchmarks: list[str] = field(default_factory=list)
    missing_benchmarks: list[str] = field(default_factory=list)
    # Inverted indexes for exact short-question (< ngram_size words, >= min_exact_chars)
    # substring containment: keyed by a single high-signal anchor 3-gram (or token if < 3 words)
    # so clean records pay O(|tokens|) dict lookups instead of scanning all refs.
    short_trigram_index: dict[tuple[str, str, str], list[tuple[BenchmarkRef, str]]] = field(
        default_factory=dict
    )
    short_unigram_index: dict[str, list[tuple[BenchmarkRef, str]]] = field(
        default_factory=dict
    )

    @property
    def total_items(self) -> int:
        return sum(self.item_counts.values())

    def _trigram_min_alnum(self) -> int:
        return max(1, (int(self.min_exact_chars) * 2) // 3)

    def add_item(self, benchmark: str, item_id: str, text: str) -> None:
        norm = normalize_text(text)
        toks = word_tokens(text)
        alnum = " ".join(toks)
        if not norm and not alnum:
            return
        ref = BenchmarkRef(
            benchmark=benchmark,
            item_id=item_id,
            norm_text=norm,
            alnum_text=alnum,
        )
        self.item_counts[benchmark] = self.item_counts.get(benchmark, 0) + 1
        # Whole-segment `exact_norm_map` indexes ALL non-empty benchmark items (100% verbatim
        # self-recall); `exact_alnum_map` skips degenerate/lossy keys so short digits or heavily
        # stripped strings cannot trigger false positives on clean answers.
        if norm:
            self.exact_norm_map.setdefault(norm, ref)
        if _is_safe_alnum_key(norm, alnum, toks):
            self.exact_alnum_map.setdefault(alnum, ref)

        if len(toks) >= self.ngram_size:
            for ng in iter_word_ngrams(toks, self.ngram_size):
                self.ngram_map.setdefault(ng, ref)
        elif len(norm) >= self.min_exact_chars and toks:
            needle = f" {alnum} "
            tg_min_alnum = self._trigram_min_alnum()
            if len(toks) >= 3 and len(alnum) >= tg_min_alnum:
                # Choose the 3-gram with maximum total character length (highest selectivity).
                best_tg = max(
                    ((toks[i], toks[i + 1], toks[i + 2]) for i in range(len(toks) - 2)),
                    key=lambda tg: len(tg[0]) + len(tg[1]) + len(tg[2]),
                )
                self.short_trigram_index.setdefault(best_tg, []).append((ref, needle))
            elif len(alnum) >= self.min_exact_chars:
                best_tok = max(toks, key=len)
                self.short_unigram_index.setdefault(best_tok, []).append((ref, needle))

    def _load_math_500(self, root: Path) -> bool:
        math_path = root / "math_500" / "test.jsonl"
        if not math_path.is_file():
            return False
        loaded_any = False
        with math_path.open("r", encoding="utf-8") as fh:
            for line_no, raw in enumerate(fh):
                raw = raw.strip()
                if not raw:
                    continue
                row = json.loads(raw)
                item_id = str(row.get("unique_id", f"math_500:{line_no}"))
                problem = str(row.get("problem", "")).strip()
                if problem:
                    self.add_item("math_500", item_id, problem)
                    loaded_any = True
        return loaded_any

    def _load_mmlu_redux_2(self, root: Path) -> bool:
        mmlu_dir = root / "mmlu_redux_2"
        arrow_files = _non_cache_files(mmlu_dir, "data-*.arrow", recursive=True)
        if not arrow_files:
            return False
        import pyarrow as pa
        import pyarrow.ipc as ipc

        loaded_any = False
        for af in arrow_files:
            subject = af.parent.name
            with pa.memory_map(str(af), "r") as src:
                try:
                    table = ipc.open_stream(src).read_all()
                except Exception:
                    src.seek(0)
                    table = ipc.open_file(src).read_all()
            if "question" not in table.column_names:
                continue
            q_list = table["question"].to_pylist()
            for row_i, q_val in enumerate(q_list):
                q_text = str(q_val or "").strip()
                if q_text:
                    self.add_item("mmlu_redux_2", f"{subject}:{row_i}", q_text)
                    loaded_any = True
        return loaded_any

    def _load_liquidai_extraction(self, root: Path) -> bool:
        lq_dir = root / "liquidai_extraction"
        parquet_files = _non_cache_files(lq_dir, "*.parquet", recursive=True)
        if not parquet_files:
            return False
        import pyarrow.parquet as pq

        loaded_any = False
        for pf in parquet_files:
            schema_cols = set(pq.read_schema(pf).names)
            if "document" not in schema_cols:
                continue
            cols = ["document"] + (["id"] if "id" in schema_cols else [])
            tbl = pq.read_table(pf, columns=cols)
            docs = tbl["document"].to_pylist()
            ids = tbl["id"].to_pylist() if "id" in cols else [None] * len(docs)
            for row_i, (doc_val, id_val) in enumerate(zip(docs, ids)):
                doc_text = str(doc_val or "").strip()
                if doc_text:
                    item_id = str(id_val) if id_val is not None and str(id_val).strip() else f"{pf.stem}:{row_i}"
                    self.add_item("liquidai_extraction", item_id, doc_text)
                    loaded_any = True
        return loaded_any

    def _load_jsonschemabench(self, root: Path) -> bool:
        jsb_dir = root / "jsonschemabench"
        parquet_files = _non_cache_files(jsb_dir, "*.parquet", recursive=True)
        if not parquet_files:
            return False
        import pyarrow.parquet as pq

        loaded_any = False
        for pf in parquet_files:
            schema_cols = set(pq.read_schema(pf).names)
            if "json_schema" not in schema_cols:
                continue
            cols = ["json_schema"] + (["unique_id"] if "unique_id" in schema_cols else [])
            tbl = pq.read_table(pf, columns=cols)
            schemas = tbl["json_schema"].to_pylist()
            uids = tbl["unique_id"].to_pylist() if "unique_id" in cols else [None] * len(schemas)
            subset = pf.parent.name if pf.parent != jsb_dir else pf.stem
            for row_i, (s_val, uid_val) in enumerate(zip(schemas, uids)):
                s_text = str(s_val or "").strip()
                if s_text:
                    uid = str(uid_val) if uid_val is not None and str(uid_val).strip() else str(row_i)
                    self.add_item("jsonschemabench", f"{subset}:{uid}", s_text)
                    loaded_any = True
        return loaded_any

    def _load_bfcl_v3(self, root: Path) -> bool:
        bfcl_dir = root / "bfcl_v3"
        # Top-level BFCL_v3_*.json files hold the questions; exclude possible_answer/ subdirectory.
        q_files = _non_cache_files(bfcl_dir, "BFCL_v3_*.json", recursive=False)
        if not q_files:
            return False
        loaded_any = False
        for jf in q_files:
            for row_i, row in enumerate(_read_jsonl_or_list(jf)):
                q_text = _extract_bfcl_question_text(row.get("question"))
                if q_text:
                    item_id = str(row.get("id") or f"{jf.stem}:{row_i}")
                    self.add_item("bfcl_v3", item_id, q_text)
                    loaded_any = True
        return loaded_any

    def _load_ifbench_test(self, root: Path) -> bool:
        ifb_dir = root / "ifbench_test"
        parquet_files = _non_cache_files(ifb_dir, "*.parquet", recursive=True)
        if parquet_files:
            import pyarrow.parquet as pq

            loaded_any = False
            for pf in parquet_files:
                schema_cols = set(pq.read_schema(pf).names)
                if "prompt" not in schema_cols:
                    continue
                cols = ["prompt"] + (["key"] if "key" in schema_cols else [])
                tbl = pq.read_table(pf, columns=cols)
                prompts = tbl["prompt"].to_pylist()
                keys = tbl["key"].to_pylist() if "key" in cols else [None] * len(prompts)
                for row_i, (p_val, k_val) in enumerate(zip(prompts, keys)):
                    p_text = str(p_val or "").strip()
                    if p_text:
                        item_id = str(k_val) if k_val is not None and str(k_val).strip() else f"ifbench_test:{row_i}"
                        self.add_item("ifbench_test", item_id, p_text)
                        loaded_any = True
            return loaded_any

        jsonl_files = _non_cache_files(ifb_dir, "*.jsonl", recursive=True)
        if not jsonl_files:
            return False
        loaded_any = False
        for jf in jsonl_files:
            for row_i, row in enumerate(_read_jsonl_or_list(jf)):
                p_text = str(row.get("prompt") or "").strip()
                if p_text:
                    item_id = str(row.get("key") if row.get("key") is not None else f"ifbench_test:{row_i}")
                    self.add_item("ifbench_test", item_id, p_text)
                    loaded_any = True
        return loaded_any

    @classmethod
    def from_cached_benchmarks(
        cls,
        benchmark_root: Path | str = DEFAULT_BENCHMARK_ROOT,
        *,
        benchmarks: Sequence[str] | None = None,
        strict_missing: bool = False,
        include_math_500: bool | None = None,
        include_mmlu_redux_2: bool | None = None,
        ngram_size: int = DEFAULT_NGRAM_SIZE,
        min_exact_chars: int = DEFAULT_MIN_EXACT_CHARS,
    ) -> "DecontaminationIndex":
        """Build index directly from cached local outcome benchmark artifacts.

        Supports all 6 canonical local suites: ``math_500``, ``mmlu_redux_2``,
        ``liquidai_extraction``, ``jsonschemabench``, ``bfcl_v3``, and ``ifbench_test``.
        When ``strict_missing=False`` (default), missing benchmark subdirectories are
        recorded in ``missing_benchmarks`` without failing so fresh machines degrade gracefully.
        """
        root = Path(benchmark_root).expanduser()
        idx = cls(ngram_size=ngram_size, min_exact_chars=min_exact_chars)

        if benchmarks is None:
            selected = list(SUPPORTED_BENCHMARKS)
        else:
            selected = []
            for raw_name in benchmarks:
                name = str(raw_name).strip()
                if name not in SUPPORTED_BENCHMARKS:
                    raise ValueError(
                        f"Unsupported benchmark {raw_name!r}; expected one of {SUPPORTED_BENCHMARKS}"
                    )
                if name not in selected:
                    selected.append(name)

        if include_math_500 is False and "math_500" in selected:
            selected.remove("math_500")
        elif include_math_500 is True and "math_500" not in selected:
            selected.append("math_500")

        if include_mmlu_redux_2 is False and "mmlu_redux_2" in selected:
            selected.remove("mmlu_redux_2")
        elif include_mmlu_redux_2 is True and "mmlu_redux_2" not in selected:
            selected.append("mmlu_redux_2")

        loaders: dict[str, Callable[[Path], bool]] = {
            "math_500": idx._load_math_500,
            "mmlu_redux_2": idx._load_mmlu_redux_2,
            "liquidai_extraction": idx._load_liquidai_extraction,
            "jsonschemabench": idx._load_jsonschemabench,
            "bfcl_v3": idx._load_bfcl_v3,
            "ifbench_test": idx._load_ifbench_test,
        }

        for bm in selected:
            ok = loaders[bm](root)
            if ok:
                idx.loaded_benchmarks.append(bm)
            else:
                if strict_missing:
                    raise FileNotFoundError(
                        f"Missing cached benchmark {bm!r} under {root / bm}"
                    )
                idx.missing_benchmarks.append(bm)

        return idx

    def check_texts(self, texts: Sequence[str]) -> ContaminationMatch | None:
        """Return first ``ContaminationMatch`` across candidate texts, or ``None`` if clean."""
        # 1. Exact normalized match on any individual segment or combined string.
        combined = "\n".join(t for t in texts if t)
        probe_segments = list(texts)
        if len(texts) > 1 and combined:
            probe_segments.append(combined)

        for seg in probe_segments:
            norm = normalize_text(seg)
            if norm in self.exact_norm_map:
                ref = self.exact_norm_map[norm]
                return ContaminationMatch(
                    rule="exact_normalized",
                    benchmark=ref.benchmark,
                    item_id=ref.item_id,
                    snippet=norm[:160],
                )
            alnum = normalize_alnum(seg)
            if alnum in self.exact_alnum_map:
                ref = self.exact_alnum_map[alnum]
                return ContaminationMatch(
                    rule="exact_normalized",
                    benchmark=ref.benchmark,
                    item_id=ref.item_id,
                    snippet=alnum[:160],
                )

        # 2. Word N-gram overlap (default 13-gram) — O(|tokens|) hash lookup.
        seg_tokens: list[list[str]] = [word_tokens(seg) for seg in probe_segments]
        for toks in seg_tokens:
            for ng in iter_word_ngrams(toks, self.ngram_size):
                ref = self.ngram_map.get(ng)
                if ref is not None:
                    return ContaminationMatch(
                        rule=f"ngram_{self.ngram_size}",
                        benchmark=ref.benchmark,
                        item_id=ref.item_id,
                        snippet=" ".join(ng),
                    )

        # 3. Exact normalized substring check for short (< ngram_size words, >= min_exact_chars)
        # benchmark questions embedded inside longer chat templates / system wrappers, accelerated
        # via inverted anchor 3-gram / unigram index (O(|tokens|) on clean records).
        comb_toks = (
            seg_tokens[-1]
            if (len(texts) > 1 and combined)
            else (seg_tokens[0] if seg_tokens else [])
        )
        if comb_toks:
            comb_alnum = f" {' '.join(comb_toks)} "
            if len(comb_alnum) >= self._trigram_min_alnum() + 2:
                tg_index = self.short_trigram_index
                if tg_index and len(comb_toks) >= 3:
                    checked_ids: set[tuple[str, str]] = set()
                    for i in range(len(comb_toks) - 2):
                        bucket = tg_index.get(
                            (comb_toks[i], comb_toks[i + 1], comb_toks[i + 2])
                        )
                        if bucket is None:
                            continue
                        for ref, needle in bucket:
                            rk = (ref.benchmark, ref.item_id)
                            if rk in checked_ids:
                                continue
                            checked_ids.add(rk)
                            if needle in comb_alnum:
                                return ContaminationMatch(
                                    rule="exact_substring",
                                    benchmark=ref.benchmark,
                                    item_id=ref.item_id,
                                    snippet=ref.alnum_text[:160],
                                )
                ug_index = self.short_unigram_index
                if ug_index:
                    checked_u: set[tuple[str, str]] = set()
                    for tok in set(comb_toks):
                        bucket = ug_index.get(tok)
                        if bucket is None:
                            continue
                        for ref, needle in bucket:
                            rk = (ref.benchmark, ref.item_id)
                            if rk in checked_u:
                                continue
                            checked_u.add(rk)
                            if needle in comb_alnum:
                                return ContaminationMatch(
                                    rule="exact_substring",
                                    benchmark=ref.benchmark,
                                    item_id=ref.item_id,
                                    snippet=ref.alnum_text[:160],
                                )

        return None

    def check_record(self, record: dict[str, Any]) -> ContaminationMatch | None:
        """Extract all text fields from an SFT JSONL record and check for contamination."""
        texts = extract_record_texts(record)
        return self.check_texts(texts)


def extract_record_texts(record: dict[str, Any]) -> list[str]:
    """Extract candidate text segments from common SFT JSONL schemas."""
    segments: list[str] = []
    messages = record.get("messages") or record.get("conversations")
    if isinstance(messages, list):
        for msg in messages:
            if isinstance(msg, dict):
                content = msg.get("content") or msg.get("value") or ""
                if isinstance(content, str) and content.strip():
                    segments.append(content)
                elif isinstance(content, list):
                    for part in content:
                        if isinstance(part, dict) and isinstance(part.get("text"), str):
                            if part["text"].strip():
                                segments.append(part["text"])

    for key in (
        "prompt",
        "completion",
        "response",
        "instruction",
        "input",
        "output",
        "problem",
        "question",
        "solution",
        "answer",
        "document",
        "json_schema",
        "text",
    ):
        val = record.get(key)
        if isinstance(val, str) and val.strip():
            segments.append(val)

    return segments


def _extract_decoded_pair_segments(prompt_text: str, answer_text: str) -> list[str]:
    """Extract clean turn bodies plus prompt/answer spans from decoded chat token sequences."""
    segments: list[str] = []
    seen: set[str] = set()

    def _add(s: str) -> None:
        st = s.strip()
        if st and st not in seen:
            seen.add(st)
            segments.append(st)

    for raw in (prompt_text, answer_text):
        if "<|turn>" in raw:
            for m in _GEMMA_TURN_RE.finditer(raw):
                _add(_SPECIAL_TOKEN_RE.sub(" ", m.group(1)))
        cleaned = _SPECIAL_TOKEN_RE.sub(" ", raw)
        _add(cleaned)
    return segments


def decontaminate_records(
    records: Sequence[dict[str, Any]],
    index: DecontaminationIndex,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Filter an in-memory sequence of SFT dict records and return ``(clean, flagged, summary)``."""
    clean_recs: list[dict[str, Any]] = []
    flagged_recs: list[dict[str, Any]] = []
    by_benchmark: dict[str, int] = {}
    by_rule: dict[str, int] = {}

    for rec_i, rec in enumerate(records):
        match = index.check_record(rec)
        if match is None:
            clean_recs.append(rec)
        else:
            by_benchmark[match.benchmark] = by_benchmark.get(match.benchmark, 0) + 1
            by_rule[match.rule] = by_rule.get(match.rule, 0) + 1
            flagged_recs.append(
                {
                    "index": rec_i,
                    "match": match.to_dict(),
                    "record": rec,
                }
            )

    total = len(records)
    flagged = len(flagged_recs)
    summary: dict[str, Any] = {
        "total_records": total,
        "clean_records": len(clean_recs),
        "flagged_records": flagged,
        "contamination_rate": (float(flagged) / float(total)) if total > 0 else 0.0,
        "flagged_by_benchmark": by_benchmark,
        "flagged_by_rule": by_rule,
        "index_items": dict(index.item_counts),
        "loaded_benchmarks": list(index.loaded_benchmarks),
        "missing_benchmarks": list(index.missing_benchmarks),
        "ngram_size": index.ngram_size,
    }
    return clean_recs, flagged_recs, summary


def decontaminate_tokenized_pairs(
    pairs: Sequence[tuple[list[int], int]],
    index: DecontaminationIndex,
    decode_fn: Callable[[Sequence[int]], str],
) -> tuple[list[tuple[list[int], int]], list[dict[str, Any]], dict[str, Any]]:
    """Filter tokenized ``(token_ids, prompt_len)`` SFT pairs using ``decode_fn``."""
    clean_pairs: list[tuple[list[int], int]] = []
    flagged_entries: list[dict[str, Any]] = []
    by_benchmark: dict[str, int] = {}
    by_rule: dict[str, int] = {}

    for rec_i, (ids, p_len) in enumerate(pairs):
        prompt_text = decode_fn(ids[:p_len]) if p_len > 0 else ""
        answer_text = decode_fn(ids[p_len:]) if p_len < len(ids) else ""
        segs = _extract_decoded_pair_segments(prompt_text, answer_text)
        match = index.check_texts(segs) if segs else None
        if match is None:
            clean_pairs.append((ids, p_len))
        else:
            by_benchmark[match.benchmark] = by_benchmark.get(match.benchmark, 0) + 1
            by_rule[match.rule] = by_rule.get(match.rule, 0) + 1
            flagged_entries.append(
                {
                    "index": rec_i,
                    "match": match.to_dict(),
                }
            )

    total = len(pairs)
    flagged = len(flagged_entries)
    summary: dict[str, Any] = {
        "total_records": total,
        "clean_records": len(clean_pairs),
        "flagged_records": flagged,
        "dropped_records": flagged,
        "contamination_rate": (float(flagged) / float(total)) if total > 0 else 0.0,
        "flagged_by_benchmark": by_benchmark,
        "flagged_by_rule": by_rule,
        "index_items": dict(index.item_counts),
        "loaded_benchmarks": list(index.loaded_benchmarks),
        "missing_benchmarks": list(index.missing_benchmarks),
        "ngram_size": index.ngram_size,
    }
    return clean_pairs, flagged_entries, summary


def decontaminate_jsonl(
    input_path: Path | str,
    index: DecontaminationIndex,
    *,
    out_clean: Path | str | None = None,
    out_flagged: Path | str | None = None,
) -> dict[str, Any]:
    """Filter a candidate SFT JSONL file and return structured contamination statistics."""
    in_p = Path(input_path)
    total = 0
    clean = 0
    flagged = 0
    by_benchmark: dict[str, int] = {}
    by_rule: dict[str, int] = {}

    with contextlib.ExitStack() as stack:
        clean_fh = None
        if out_clean is not None:
            out_clean_p = Path(out_clean)
            out_clean_p.parent.mkdir(parents=True, exist_ok=True)
            clean_fh = stack.enter_context(out_clean_p.open("w", encoding="utf-8"))
        flagged_fh = None
        if out_flagged is not None:
            out_flagged_p = Path(out_flagged)
            out_flagged_p.parent.mkdir(parents=True, exist_ok=True)
            flagged_fh = stack.enter_context(out_flagged_p.open("w", encoding="utf-8"))

        with in_p.open("r", encoding="utf-8") as fh:
            for line_no, raw in enumerate(fh):
                line = raw.strip()
                if not line:
                    continue
                total += 1
                rec = json.loads(line)
                match = index.check_record(rec)
                if match is None:
                    clean += 1
                    if clean_fh is not None:
                        clean_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                else:
                    flagged += 1
                    by_benchmark[match.benchmark] = (
                        by_benchmark.get(match.benchmark, 0) + 1
                    )
                    by_rule[match.rule] = by_rule.get(match.rule, 0) + 1
                    if flagged_fh is not None:
                        audit = {
                            "line_no": line_no,
                            "match": match.to_dict(),
                            "record": rec,
                        }
                        flagged_fh.write(json.dumps(audit, ensure_ascii=False) + "\n")

    return {
        "input_path": str(in_p),
        "total_records": total,
        "clean_records": clean,
        "flagged_records": flagged,
        "contamination_rate": (float(flagged) / float(total)) if total > 0 else 0.0,
        "flagged_by_benchmark": by_benchmark,
        "flagged_by_rule": by_rule,
        "index_items": dict(index.item_counts),
        "loaded_benchmarks": list(index.loaded_benchmarks),
        "missing_benchmarks": list(index.missing_benchmarks),
        "ngram_size": index.ngram_size,
    }


# ---------------------------------------------------------------------------
# Tokenizer-ID-Exact 13-Token HF Parquet Screening & Split-Use Ledger (fs-n6wy)
# ---------------------------------------------------------------------------

VALID_SPLIT_ROLES: tuple[str, ...] = ("fit", "select", "confirm", "control")
_SPLIT_LEDGER_SCHEMA_VERSION = 1


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _is_missing(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, Real) and not isinstance(val, (bool, Integral)):
        try:
            return math.isnan(float(val))
        except (TypeError, ValueError, OverflowError):
            return False
    return False


def _as_int_token_tuple(token_ids: Sequence[int]) -> tuple[int, ...]:
    if isinstance(token_ids, (str, bytes, bytearray, memoryview, Mapping)):
        raise TypeError(
            f"token_ids must be a sequence of ints, not {type(token_ids).__name__}"
        )
    if hasattr(token_ids, "tolist") and hasattr(token_ids, "ndim"):
        if int(token_ids.ndim) != 1:
            raise ValueError(f"token_ids must be 1D, got ndim={token_ids.ndim}")
        token_ids = token_ids.tolist()
    if not isinstance(token_ids, SequenceABC):
        raise TypeError(
            f"token_ids must be a sequence of ints, not {type(token_ids).__name__}"
        )
    out: list[int] = []
    for idx, tok in enumerate(token_ids):
        if isinstance(tok, bool) or not isinstance(tok, Integral):
            raise TypeError(
                f"token_ids[{idx}] must be an integer (not bool), got {type(tok).__name__}"
            )
        out.append(int(tok))
    return tuple(out)


def _validate_str_sequence(
    value: Any,
    *,
    field_name: str,
    allow_empty: bool,
) -> tuple[str, ...]:
    if isinstance(value, (str, bytes, bytearray, memoryview)):
        raise TypeError(
            f"{field_name} must be a sequence of strings, not {type(value).__name__}"
        )
    if not isinstance(value, SequenceABC):
        raise TypeError(
            f"{field_name} must be a sequence of strings, not {type(value).__name__}"
        )
    out: list[str] = []
    for idx, item in enumerate(value):
        if not isinstance(item, str):
            raise TypeError(
                f"{field_name}[{idx}] must be a str, got {type(item).__name__}"
            )
        stripped = item.strip()
        if not stripped:
            raise ValueError(f"{field_name}[{idx}] must be a non-empty string")
        out.append(stripped)
    if not allow_empty and not out:
        raise ValueError(f"{field_name} must be a non-empty sequence of strings")
    return tuple(out)


@dataclass
class TokenIdDecontaminationIndex:
    """In-memory tokenizer-ID-exact contiguous n-gram decontamination index."""

    ngram_size: int = DEFAULT_NGRAM_SIZE
    ngram_map: dict[tuple[int, ...], tuple[str, str]] = field(default_factory=dict)
    item_counts: dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if isinstance(self.ngram_size, bool) or not isinstance(self.ngram_size, Integral):
            raise TypeError(
                f"ngram_size must be a positive int, got {type(self.ngram_size).__name__}"
            )
        self.ngram_size = int(self.ngram_size)
        if self.ngram_size <= 0:
            raise ValueError(f"ngram_size must be positive, got {self.ngram_size}")

    @property
    def total_items(self) -> int:
        return sum(self.item_counts.values())

    def add_token_ids(self, source: str, item_id: str, token_ids: Sequence[int]) -> None:
        """Index all contiguous ``ngram_size`` token-ID tuples from ``token_ids``."""
        if not isinstance(source, str) or not source.strip():
            raise ValueError("source must be a non-empty string")
        if not isinstance(item_id, str) or not item_id.strip():
            raise ValueError("item_id must be a non-empty string")
        toks = _as_int_token_tuple(token_ids)
        if not toks:
            return
        src = source.strip()
        iid = item_id.strip()
        self.item_counts[src] = self.item_counts.get(src, 0) + 1
        n = self.ngram_size
        if len(toks) < n:
            return
        ref = (src, iid)
        for i in range(len(toks) - n + 1):
            self.ngram_map.setdefault(toks[i : i + n], ref)

    def check_token_ids(self, token_ids: Sequence[int]) -> ContaminationMatch | None:
        """Return first contiguous ``ngram_size`` token-ID overlap, or ``None`` if clean."""
        toks = _as_int_token_tuple(token_ids)
        n = self.ngram_size
        if len(toks) < n:
            return None
        rule = f"token_id_ngram_{n}"
        for i in range(len(toks) - n + 1):
            ng = toks[i : i + n]
            hit = self.ngram_map.get(ng)
            if hit is not None:
                return ContaminationMatch(
                    rule=rule,
                    benchmark=hit[0],
                    item_id=hit[1],
                    snippet=" ".join(str(x) for x in ng),
                )
        return None


def screen_parquet_input_fields(
    parquet_paths: Sequence[str | Path],
    *,
    input_columns: Sequence[str],
    encode_fn: Callable[[str], Sequence[int]],
    prior_index: TokenIdDecontaminationIndex | None = None,
    ngram_size: int = DEFAULT_NGRAM_SIZE,
    min_tokens: int = DEFAULT_NGRAM_SIZE,
    check_self_overlap: bool = True,
    id_column: str | None = None,
    family_column: str | None = None,
) -> dict[str, Any]:
    """Screen Parquet shards using strictly requested input columns (zero label/outcome reads).

    Inspects ``pq.read_schema(pf).names`` first and passes only the intersection with
    ``input_columns`` (plus optional ``id_column`` and ``family_column``) to
    ``pq.read_table(..., columns=...)``. Performs prior tokenizer-ID n-gram checks,
    minimum-token filtering, exact input-field deduplication, and optional self-overlap
    filtering without mutating ``prior_index``.
    """
    if isinstance(parquet_paths, (str, bytes, bytearray, memoryview)) or not isinstance(
        parquet_paths, SequenceABC
    ):
        raise TypeError(
            f"parquet_paths must be a sequence of paths, not {type(parquet_paths).__name__}"
        )
    req_inputs = list(
        dict.fromkeys(
            _validate_str_sequence(
                input_columns, field_name="input_columns", allow_empty=False
            )
        )
    )
    if isinstance(ngram_size, bool) or not isinstance(ngram_size, Integral):
        raise TypeError(
            f"ngram_size must be a positive int, got {type(ngram_size).__name__}"
        )
    ngram_n = int(ngram_size)
    if ngram_n <= 0:
        raise ValueError(f"ngram_size must be positive, got {ngram_n}")
    if isinstance(min_tokens, bool) or not isinstance(min_tokens, Integral):
        raise TypeError(
            f"min_tokens must be a non-negative int, got {type(min_tokens).__name__}"
        )
    min_tok_n = int(min_tokens)
    if min_tok_n < 0:
        raise ValueError(f"min_tokens must be non-negative, got {min_tok_n}")
    if id_column is not None and (not isinstance(id_column, str) or not id_column.strip()):
        raise ValueError("id_column must be a non-empty string or None")
    if family_column is not None and (
        not isinstance(family_column, str) or not family_column.strip()
    ):
        raise ValueError("family_column must be a non-empty string or None")
    if prior_index is not None and prior_index.ngram_size != ngram_n:
        raise ValueError(
            f"prior_index.ngram_size ({prior_index.ngram_size}) != ngram_size ({ngram_n})"
        )

    id_col = id_column.strip() if id_column is not None else None
    fam_col = family_column.strip() if family_column is not None else None

    total_rows = 0
    dropped_prior = 0
    dropped_self = 0
    dropped_short = 0
    dropped_exact = 0
    kept: list[dict[str, Any]] = []
    flagged: list[dict[str, Any]] = []
    seen_exact: set[tuple[tuple[str, str], ...]] = set()
    kept_families: set[str] = set()
    self_index = TokenIdDecontaminationIndex(ngram_size=ngram_n) if check_self_overlap else None

    if parquet_paths:
        import pyarrow.parquet as pq
    else:
        pq = None

    for file_idx, raw_path in enumerate(parquet_paths):
        pf = Path(raw_path)
        schema_set = set(pq.read_schema(pf).names)
        present_inputs = [col for col in req_inputs if col in schema_set]
        if not present_inputs:
            continue
        cols_to_read = list(present_inputs)
        if id_col is not None and id_col in schema_set and id_col not in cols_to_read:
            cols_to_read.append(id_col)
        if fam_col is not None and fam_col in schema_set and fam_col not in cols_to_read:
            cols_to_read.append(fam_col)

        table = pq.read_table(pf, columns=cols_to_read)
        col_lists: dict[str, list[Any]] = {
            col: table[col].to_pylist() for col in cols_to_read
        }
        n_rows = table.num_rows
        source_label = pf.name
        default_family = pf.stem
        id_vals = col_lists[id_col] if (id_col is not None and id_col in col_lists) else None
        fam_vals = col_lists[fam_col] if (fam_col is not None and fam_col in col_lists) else None

        for row_i in range(n_rows):
            total_rows += 1
            raw_inputs: dict[str, Any] = {}
            for col in present_inputs:
                val = col_lists[col][row_i]
                raw_inputs[col] = None if _is_missing(val) else val

            id_raw = id_vals[row_i] if id_vals is not None else None
            if not _is_missing(id_raw) and str(id_raw).strip():
                item_id = str(id_raw).strip()
            else:
                item_id = f"{default_family}:{file_idx}:{row_i}"

            fam_raw = fam_vals[row_i] if fam_vals is not None else None
            if not _is_missing(fam_raw) and str(fam_raw).strip():
                family = str(fam_raw).strip()
            else:
                family = default_family

            parts: list[str] = []
            exact_key_parts: list[tuple[str, str]] = []
            for col in req_inputs:
                val = raw_inputs.get(col)
                if _is_missing(val):
                    exact_key_parts.append((col, ""))
                else:
                    text_val = str(val)
                    stripped_val = text_val.strip()
                    exact_key_parts.append((col, stripped_val))
                    if stripped_val:
                        parts.append(text_val)
            exact_key = tuple(exact_key_parts)
            joined = "\n".join(parts)
            toks = _as_int_token_tuple(encode_fn(joined)) if joined else ()

            def _record_flag(reason: str, match: ContaminationMatch | None = None) -> None:
                flagged.append(
                    {
                        "id": item_id,
                        "family": family,
                        "source": source_label,
                        "file_index": file_idx,
                        "row_index": row_i,
                        "num_tokens": len(toks),
                        "reason": reason,
                        "match": match.to_dict() if match is not None else None,
                    }
                )

            if prior_index is not None:
                prior_hit = prior_index.check_token_ids(toks)
                if prior_hit is not None:
                    dropped_prior += 1
                    _record_flag("prior_overlap", prior_hit)
                    continue

            if len(toks) < min_tok_n:
                dropped_short += 1
                _record_flag("short")
                continue

            if exact_key in seen_exact:
                dropped_exact += 1
                _record_flag("exact_duplicate")
                continue

            if self_index is not None:
                self_hit = self_index.check_token_ids(toks)
                if self_hit is not None:
                    dropped_self += 1
                    _record_flag("self_overlap", self_hit)
                    continue

            seen_exact.add(exact_key)
            if self_index is not None:
                self_index.add_token_ids(family, item_id, toks)
            kept_families.add(family)
            kept.append(
                {
                    "id": item_id,
                    "family": family,
                    "source": source_label,
                    "file_index": file_idx,
                    "row_index": row_i,
                    "num_tokens": len(toks),
                    "inputs": raw_inputs,
                }
            )

    return {
        "total_rows": total_rows,
        "kept_rows": len(kept),
        "dropped_prior": dropped_prior,
        "dropped_self": dropped_self,
        "dropped_short": dropped_short,
        "dropped_exact": dropped_exact,
        "kept": kept,
        "flagged": flagged,
        "distinct_families": len(kept_families),
        "ngram_size": ngram_n,
    }


@dataclass(frozen=True)
class SplitUseEntry:
    """Typed record in a persistent ``uses.json`` split-consumption ledger."""

    use_id: str
    role: str
    families: tuple[str, ...]
    template_ids: tuple[str, ...] = ()
    created_utc: str = field(default_factory=_utc_now_iso)
    n_total: int = 0
    rate_lower: float | None = None
    fit: bool = False
    note: str = ""
    sha256: str | None = None

    def to_dict(self) -> dict[str, Any]:
        fams = _validate_str_sequence(
            self.families, field_name="families", allow_empty=False
        )
        tids = _validate_str_sequence(
            self.template_ids, field_name="template_ids", allow_empty=True
        )
        return {
            "use_id": self.use_id,
            "role": self.role,
            "families": list(fams),
            "template_ids": list(tids),
            "created_utc": self.created_utc,
            "n_total": self.n_total,
            "rate_lower": self.rate_lower,
            "fit": self.fit,
            "note": self.note,
            "sha256": self.sha256,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "SplitUseEntry":
        if not isinstance(raw, Mapping):
            raise TypeError(
                f"SplitUseEntry payload must be a mapping, got {type(raw).__name__}"
            )
        for req_key in ("use_id", "role", "families"):
            if req_key not in raw:
                raise ValueError(f"SplitUseEntry payload missing required key {req_key!r}")
        fams = _validate_str_sequence(
            raw["families"], field_name="families", allow_empty=False
        )
        tids = _validate_str_sequence(
            raw.get("template_ids", ()), field_name="template_ids", allow_empty=True
        )
        created_utc = raw.get("created_utc", "")
        if not isinstance(created_utc, str):
            raise TypeError(
                f"created_utc must be a str, got {type(created_utc).__name__}"
            )
        note = raw.get("note", "")
        if not isinstance(note, str):
            raise TypeError(f"note must be a str, got {type(note).__name__}")
        sha256 = raw.get("sha256")
        if sha256 is not None and not isinstance(sha256, str):
            raise TypeError(f"sha256 must be a str or None, got {type(sha256).__name__}")
        return cls(
            use_id=raw["use_id"],
            role=raw["role"],
            families=fams,
            template_ids=tids,
            created_utc=created_utc,
            n_total=raw.get("n_total", 0),
            rate_lower=raw.get("rate_lower"),
            fit=raw.get("fit", False),
            note=note,
            sha256=sha256,
        )


class SplitUseLedger:
    """Append-only typed ``uses.json`` ledger guarding fit/select/confirm split hygiene.

    Enforces:
      - ``rate_lower`` presence, finiteness, ``[0, 1]`` bounds, and ``>= min_rate_lower``
        whenever ``entry.fit`` is ``True``.
      - Rejection of bare ``str``/``bytes``/``bytearray`` for ``families`` and ``template_ids``.
      - Unique ``use_id`` values.
      - Strict isolation of ``confirm`` families (and templates unless
        ``allow_repeat_templates=True``) from all prior and subsequent entries.
    """

    def __init__(self, entries: Sequence[SplitUseEntry] = ()) -> None:
        if isinstance(entries, (str, bytes, bytearray, memoryview)) or not isinstance(
            entries, SequenceABC
        ):
            raise TypeError(
                f"entries must be a sequence of SplitUseEntry, not {type(entries).__name__}"
            )
        self._entries: list[SplitUseEntry] = []
        self._by_id: dict[str, SplitUseEntry] = {}
        self._family_roles: dict[str, set[str]] = {}
        self._template_roles: dict[str, set[str]] = {}
        for entry in entries:
            self.record(entry)

    @property
    def entries(self) -> tuple[SplitUseEntry, ...]:
        return tuple(self._entries)

    def __len__(self) -> int:
        return len(self._entries)

    def record(
        self,
        entry: SplitUseEntry,
        *,
        min_rate_lower: float = 0.0,
        allow_repeat_templates: bool = False,
    ) -> None:
        """Validate and append ``entry`` without mutating ledger state on failure."""
        if not isinstance(entry, SplitUseEntry):
            raise TypeError(
                f"entry must be a SplitUseEntry, got {type(entry).__name__}"
            )
        if not isinstance(entry.use_id, str):
            raise TypeError(
                f"use_id must be a str, got {type(entry.use_id).__name__}"
            )
        use_id = entry.use_id.strip()
        if not use_id:
            raise ValueError("use_id must be a non-empty string")
        if use_id in self._by_id:
            raise ValueError(f"Duplicate use_id {use_id!r} in SplitUseLedger")

        if not isinstance(entry.role, str) or entry.role not in VALID_SPLIT_ROLES:
            raise ValueError(
                f"Invalid split role {entry.role!r}; expected one of {VALID_SPLIT_ROLES}"
            )
        role = entry.role

        families = _validate_str_sequence(
            entry.families, field_name="families", allow_empty=False
        )
        template_ids = _validate_str_sequence(
            entry.template_ids, field_name="template_ids", allow_empty=True
        )

        if not isinstance(entry.created_utc, str):
            raise TypeError(
                f"created_utc must be a str, got {type(entry.created_utc).__name__}"
            )
        if isinstance(entry.n_total, bool) or not isinstance(entry.n_total, Integral):
            raise TypeError(
                f"n_total must be a non-negative int, got {type(entry.n_total).__name__}"
            )
        n_total = int(entry.n_total)
        if n_total < 0:
            raise ValueError(f"n_total must be non-negative, got {n_total}")
        if not isinstance(entry.fit, bool):
            raise TypeError(f"fit must be a bool, got {type(entry.fit).__name__}")
        if not isinstance(entry.note, str):
            raise TypeError(f"note must be a str, got {type(entry.note).__name__}")
        if entry.sha256 is not None and not isinstance(entry.sha256, str):
            raise TypeError(
                f"sha256 must be a str or None, got {type(entry.sha256).__name__}"
            )

        if isinstance(min_rate_lower, bool) or not isinstance(min_rate_lower, Real):
            raise ValueError(
                f"min_rate_lower must be a finite float in [0.0, 1.0], got {min_rate_lower!r}"
            )
        min_rl = float(min_rate_lower)
        if not math.isfinite(min_rl) or min_rl < 0.0 or min_rl > 1.0:
            raise ValueError(
                f"min_rate_lower must be finite and in [0.0, 1.0], got {min_rate_lower!r}"
            )

        rate_lower: float | None
        if entry.rate_lower is None:
            if entry.fit:
                raise ValueError(
                    f"rate_lower is required when fit=True (use_id={use_id!r})"
                )
            rate_lower = None
        else:
            if isinstance(entry.rate_lower, bool) or not isinstance(entry.rate_lower, Real):
                raise ValueError(
                    f"rate_lower must be a finite float in [0.0, 1.0], got {entry.rate_lower!r}"
                )
            rate_lower = float(entry.rate_lower)
            if not math.isfinite(rate_lower) or rate_lower < 0.0 or rate_lower > 1.0:
                raise ValueError(
                    f"rate_lower must be finite and in [0.0, 1.0], got {entry.rate_lower!r}"
                )
            if entry.fit and rate_lower < min_rl:
                raise ValueError(
                    f"rate_lower={rate_lower!r} < min_rate_lower={min_rl!r} "
                    f"for fit=True entry {use_id!r}"
                )

        if role == "confirm":
            used_fams = sorted({f for f in families if f in self._family_roles})
            if used_fams:
                raise ValueError(
                    f"Confirmation contamination for {use_id!r}: family/families already used: "
                    f"{used_fams}"
                )
            if not allow_repeat_templates:
                used_tids = sorted({t for t in template_ids if t in self._template_roles})
                if used_tids:
                    raise ValueError(
                        f"Confirmation contamination for {use_id!r}: template_id(s) already used: "
                        f"{used_tids}"
                    )
        else:
            sealed_fams = sorted(
                {f for f in families if "confirm" in self._family_roles.get(f, ())}
            )
            if sealed_fams:
                raise ValueError(
                    f"Cannot reuse sealed confirm family/families in role={role!r} "
                    f"({use_id!r}): {sealed_fams}"
                )
            if not allow_repeat_templates:
                sealed_tids = sorted(
                    {t for t in template_ids if "confirm" in self._template_roles.get(t, ())}
                )
                if sealed_tids:
                    raise ValueError(
                        f"Cannot reuse sealed confirm template_id(s) in role={role!r} "
                        f"({use_id!r}): {sealed_tids}"
                    )

        normalized = SplitUseEntry(
            use_id=use_id,
            role=role,
            families=families,
            template_ids=template_ids,
            created_utc=entry.created_utc,
            n_total=n_total,
            rate_lower=rate_lower,
            fit=entry.fit,
            note=entry.note,
            sha256=entry.sha256,
        )
        self._entries.append(normalized)
        self._by_id[use_id] = normalized
        for fam in families:
            self._family_roles.setdefault(fam, set()).add(role)
        for tid in template_ids:
            self._template_roles.setdefault(tid, set()).add(role)

    def unseal(
        self,
        families: Sequence[str],
        *,
        use_id: str,
        role: str = "confirm",
        template_ids: Sequence[str] = (),
        note: str = "",
    ) -> SplitUseEntry:
        """Unseal fresh families/templates after verifying zero prior ledger use."""
        if not isinstance(role, str) or role not in VALID_SPLIT_ROLES:
            raise ValueError(
                f"Invalid split role {role!r}; expected one of {VALID_SPLIT_ROLES}"
            )
        fams = _validate_str_sequence(
            families, field_name="families", allow_empty=False
        )
        tids = _validate_str_sequence(
            template_ids, field_name="template_ids", allow_empty=True
        )
        used_fams = sorted({f for f in fams if f in self._family_roles})
        if used_fams:
            raise ValueError(
                f"Cannot unseal already-used family/families for {use_id!r}: {used_fams}"
            )
        used_tids = sorted({t for t in tids if t in self._template_roles})
        if used_tids:
            raise ValueError(
                f"Cannot unseal already-used template_id(s) for {use_id!r}: {used_tids}"
            )
        entry = SplitUseEntry(
            use_id=use_id,
            role=role,
            families=fams,
            template_ids=tids,
            created_utc=_utc_now_iso(),
            note=note,
        )
        self.record(entry, allow_repeat_templates=False)
        return self._entries[-1]

    def count_independent_families(self, role: str | None = None) -> int:
        """Count distinct ``(source_family, template_id)`` clusters without inflating repeats.

        Entries with empty ``template_ids`` map each family to ``(family, "")``.
        When ``len(families) == len(template_ids)``, entries are paired element-wise via
        ``zip``. Otherwise, unambiguous singleton broadcasts are allowed when
        ``len(set(template_ids)) == 1`` or ``len(set(families)) == 1``; unequal lengths
        with multiple distinct families and multiple distinct templates raise
        ``ValueError`` rather than forming a Cartesian product.
        """
        if role is not None and (not isinstance(role, str) or role not in VALID_SPLIT_ROLES):
            raise ValueError(
                f"Invalid split role {role!r}; expected one of {VALID_SPLIT_ROLES} or None"
            )
        clusters: set[tuple[str, str]] = set()
        for entry in self._entries:
            if role is not None and entry.role != role:
                continue
            if not entry.template_ids:
                for fam in entry.families:
                    clusters.add((fam, ""))
            elif len(entry.families) == len(entry.template_ids):
                for fam, tid in zip(entry.families, entry.template_ids):
                    clusters.add((fam, tid))
            else:
                uniq_fams = set(entry.families)
                uniq_tids = set(entry.template_ids)
                if len(uniq_tids) == 1:
                    only_tid = next(iter(uniq_tids))
                    for fam in uniq_fams:
                        clusters.add((fam, only_tid))
                elif len(uniq_fams) == 1:
                    only_fam = next(iter(uniq_fams))
                    for tid in uniq_tids:
                        clusters.add((only_fam, tid))
                else:
                    raise ValueError(
                        f"Ambiguous family/template pairing in entry {entry.use_id!r}: "
                        f"{len(entry.families)} families ({len(uniq_fams)} distinct) vs "
                        f"{len(entry.template_ids)} template_ids ({len(uniq_tids)} distinct); "
                        "pass equal-length paired sequences or a single shared family/template."
                    )
        return len(clusters)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": _SPLIT_LEDGER_SCHEMA_VERSION,
            "entries": [entry.to_dict() for entry in self._entries],
        }

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        allow_repeat_templates: bool = True,
    ) -> "SplitUseLedger":
        """Load and validate a typed ``uses.json`` ledger from disk.

        Requires an explicit integer ``schema_version == 1`` and re-validates every entry
        via :meth:`record` (enforcing ``rate_lower``, bare-``str``/``bytes`` rejection,
        unique ``use_id``, and cross-role ``confirm`` family isolation). Defaults to
        ``allow_repeat_templates=True`` so valid ledgers saved after
        ``record(..., allow_repeat_templates=True)`` round-trip cleanly; pass
        ``allow_repeat_templates=False`` to enforce strict template uniqueness on reload.
        """
        if not isinstance(allow_repeat_templates, bool):
            raise TypeError(
                f"allow_repeat_templates must be a bool, got {type(allow_repeat_templates).__name__}"
            )
        src = Path(path)
        raw = json.loads(src.read_text(encoding="utf-8"))
        if not isinstance(raw, Mapping):
            raise TypeError(
                f"SplitUseLedger file must contain a JSON object, got {type(raw).__name__}"
            )
        if "schema_version" not in raw:
            raise ValueError("SplitUseLedger file missing required key 'schema_version'")
        version = raw["schema_version"]
        if (
            isinstance(version, bool)
            or not isinstance(version, int)
            or version != _SPLIT_LEDGER_SCHEMA_VERSION
        ):
            raise ValueError(
                f"Unsupported SplitUseLedger schema_version={version!r}; "
                f"expected {_SPLIT_LEDGER_SCHEMA_VERSION}"
            )
        raw_entries = raw.get("entries")
        if not isinstance(raw_entries, list):
            raise TypeError(
                f"SplitUseLedger 'entries' must be a list, got {type(raw_entries).__name__}"
            )
        ledger = cls()
        for item in raw_entries:
            ledger.record(
                SplitUseEntry.from_dict(item),
                min_rate_lower=0.0,
                allow_repeat_templates=allow_repeat_templates,
            )
        return ledger

    def save_atomic(self, path: str | Path) -> Path:
        """Atomically persist the ledger via temp file + ``fsync`` + ``os.replace``."""
        dst = Path(path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.parent / f".{dst.name}.{uuid.uuid4().hex}.tmp"
        payload = json.dumps(self.to_dict(), indent=2, allow_nan=False) + "\n"
        try:
            with tmp.open("w", encoding="utf-8") as fp:
                fp.write(payload)
                fp.flush()
                os.fsync(fp.fileno())
            os.replace(tmp, dst)
        finally:
            if tmp.exists():
                try:
                    tmp.unlink(missing_ok=True)
                except OSError:
                    pass
        return dst


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Decontaminate candidate SFT JSONL against cached local outcome benchmarks."
    )
    ap.add_argument("--input", type=Path, required=True, help="Candidate SFT JSONL path.")
    ap.add_argument("--out-clean", type=Path, default=None, help="Output path for clean JSONL.")
    ap.add_argument(
        "--out-flagged",
        type=Path,
        default=None,
        help="Output path for contaminated audit JSONL.",
    )
    ap.add_argument("--report", type=Path, default=None, help="Output JSON report path.")
    ap.add_argument(
        "--benchmark-root",
        type=Path,
        default=DEFAULT_BENCHMARK_ROOT,
        help="Cached outcome-benchmarks root directory.",
    )
    ap.add_argument(
        "--benchmarks",
        type=str,
        default=None,
        help=(
            "Optional comma-separated subset of benchmarks to load "
            f"(default: all 6: {','.join(SUPPORTED_BENCHMARKS)})."
        ),
    )
    ap.add_argument(
        "--strict-missing",
        action="store_true",
        help="Fail with FileNotFoundError if any requested benchmark cache is missing.",
    )
    ap.add_argument(
        "--ngram-size",
        type=int,
        default=DEFAULT_NGRAM_SIZE,
        help="Word n-gram length for overlap detection (default: 13).",
    )
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    bm_list = (
        [b.strip() for b in args.benchmarks.split(",") if b.strip()]
        if args.benchmarks
        else None
    )
    index = DecontaminationIndex.from_cached_benchmarks(
        args.benchmark_root,
        benchmarks=bm_list,
        strict_missing=bool(args.strict_missing),
        ngram_size=args.ngram_size,
    )
    summary = decontaminate_jsonl(
        args.input,
        index,
        out_clean=args.out_clean,
        out_flagged=args.out_flagged,
    )
    payload = json.dumps(summary, indent=2)
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(payload + "\n", encoding="utf-8")
    print(payload)
    return 0


__all__ = [
    "BenchmarkRef",
    "ContaminationMatch",
    "DEFAULT_BENCHMARK_ROOT",
    "DEFAULT_MIN_EXACT_CHARS",
    "DEFAULT_NGRAM_SIZE",
    "DecontaminationIndex",
    "SUPPORTED_BENCHMARKS",
    "SplitUseEntry",
    "SplitUseLedger",
    "TokenIdDecontaminationIndex",
    "VALID_SPLIT_ROLES",
    "decontaminate_jsonl",
    "decontaminate_records",
    "decontaminate_tokenized_pairs",
    "extract_record_texts",
    "iter_word_ngrams",
    "main",
    "normalize_alnum",
    "normalize_text",
    "screen_parquet_input_fields",
    "word_tokens",
]


if __name__ == "__main__":
    sys.exit(main())
