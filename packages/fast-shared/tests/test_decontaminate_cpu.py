"""Pure-CPU unit & real-cache recall/throughput tests for `fast_shared.decontaminate`."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import time

import pytest

from fast_shared.decontaminate import (
    DEFAULT_BENCHMARK_ROOT,
    DEFAULT_MIN_EXACT_CHARS,
    DEFAULT_NGRAM_SIZE,
    SUPPORTED_BENCHMARKS,
    VALID_SPLIT_ROLES,
    DecontaminationIndex,
    SplitUseEntry,
    SplitUseLedger,
    TokenIdDecontaminationIndex,
    decontaminate_jsonl,
    decontaminate_records,
    decontaminate_tokenized_pairs,
    normalize_alnum,
    normalize_text,
    screen_parquet_input_fields,
    word_tokens,
)


def _has_full_local_cache() -> bool:
    return all((DEFAULT_BENCHMARK_ROOT / bm).is_dir() for bm in SUPPORTED_BENCHMARKS)


def test_missing_and_partial_cache_dirs_graceful_cpu(tmp_path: Path) -> None:
    """Missing cache dirs degrade gracefully by default and fail closed under `strict_missing=True`."""
    empty_root = tmp_path / "does_not_exist"
    idx_empty = DecontaminationIndex.from_cached_benchmarks(empty_root)
    assert idx_empty.loaded_benchmarks == []
    assert idx_empty.missing_benchmarks == list(SUPPORTED_BENCHMARKS)
    assert idx_empty.total_items == 0
    assert idx_empty.check_record({"prompt": "Completely clean text."}) is None

    with pytest.raises(FileNotFoundError, match="Missing cached benchmark"):
        DecontaminationIndex.from_cached_benchmarks(empty_root, strict_missing=True)

    with pytest.raises(ValueError, match="Unsupported benchmark"):
        DecontaminationIndex.from_cached_benchmarks(empty_root, benchmarks=["not_a_real_suite"])

    # Partial cache: empty math_500 must NOT count as loaded; populated math_500 & bfcl_v3 load cleanly
    empty_math_root = tmp_path / "empty_math"
    (empty_math_root / "math_500").mkdir(parents=True)
    (empty_math_root / "math_500" / "test.jsonl").write_text("\n", encoding="utf-8")
    idx_empty_math = DecontaminationIndex.from_cached_benchmarks(empty_math_root, benchmarks=["math_500"])
    assert idx_empty_math.loaded_benchmarks == []
    assert idx_empty_math.missing_benchmarks == ["math_500"]

    # Partial cache: only math_500 and bfcl_v3 exist on disk
    partial_root = tmp_path / "partial_cache"
    (partial_root / "math_500").mkdir(parents=True)
    (partial_root / "math_500" / "test.jsonl").write_text(
        json.dumps(
            {
                "unique_id": "m0",
                "problem": "Find the unique positive integer k such that k squared plus nineteen equals two hundred forty four.",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (partial_root / "bfcl_v3").mkdir(parents=True)
    (partial_root / "bfcl_v3" / "BFCL_v3_simple.json").write_text(
        json.dumps(
            {
                "id": "simple_0",
                "question": [
                    [
                        {
                            "role": "user",
                            "content": "Schedule a weekly standup meeting for the telemetry engineering group every Wednesday at nine.",
                        }
                    ]
                ],
                "function": [],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    idx_partial = DecontaminationIndex.from_cached_benchmarks(partial_root)
    assert idx_partial.loaded_benchmarks == ["math_500", "bfcl_v3"]
    assert idx_partial.missing_benchmarks == [
        "mmlu_redux_2",
        "liquidai_extraction",
        "jsonschemabench",
        "ifbench_test",
    ]
    assert idx_partial.item_counts == {"math_500": 1, "bfcl_v3": 1}

    m_math = idx_partial.check_record(
        {
            "prompt": "Find the unique positive integer k such that k squared plus nineteen equals two hundred forty four."
        }
    )
    assert m_math is not None and m_math.benchmark == "math_500" and m_math.rule == "exact_normalized"

    m_bfcl = idx_partial.check_record(
        {
            "messages": [
                {
                    "role": "user",
                    "content": "Wrapper prefix: Schedule a weekly standup meeting for the telemetry engineering group every Wednesday at nine. Thanks!",
                }
            ]
        }
    )
    assert m_bfcl is not None and m_bfcl.benchmark == "bfcl_v3" and m_bfcl.rule == "ngram_13"


def test_cross_benchmark_item_id_collision_and_tokenized_pairs_cpu() -> None:
    """Short-substring dedup keys on `(benchmark, item_id)` and `decontaminate_tokenized_pairs` strips Gemma turns."""
    idx = DecontaminationIndex()
    # Two different benchmarks sharing item_id="0" AND the same high-signal anchor trigram
    idx.add_item("math_500", "0", "Compute determinant alpha_beta_gamma_one matrix.")
    idx.add_item("mmlu_redux_2", "0", "Explain determinant alpha_beta_gamma_one theorem.")

    # Candidate contains ONLY the second item (same anchor trigram + same item_id="0"!)
    m = idx.check_texts(
        ["Prefix prompt text: Explain determinant alpha_beta_gamma_one theorem. Show steps."]
    )
    assert m is not None
    assert m.benchmark == "mmlu_redux_2"
    assert m.item_id == "0"
    assert m.rule == "exact_substring"

    # Tokenized pair filtering with Gemma-4 chat turn markers
    vocab = [
        "<|turn>user\nCompute determinant alpha_beta_gamma_one matrix.<turn|>\n<|turn>model\n",
        "The determinant is 42.<turn|>",
        "<|turn>user\nSummarize warehouse pallet weights across dock seven.<turn|>\n<|turn>model\n",
        "Total weight is 840 kg.<turn|>",
    ]
    pairs = [([0, 1], 1), ([2, 3], 1)]
    clean, flagged, summary = decontaminate_tokenized_pairs(
        pairs,
        idx,
        decode_fn=lambda ids: "".join(vocab[i] for i in ids),
    )
    assert len(clean) == 1 and clean[0] == ([2, 3], 1)
    assert len(flagged) == 1 and flagged[0]["index"] == 0
    assert flagged[0]["match"]["benchmark"] == "math_500"
    assert summary["dropped_records"] == 1
    assert summary["clean_records"] == 1

    # Gemma-4 special tokens (<turn|>, <|turn>, <|thought>, <thought|>) strip cleanly without leaving "turn"
    idx_tok = DecontaminationIndex()
    idx_tok.add_item("math_500", "t1", "The answer is forty two.")
    clean_t, flagged_t, _ = decontaminate_tokenized_pairs(
        [([0, 1], 1)],
        idx_tok,
        decode_fn=lambda ids: ["<|turn>user\nHello<turn|>\n<|turn>model\n", "<|thought>step<thought|>The answer is forty two.<turn|>"][ids[0]],
    )
    assert len(clean_t) == 0 and len(flagged_t) == 1
    assert flagged_t[0]["match"]["benchmark"] == "math_500"

    # Custom min_exact_chars is honored in both short-substring indexing and matching
    idx_small = DecontaminationIndex(min_exact_chars=12)
    idx_small.add_item("math_500", "s1", "find zeta value")
    assert idx_small.check_texts(["Please help: find zeta value right now."]) is not None

    idx_large = DecontaminationIndex(min_exact_chars=40)
    idx_large.add_item("math_500", "s2", "compute alpha beta gamma!")
    assert idx_large.check_texts(["Wrapper text: compute alpha beta gamma! Explain."]) is None


def test_decontaminate_jsonl_creates_parent_dirs_and_multilingual_unit_cpu(tmp_path: Path) -> None:
    """`decontaminate_jsonl` creates missing output parent dirs and catches non-ASCII leaks without digit FP."""
    idx = DecontaminationIndex()
    idx.add_item(
        "bfcl_v3",
        "ko_0",
        "최근 임진왜란에 대한 정보를 찾고 싶어요. 인터넷에서 '임진왜란'이라는 키워드로 검색해 주세요. 결과는 텍스트 형식으로, 최대 10개까지만 보여주세요.",
    )
    idx.add_item("bfcl_v3", "zh_0", "获取阿迪达斯的p4工单")
    idx.add_item("bfcl_v3", "ko_1", "perform 다용도실 통돌이 중지")
    idx.add_item("bfcl_v3", "ko_2", "hey do 거실 에어컨 실행")

    # Zero false positives on bare digits, short ASCII tokens, or unrelated CJK containing "10"
    for benign in ("10", "10.", "$10$", "P4", "perform", "hey do", "请给我写一首关于春天的诗，共10行。"):
        assert idx.check_record({"prompt": benign}) is None, f"Unexpected FP on {benign!r}"

    # Verbatim CJK/Korean items ARE caught
    assert idx.check_record({"prompt": "获取阿迪达斯的p4工单"}) is not None
    assert idx.check_record({"prompt": "perform 다용도실 통돌이 중지"}) is not None

    # decontaminate_jsonl creates nested parent directories cleanly
    in_p = tmp_path / "in.jsonl"
    in_p.write_text(
        json.dumps({"prompt": "10"}) + "\n" + json.dumps({"prompt": "获取阿迪达斯的p4工单"}) + "\n",
        encoding="utf-8",
    )
    nested_clean = tmp_path / "nested" / "a" / "clean.jsonl"
    nested_flag = tmp_path / "nested" / "b" / "flagged.jsonl"
    rep = decontaminate_jsonl(in_p, idx, out_clean=nested_clean, out_flagged=nested_flag)
    assert rep["clean_records"] == 1 and rep["flagged_records"] == 1
    assert nested_clean.is_file() and nested_flag.is_file()


@pytest.mark.skipif(
    not _has_full_local_cache(),
    reason="Local 6-benchmark outcome cache not populated under ~/.cache/fast-silicon/outcome-benchmarks",
)
def test_all_6_cached_benchmarks_recall_throughput_and_zero_fp_cpu(tmp_path: Path) -> None:
    """Verify all 6 cached benchmarks: 6200/6200 verbatim, 1835/1835 short embedded, <0.5s/1k clean, 0 FP."""
    import pyarrow as pa
    import pyarrow.ipc as ipc
    import pyarrow.parquet as pq

    index = DecontaminationIndex.from_cached_benchmarks(
        DEFAULT_BENCHMARK_ROOT, strict_missing=True
    )
    assert index.loaded_benchmarks == list(SUPPORTED_BENCHMARKS)
    assert index.missing_benchmarks == []
    assert index.item_counts["math_500"] == 500
    assert index.item_counts["mmlu_redux_2"] == 5700
    assert index.item_counts["liquidai_extraction"] >= 300
    assert index.item_counts["jsonschemabench"] >= 600
    assert index.item_counts["bfcl_v3"] >= 2000
    assert index.item_counts["ifbench_test"] >= 300

    # 1. Exact 6,200/6,200 verbatim self-recall on MATH-500 (500) + MMLU-Redux-2 (5,700)
    #    AND 1,835/1,835 short-question embedded recall!
    math_mmlu_items: list[tuple[str, str]] = []
    with (DEFAULT_BENCHMARK_ROOT / "math_500" / "test.jsonl").open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                math_mmlu_items.append(("math_500", str(json.loads(line)["problem"]).strip()))
    for af in sorted((DEFAULT_BENCHMARK_ROOT / "mmlu_redux_2").glob("*/data-*.arrow")):
        with pa.memory_map(str(af), "r") as src:
            tbl = ipc.open_stream(src).read_all()
        for q in tbl["question"].to_pylist():
            q_s = str(q or "").strip()
            if q_s:
                math_mmlu_items.append(("mmlu_redux_2", q_s))

    assert len(math_mmlu_items) == 6200

    verbatim_hits = 0
    short_embedded_total = 0
    short_embedded_hits = 0
    for _bm, text in math_mmlu_items:
        if index.check_record({"prompt": text}) is not None:
            verbatim_hits += 1
        norm = normalize_text(text)
        alnum = normalize_alnum(text)
        toks = word_tokens(text)
        is_indexed_short = (
            len(toks) < DEFAULT_NGRAM_SIZE
            and len(norm) >= DEFAULT_MIN_EXACT_CHARS
            and bool(toks)
            and ((len(toks) >= 3 and len(alnum) >= 16) or len(alnum) >= DEFAULT_MIN_EXACT_CHARS)
        )
        if is_indexed_short:
            short_embedded_total += 1
            wrapped = f"System instruction wrapper alpha: {text} Please explain your reasoning."
            if index.check_record({"messages": [{"role": "user", "content": wrapped}]}) is not None:
                short_embedded_hits += 1

    assert verbatim_hits == 6200, f"Expected 6200/6200 verbatim self-recall, got {verbatim_hits}/6200"
    assert short_embedded_total == 1835, f"Expected 1835 short-embedded items, got {short_embedded_total}"
    assert short_embedded_hits == 1835, (
        f"Expected 1835/1835 short-question embedded recall, got {short_embedded_hits}/1835"
    )

    # 2. Verify positive leak detection on ALL 6 benchmarks (including the 4 newly added suites)
    lq_tbl = pq.read_table(
        DEFAULT_BENCHMARK_ROOT / "liquidai_extraction" / "test_unseen.parquet", columns=["document"]
    )
    lq_doc0 = str(lq_tbl["document"][0].as_py())
    lq_slice = " ".join(lq_doc0.split()[:20])

    jsb_p = sorted((DEFAULT_BENCHMARK_ROOT / "jsonschemabench").glob("*/*.parquet"))[0]
    jsb_tbl = pq.read_table(jsb_p, columns=["json_schema"])
    jsb_s0 = str(jsb_tbl["json_schema"][0].as_py())

    bfcl_p = DEFAULT_BENCHMARK_ROOT / "bfcl_v3" / "BFCL_v3_simple.json"
    bfcl_r0 = json.loads(bfcl_p.read_text(encoding="utf-8").splitlines()[0])
    bfcl_q0 = bfcl_r0["question"][0][0]["content"]

    ifb_tbl = pq.read_table(
        DEFAULT_BENCHMARK_ROOT / "ifbench_test" / "data" / "train-00000-of-00001.parquet",
        columns=["prompt"],
    )
    ifb_p0 = str(ifb_tbl["prompt"][0].as_py())
    ifb_slice = " ".join(ifb_p0.split()[:20])

    probe_records = [
        {"prompt": math_mmlu_items[0][1]},
        {"prompt": math_mmlu_items[500][1]},
        {"prompt": f"Extract fields from this invoice:\n{lq_slice}\nReturn JSON."},
        {"json_schema": jsb_s0},
        {"messages": [{"role": "user", "content": bfcl_q0}]},
        {"instruction": f"User task: {ifb_slice} Be concise."},
        # Clean synthetic record
        {
            "messages": [
                {
                    "role": "user",
                    "content": "Compute the product of seventeen apples and twenty-three baskets in a fresh orchard inventory table.",
                },
                {"role": "assistant", "content": "17 * 23 = 391."},
            ]
        },
    ]

    in_jsonl = tmp_path / "cand_6bm.jsonl"
    clean_jsonl = tmp_path / "clean.jsonl"
    flagged_jsonl = tmp_path / "flagged.jsonl"
    in_jsonl.write_text("\n".join(json.dumps(r) for r in probe_records) + "\n", encoding="utf-8")

    rep = decontaminate_jsonl(in_jsonl, index, out_clean=clean_jsonl, out_flagged=flagged_jsonl)
    assert rep["total_records"] == 7
    assert rep["flagged_records"] == 6
    assert rep["clean_records"] == 1
    assert set(rep["flagged_by_benchmark"].keys()) == set(SUPPORTED_BENCHMARKS)

    clean_mem, flagged_mem, mem_rep = decontaminate_records(probe_records, index)
    assert len(clean_mem) == 1 and len(flagged_mem) == 6
    assert mem_rep["flagged_by_benchmark"] == rep["flagged_by_benchmark"]

    # 3. Regression test (P1 #1): zero false positives on bare digits / short ASCII / unrelated CJK
    for benign in (
        "10",
        "10.",
        "$10$",
        "P4",
        "perform",
        "hey do",
        "version",
        "请给我写一首关于春天的诗，共10行。",
    ):
        hit = index.check_record({"prompt": benign})
        assert hit is None, f"False positive on benign record {benign!r}: {hit}"
        hit_ans = index.check_record(
            {"messages": [{"role": "user", "content": "What is five plus five?"}, {"role": "assistant", "content": benign}]}
        )
        assert hit_ans is None, f"False positive on benign assistant answer {benign!r}: {hit_ans}"

    # 4. Regression test (P1 #1): ALL 300/300 multilingual liquidai_extraction 20-word excerpts detected
    #    (explicitly covering ext-06508 Arabic, ext-06509 Korean, ext-06511 Hindi, ext-06515 Chinese, ext-06517 Japanese)
    lq_full = pq.read_table(
        DEFAULT_BENCHMARK_ROOT / "liquidai_extraction" / "test_unseen.parquet",
        columns=["id", "language", "document"],
    )
    lq_ids = lq_full["id"].to_pylist()
    lq_langs = lq_full["language"].to_pylist()
    lq_docs = lq_full["document"].to_pylist()
    must_see_ids = {"ext-06508", "ext-06509", "ext-06511", "ext-06515", "ext-06517"}
    seen_must_ids: set[str] = set()
    missed_lq: list[tuple[str, str]] = []
    for iid, lang, doc in zip(lq_ids, lq_langs, lq_docs):
        excerpt = " ".join(str(doc).split()[:20])
        m = index.check_record({"prompt": f"Extract fields from document:\n{excerpt}\nReturn JSON."})
        if m is None:
            missed_lq.append((str(iid), str(lang)))
        elif str(iid) in must_see_ids:
            seen_must_ids.add(str(iid))
    assert seen_must_ids == must_see_ids, f"Missing required multilingual LiquidAI IDs: {must_see_ids - seen_must_ids}"
    assert len(missed_lq) == 0, f"Missed {len(missed_lq)}/300 multilingual liquidai_extraction excerpts: {missed_lq[:10]}"

    # 5. Clean 1,000-record throughput benchmark across ALL 6 benchmarks (< 0.5s, 0 false positives)
    clean_batch = [
        {
            "messages": [
                {
                    "role": "user",
                    "content": (
                        f"Inventory audit batch #{i}: count the wooden crates loaded onto "
                        f"cargo barge delta-{i % 37} across harbor pier {i % 19} before noon "
                        f"and summarize total pallet weight in kilograms."
                    ),
                },
                {
                    "role": "assistant",
                    "content": f"Total pallet weight for batch #{i} equals {120 + i * 7} kilograms.",
                },
            ]
        }
        for i in range(1000)
    ]
    t0 = time.perf_counter()
    clean_fp = sum(1 for rec in clean_batch if index.check_record(rec) is not None)
    elapsed_s = time.perf_counter() - t0
    assert clean_fp == 0, f"Unexpected false positives on 1,000 clean records: {clean_fp}"
    assert elapsed_s < 0.5, f"Too slow on 1,000 clean records: {elapsed_s:.3f}s >= 0.5s"


def test_token_id_decontamination_index_exact_ngram_cpu() -> None:
    """`TokenIdDecontaminationIndex` flags exact contiguous 13-token overlaps and ignores <=12."""
    np = pytest.importorskip("numpy")

    idx = TokenIdDecontaminationIndex()
    assert idx.ngram_size == 13
    ref_ids = list(range(100, 120))
    idx.add_token_ids("heldout_suite", "row_7", ref_ids)
    assert idx.total_items == 1

    # Exact 13-token slice matches with expected rule and provenance
    hit = idx.check_token_ids([1, 2, 3] + ref_ids[4:17] + [999])
    assert hit is not None
    assert hit.rule == "token_id_ngram_13"
    assert hit.benchmark == "heldout_suite"
    assert hit.item_id == "row_7"
    assert hit.snippet == " ".join(str(t) for t in ref_ids[4:17])

    # 1D numpy int64 array is accepted
    assert idx.check_token_ids(np.asarray(ref_ids[:13], dtype=np.int64)) is not None

    # 12-token overlap or single interrupted token in the middle stays clean
    assert idx.check_token_ids([1, 2, 3] + ref_ids[4:16] + [999]) is None
    gapped = list(ref_ids[4:10]) + [7777] + list(ref_ids[11:18])
    assert idx.check_token_ids(gapped) is None

    # Custom ngram_size
    idx5 = TokenIdDecontaminationIndex(ngram_size=5)
    idx5.add_token_ids("src", "i0", [10, 20, 30, 40, 50, 60])
    m5 = idx5.check_token_ids([20, 30, 40, 50, 60])
    assert m5 is not None and m5.rule == "token_id_ngram_5"
    assert idx5.check_token_ids([20, 30, 40, 50]) is None

    # Input validation
    with pytest.raises(ValueError):
        TokenIdDecontaminationIndex(ngram_size=0)
    with pytest.raises(TypeError):
        TokenIdDecontaminationIndex(ngram_size=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        idx.add_token_ids("src", "i1", "1234567890123")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        idx.check_token_ids(b"1234567890123")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        idx.check_token_ids([True] * 13)  # type: ignore[list-item]
    with pytest.raises(ValueError):
        idx.check_token_ids(np.zeros((2, 13), dtype=np.int64))


def test_screen_parquet_input_fields_zero_label_access_and_filters_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`screen_parquet_input_fields` reads only requested input columns and enforces all filters."""
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")

    def _tok(start: int, count: int) -> str:
        return " ".join(f"w{start + i}" for i in range(count))

    def _encode(text: str) -> list[int]:
        out: list[int] = []
        for piece in text.split():
            if piece.startswith("w") and piece[1:].isdigit():
                out.append(int(piece[1:]))
            else:
                out.append(abs(hash(piece)) % 100000 + 50000)
        return out

    prior = TokenIdDecontaminationIndex(ngram_size=13)
    prior.add_token_ids("eval_prior", "p0", list(range(1000, 1020)))
    prior_before = (prior.total_items, len(prior.ngram_map))

    p1 = tmp_path / "shard_a.parquet"
    pq.write_table(
        pa.table(
            {
                "id": ["k1", "prior_hit", "short_row", "exact_dup", "self_hit", "k2_12ov"],
                "family": ["fam_alpha", "fam_prior", "fam_short", "fam_dup", "fam_self", "fam_beta"],
                "prompt": [
                    _tok(1, 16),  # kept (fam_alpha)
                    "w50 w51 " + _tok(1003, 13) + " w52",  # dropped_prior (13-tok overlap)
                    _tok(200, 8),  # dropped_short
                    _tok(1, 16),  # dropped_exact (identical to k1)
                    "w900 w901 " + _tok(2, 13) + " w902",  # dropped_self (13-tok overlap with k1)
                    "w800 w801 " + _tok(2, 12) + " w802",  # kept (only 12-tok overlap, fam_beta)
                ],
                "label": ["FORBIDDEN"] * 6,
                "answer": ["FORBIDDEN"] * 6,
                "response": ["FORBIDDEN"] * 6,
                "outcome": [1] * 6,
            }
        ),
        p1,
    )

    p2 = tmp_path / "shard_b.parquet"
    pq.write_table(
        pa.table(
            {
                "id": ["k3_same_fam", "null_row"],
                "family": ["fam_alpha", "fam_null"],
                "prompt": [_tok(3000, 15), None],
                "context": ["w4000 w4001", None],
                "label": ["SECRET", "SECRET"],
            }
        ),
        p2,
    )

    p3 = tmp_path / "labels_only.parquet"
    pq.write_table(pa.table({"label": ["SECRET"], "outcome": [0]}), p3)

    seen_reads: list[tuple[str, list[str] | None]] = []
    orig_read_table = pq.read_table

    def _spy_read_table(source: object, *args: object, columns: list[str] | None = None, **kwargs: object) -> object:
        assert columns is not None, "pq.read_table must always specify explicit input columns"
        forbidden = {"label", "answer", "response", "outcome"}
        assert forbidden.isdisjoint(columns), f"Read forbidden columns: {columns}"
        seen_reads.append((Path(str(source)).name, list(columns)))
        return orig_read_table(source, *args, columns=columns, **kwargs)

    monkeypatch.setattr(pq, "read_table", _spy_read_table)

    res = screen_parquet_input_fields(
        [p1, p2, p3],
        input_columns=["prompt", "context", "nonexistent_col"],
        encode_fn=_encode,
        prior_index=prior,
        ngram_size=13,
        min_tokens=13,
        check_self_overlap=True,
        id_column="id",
        family_column="family",
    )

    # Prior index is never mutated; labels_only.parquet is never passed to read_table
    assert (prior.total_items, len(prior.ngram_map)) == prior_before
    assert seen_reads == [
        ("shard_a.parquet", ["prompt", "id", "family"]),
        ("shard_b.parquet", ["prompt", "context", "id", "family"]),
    ]
    assert res["ngram_size"] == 13
    assert res["total_rows"] == 8
    assert res["kept_rows"] == 3
    assert res["dropped_prior"] == 1
    assert res["dropped_short"] == 2
    assert res["dropped_exact"] == 1
    assert res["dropped_self"] == 1
    assert res["distinct_families"] == 2  # fam_alpha (2 kept rows) + fam_beta (1 kept row)
    assert [r["id"] for r in res["kept"]] == ["k1", "k2_12ov", "k3_same_fam"]
    assert len(res["flagged"]) == 5
    for row in res["kept"]:
        assert {"label", "answer", "response", "outcome"}.isdisjoint(row["inputs"].keys())

    # check_self_overlap=False allows self_hit while still dropping exact_dup & prior_hit
    res_noself = screen_parquet_input_fields(
        [p1],
        input_columns=["prompt"],
        encode_fn=_encode,
        prior_index=prior,
        check_self_overlap=False,
        id_column="id",
    )
    assert res_noself["dropped_self"] == 0
    assert res_noself["dropped_exact"] == 1
    assert res_noself["dropped_prior"] == 1
    assert res_noself["kept_rows"] == 3

    # Empty paths & validation checks
    empty_res = screen_parquet_input_fields([], input_columns=["prompt"], encode_fn=_encode)
    assert empty_res["total_rows"] == 0 and empty_res["kept_rows"] == 0
    with pytest.raises(ValueError, match="ngram_size"):
        screen_parquet_input_fields([], input_columns=["prompt"], encode_fn=_encode, prior_index=prior, ngram_size=7)
    with pytest.raises(TypeError):
        screen_parquet_input_fields(str(p1), input_columns=["prompt"], encode_fn=_encode)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        screen_parquet_input_fields([p1], input_columns="prompt", encode_fn=_encode)  # type: ignore[arg-type]


def test_split_use_ledger_bugs_isolation_and_roundtrip_cpu(tmp_path: Path) -> None:
    """`SplitUseLedger` enforces rate_lower, rejects bare str/bytes, isolates confirm, and round-trips."""
    assert VALID_SPLIT_ROLES == ("fit", "select", "confirm", "control")
    ledger = SplitUseLedger()

    # Bug-1: rate_lower validation when fit=True (never mutates ledger on failure)
    for bad_rl in (None, float("nan"), float("inf"), float("-inf"), -0.01, 1.01, True, "0.9"):
        with pytest.raises(ValueError):
            ledger.record(
                SplitUseEntry(use_id="bad_rl", role="fit", families=("f0",), fit=True, rate_lower=bad_rl)  # type: ignore[arg-type]
            )
    with pytest.raises(ValueError, match="min_rate_lower"):
        ledger.record(
            SplitUseEntry(use_id="low_rl", role="fit", families=("f0",), fit=True, rate_lower=0.49),
            min_rate_lower=0.50,
        )
    assert len(ledger) == 0

    # fit=False allows rate_lower=None or below min_rate_lower; fit=True at boundary passes
    ledger.record(
        SplitUseEntry(use_id="fit_nofit", role="fit", families=("fam_fit",), template_ids=("t_fit",), fit=False),
        min_rate_lower=0.90,
    )
    ledger.record(
        SplitUseEntry(
            use_id="fit_ok",
            role="fit",
            families=("fam_fit",),
            template_ids=("t_fit", "t_fit"),
            n_total=32,
            fit=True,
            rate_lower=0.75,
        ),
        min_rate_lower=0.75,
    )
    ledger.record(SplitUseEntry(use_id="sel_ok", role="select", families=("fam_fit", "fam_sel")))
    ledger.record(SplitUseEntry(use_id="ctrl_ok", role="control", families=("fam_ctrl",), template_ids=("t_ctrl",)))
    assert len(ledger) == 4

    # Bug-2: bare str / bytes / bytearray rejected on record() and unseal()
    for bad_seq in ("abc", b"abc", bytearray(b"abc")):
        with pytest.raises(TypeError):
            ledger.record(SplitUseEntry(use_id="b1", role="fit", families=bad_seq))  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            ledger.record(SplitUseEntry(use_id="b2", role="fit", families=("ok",), template_ids=bad_seq))  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            ledger.unseal(bad_seq, use_id="b3")  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            ledger.unseal(["fresh_x"], use_id="b4", template_ids=bad_seq)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ledger.record(SplitUseEntry(use_id="empty_f", role="fit", families=()))
    with pytest.raises(ValueError):
        ledger.record(SplitUseEntry(use_id="blank_f", role="fit", families=("  ",)))
    with pytest.raises(ValueError):
        ledger.record(SplitUseEntry(use_id="blank_t", role="fit", families=("ok",), template_ids=("",)))
    with pytest.raises(ValueError):
        ledger.unseal([], use_id="empty_u")

    # Duplicate use_id and invalid role rejected
    with pytest.raises(ValueError, match="Duplicate use_id"):
        ledger.record(SplitUseEntry(use_id="fit_ok", role="fit", families=("other",)))
    with pytest.raises(ValueError, match="Invalid split role"):
        ledger.record(SplitUseEntry(use_id="bad_role", role="test", families=("other",)))

    # Cross-role confirmation contamination rejected across prior fit/select/control
    for prior_fam in ("fam_fit", "fam_sel", "fam_ctrl"):
        with pytest.raises(ValueError, match="contamination"):
            ledger.record(SplitUseEntry(use_id="c_bad", role="confirm", families=(prior_fam,)))
        with pytest.raises(ValueError, match="contamination"):
            ledger.record(
                SplitUseEntry(use_id="c_bad_rt", role="confirm", families=(prior_fam,)),
                allow_repeat_templates=True,
            )
        with pytest.raises(ValueError, match="already-used"):
            ledger.unseal([prior_fam], use_id="u_bad")

    # Template collision rejected unless allow_repeat_templates=True
    with pytest.raises(ValueError, match="template_id"):
        ledger.record(SplitUseEntry(use_id="c_tmpl", role="confirm", families=("fam_c0",), template_ids=("t_fit",)))
    with pytest.raises(ValueError, match="template_id"):
        ledger.unseal(["fam_c0"], use_id="u_tmpl", template_ids=["t_ctrl"])
    ledger.record(
        SplitUseEntry(use_id="c_tmpl_ok", role="confirm", families=("fam_c0",), template_ids=("t_fit",)),
        allow_repeat_templates=True,
    )

    # unseal succeeds on completely fresh family + template and seals them against subsequent reuse
    sealed = ledger.unseal(["fam_c1", "fam_c2"], use_id="c_unseal", template_ids=["t_c1", "t_c2"], note="blind")
    assert sealed.role == "confirm"
    assert sealed.families == ("fam_c1", "fam_c2")
    assert sealed.created_utc.endswith("Z")

    for reuse_role in ("fit", "select", "confirm", "control"):
        with pytest.raises(ValueError):
            ledger.record(SplitUseEntry(use_id=f"reuse_{reuse_role}", role=reuse_role, families=("fam_c1",)))
    with pytest.raises(ValueError, match="template_id"):
        ledger.record(SplitUseEntry(use_id="reuse_t_fit", role="fit", families=("fam_new",), template_ids=("t_c1",)))
    assert len(ledger) == 6

    # count_independent_families does not inflate repeated templates or equal-length pairs
    assert ledger.count_independent_families(role="fit") == 1  # (fam_fit, t_fit) repeated 3x -> 1
    assert ledger.count_independent_families(role="confirm") == 3  # (fam_c0, t_fit), (fam_c1, t_c1), (fam_c2, t_c2)
    assert ledger.count_independent_families(role="select") == 2  # (fam_fit, ""), (fam_sel, "")
    assert ledger.count_independent_families() == 7  # + (fam_ctrl, t_ctrl)

    # Atomic save & reload round-trip (no leftover .tmp files)
    out_path = tmp_path / "nested" / "uses.json"
    saved = ledger.save_atomic(out_path)
    assert saved == out_path and out_path.is_file()
    assert [p.name for p in out_path.parent.iterdir()] == ["uses.json"]
    reloaded = SplitUseLedger.load(out_path)
    assert reloaded.entries == ledger.entries
    with pytest.raises(ValueError, match="template_id"):
        SplitUseLedger.load(out_path, allow_repeat_templates=False)
    with pytest.raises(TypeError, match="allow_repeat_templates"):
        SplitUseLedger.load(out_path, allow_repeat_templates=1)  # type: ignore[arg-type]

    # Tampered JSON rejected on load (including missing or float schema_version)
    for bad_payload, exc_type in (
        ({"entries": []}, ValueError),
        ({"schema_version": 1.0, "entries": []}, ValueError),
        ({"schema_version": "1", "entries": []}, ValueError),
        ({"schema_version": True, "entries": []}, ValueError),
        ({"schema_version": 99, "entries": []}, ValueError),
        ({"schema_version": 1, "entries": [{"use_id": "u1", "role": "fit", "families": "abc"}]}, TypeError),
        ({"schema_version": 1, "entries": [{"use_id": "u1", "role": "fit", "families": ["f1"], "fit": True}]}, ValueError),
        (
            {
                "schema_version": 1,
                "entries": [
                    {"use_id": "u1", "role": "fit", "families": ["f1"]},
                    {"use_id": "u2", "role": "confirm", "families": ["f1"]},
                ],
            },
            ValueError,
        ),
    ):
        bad_p = tmp_path / "bad_uses.json"
        bad_p.write_text(json.dumps(bad_payload), encoding="utf-8")
        with pytest.raises(exc_type):
            SplitUseLedger.load(bad_p)


def test_decontaminate_zero_mlx_and_lazy_pyarrow_import_cpu() -> None:
    """`decontaminate.py` is strictly zero-MLX and loads cleanly when `mlx` and `pyarrow` are absent."""
    mod_path = Path(__file__).resolve().parents[1] / "src" / "fast_shared" / "decontaminate.py"
    code = (
        "import importlib.util, sys; "
        f"spec = importlib.util.spec_from_file_location('_iso_decontam', {str(mod_path)!r}); "
        "iso = importlib.util.module_from_spec(spec); "
        "sys.modules['_iso_decontam'] = iso; "
        "spec.loader.exec_module(iso); "
        "assert 'mlx' not in sys.modules, 'standalone decontaminate imported mlx'; "
        "assert 'pyarrow' not in sys.modules, 'standalone decontaminate imported pyarrow'; "
        "import fast_shared.decontaminate as d; "
        "assert 'mlx' not in sys.modules, 'mlx imported eagerly via fast_shared.decontaminate'; "
        "assert 'SplitUseLedger' in d.__all__ and 'screen_parquet_input_fields' in d.__all__"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stderr={proc.stderr}"


def test_split_use_ledger_count_independent_broadcast_and_ambiguous_cpu() -> None:
    """`count_independent_families` allows 1xk and kx1 broadcasts and rejects 3x2 ambiguity."""
    l_1xk = SplitUseLedger([SplitUseEntry("u1", "fit", ("f1",), ("t1", "t2", "t3"))])
    assert l_1xk.count_independent_families() == 3

    l_1xk_dup = SplitUseLedger([SplitUseEntry("u1", "fit", ("f1", "f1"), ("t1", "t2", "t2", "t3"))])
    assert l_1xk_dup.count_independent_families() == 3

    l_kx1 = SplitUseLedger([SplitUseEntry("u1", "fit", ("f1", "f2", "f3"), ("t1",))])
    assert l_kx1.count_independent_families() == 3

    l_kx1_dup = SplitUseLedger([SplitUseEntry("u1", "fit", ("f1", "f2", "f2", "f3"), ("t1", "t1"))])
    assert l_kx1_dup.count_independent_families() == 3

    l_3x2 = SplitUseLedger([SplitUseEntry("u_amb", "fit", ("f1", "f2", "f3"), ("t1", "t2"))])
    with pytest.raises(ValueError, match="Ambiguous family/template pairing"):
        l_3x2.count_independent_families()
    # Role filter skipping the ambiguous entry still succeeds cleanly
    assert l_3x2.count_independent_families(role="confirm") == 0


def test_screen_parquet_nan_missing_and_heterogeneous_exact_dedup_cpu(tmp_path: Path) -> None:
    """`screen_parquet_input_fields` treats NaN as missing and canonicalizes absent optional columns."""
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")

    tok_16 = " ".join(f"w{i}" for i in range(1, 17))
    tok_16_b = " ".join(f"w{i}" for i in range(100, 116))

    def _encode(text: str) -> list[int]:
        return [int(p[1:]) if p.startswith("w") and p[1:].isdigit() else 99999 for p in text.split()]

    s_a = tmp_path / "hetero_a.parquet"
    pq.write_table(
        pa.table(
            {
                "id": pa.array([float("nan"), 42.0], type=pa.float64()),
                "family": pa.array([float("nan"), 7.0], type=pa.float64()),
                "prompt": [tok_16, tok_16_b],
                "opt_num": pa.array([float("nan"), 3.5], type=pa.float64()),
            }
        ),
        s_a,
    )

    s_b = tmp_path / "hetero_b.parquet"
    pq.write_table(
        pa.table(
            {
                "id": ["dup_absent_col"],
                "family": ["fam_b"],
                "prompt": [tok_16],
                # opt_num intentionally absent; must canonicalize identically to NaN/None in s_a
                "opt_str": [""],
            }
        ),
        s_b,
    )

    res = screen_parquet_input_fields(
        [s_a, s_b],
        input_columns=["prompt", "opt_num", "opt_str"],
        encode_fn=_encode,
        id_column="id",
        family_column="family",
    )
    assert res["total_rows"] == 3
    assert res["kept_rows"] == 2
    assert res["dropped_exact"] == 1
    assert res["flagged"][0]["id"] == "dup_absent_col"
    assert res["flagged"][0]["reason"] == "exact_duplicate"

    first = res["kept"][0]
    assert first["id"] == "hetero_a:0:0"
    assert first["family"] == "hetero_a"
    assert first["inputs"]["opt_num"] is None
    assert first["num_tokens"] == 16  # NaN not encoded as "nan" token

    # memoryview rejected for token_ids and ledger string sequences
    idx = TokenIdDecontaminationIndex(ngram_size=3)
    with pytest.raises(TypeError):
        idx.add_token_ids("s", "i", memoryview(b"\x01\x02\x03"))  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        idx.check_token_ids(memoryview(b"\x01\x02\x03"))  # type: ignore[arg-type]
    ledger = SplitUseLedger()
    with pytest.raises(TypeError):
        ledger.unseal(memoryview(b"abc"), use_id="mv")  # type: ignore[arg-type]
