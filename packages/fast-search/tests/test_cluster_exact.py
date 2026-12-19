"""EXACT cluster: Stage-0 exact pins, lexical ladder, priors, dedup (fs-3wbc), phrase search (fs-tlqa), context bookmarks (fs-3n29)."""

from __future__ import annotations

import itertools
import re

import numpy as np
import pytest

from fast_search.context_map import (
    ContextBudgetError,
    ContextMap,
    StaleContextError,
    subchunk_char_spans,
)
from fast_search.dedup import collapse_ranked, deduplicate
from fast_search.exact_stage0 import (
    ExactKeyIndex,
    apply_authority_prior,
    compact_exact_key,
    identifier_spans,
    lexical_ladder,
    normalize_exact_key,
    ordered_phrase_match,
    pin_ranked_row,
    prior_oversample_k,
)
from fast_search.hybrid import (
    ENGLISH_STOPWORDS,
    BM25Index,
    HybridRetrievalPipeline,
    HybridSearchHit,
    split_subchunk_spans,
    tokenize_lexical,
)
from fast_search.index import CompactRetrievalIndex

_WORDS = [
    "new", "newark", "york", "the", "in", "bank", "of", "america", "americas",
    "u", "s", "steel", "cat", "cats", "concatenate", "é",
]
_SEPS = [" ", "  ", ", ", ". ", "-", "\n", "_", "'", " (", ") "]


def _random_corpus(rng: np.random.Generator, n: int, max_len: int = 18) -> list[str]:
    docs = []
    for _ in range(n):
        length = int(rng.integers(0, max_len))
        parts = []
        for _ in range(length):
            word = str(rng.choice(_WORDS))
            parts.append(word.upper() if rng.random() < 0.15 else word)
            parts.append(str(rng.choice(_SEPS)))
        docs.append("".join(parts))
    return docs


def _oracle_contains(tokens: list[str], phrase: list[str], slop: int) -> bool:
    """Brute force: try every increasing position tuple (independent of the production matcher)."""
    if not phrase:
        return False
    if slop == 0:
        hay = " " + " ".join(tokens) + " "
        return (" " + " ".join(phrase) + " ") in hay
    for combo in itertools.combinations(range(len(tokens)), len(phrase)):
        if all(tokens[p] == t for p, t in zip(combo, phrase)) and combo[-1] - combo[0] + 1 - len(phrase) <= slop:
            return True
    return False


def _oracle_phrase(bm25: BM25Index, units: list[str], phrase: str, slop: int, allow=None) -> list[int]:
    ph = tokenize_lexical(phrase)
    scores = bm25.score_all(phrase)
    hits = [
        d
        for d, text in enumerate(units)
        if _oracle_contains(tokenize_lexical(text), ph, slop) and (allow is None or allow[d])
    ]
    return sorted(hits, key=lambda d: (-scores[d], d))


# ---------------------------------------------------------------------------
# fs-tlqa: phrase and proximity search
# ---------------------------------------------------------------------------

_PHRASES = [
    "new york",
    "new new york",
    "york new",
    "the in",
    "in the",
    "bank of america",
    "U.S. Steel",
    "cat",
    "concatenate cat",
    "é é",
    "the the the",
    "missingword york",
    "",
    "...",
]


@pytest.mark.parametrize("tokenizer", ["default", "custom"])
@pytest.mark.parametrize("stopwords", [None, ENGLISH_STOPWORDS])
@pytest.mark.parametrize("slop", [0, 1, 3])
def test_phrase_matches_brute_force(tokenizer, stopwords, slop):
    rng = np.random.default_rng(7 + slop)
    docs = _random_corpus(rng, 160)
    kw = {} if tokenizer == "default" else {"tokenizer": lambda t: re.findall(r"[^\W_]+", t)}
    bm25 = BM25Index(docs, cpu_backend="numpy", stopwords=stopwords, **kw)
    sampled = []
    for d in rng.choice(len(docs), 12, replace=False):
        toks = tokenize_lexical(docs[int(d)])
        if len(toks) >= 3:
            start = int(rng.integers(0, len(toks) - 2))
            sampled.append(" ".join(toks[start : start + int(rng.integers(1, 4))]))
    for phrase in _PHRASES + sampled:
        want = _oracle_phrase(bm25, docs, phrase, slop)
        got, scores, stats = bm25.search_phrase(phrase, k=len(docs), texts=docs, slop=slop, return_stats=True)
        got_list = [int(d) for d in got if d >= 0]
        assert got_list == want, phrase
        assert stats.extra_posting_bytes == 0
        if got_list:
            np.testing.assert_allclose(scores[: len(got_list)], bm25.score_all(phrase)[got_list], rtol=1e-6)
        # Top-k is the prefix of the full ranking (lazy verification stops early without skipping).
        top3, _ = bm25.search_phrase(phrase, k=3, texts=docs, slop=slop)
        assert [int(d) for d in top3 if d >= 0] == want[:3]


def test_phrase_batch_filters_missing_text_and_unknown_terms():
    rng = np.random.default_rng(11)
    docs = _random_corpus(rng, 120)
    bm25 = BM25Index(docs, cpu_backend="numpy")
    allow = rng.random(len(docs)) < 0.5
    phrases = ["new york", "bank of america", "the in", "york"]
    got, _ = bm25.search_phrase(phrases, k=len(docs), texts=docs, allow_mask=allow)
    for row, phrase in zip(got, phrases):
        assert [int(d) for d in row if d >= 0] == _oracle_phrase(bm25, docs, phrase, 0, allow)
        assert all(allow[d] for d in row if d >= 0)
    # Unknown terms abstain without reading any text.
    idx, _, stats = bm25.search_phrase("york zzzunknown", k=5, texts=docs, return_stats=True)
    assert (idx == -1).all() and stats.verified[0] == 0 and stats.chars_read[0] == 0
    # A unit whose text is missing is never a match, even when its postings qualify.
    missing = {i for i, t in enumerate(docs) if "new york" in " ".join(tokenize_lexical(t))}
    target = sorted(missing)[0]
    idx, _ = bm25.search_phrase(
        "new york", k=len(docs), texts=lambda i: None if i == target else docs[i]
    )
    assert target not in set(idx.tolist())
    assert set(idx[idx >= 0].tolist()) == missing - {target}
    # A verification cap reports truncation instead of silently dropping matches.
    _, _, stats = bm25.search_phrase("the in", k=5, texts=docs, max_verify=1, return_stats=True)
    assert stats.truncated[0] == (stats.candidates[0] > 1)


def test_phrase_boundaries_punctuation_and_case():
    docs = [
        "Shares of U.S. Steel rose",
        "concatenate the cat",
        "the CAT-sat on the mat",
        "Bank-of_America filings",
        "bank of americas",
        "bank of americas, unlike america",
        "subbank of america and a bank",
        "ba a a",
    ]
    bm25 = BM25Index(docs, cpu_backend="numpy")
    hits = lambda p, **kw: [int(d) for d in bm25.search_phrase(p, k=9, texts=docs, **kw)[0] if d >= 0]  # noqa: E731
    assert hits("u s steel") == [0]
    assert sorted(hits("cat")) == [1, 2]  # never inside "concatenate"
    assert hits("cat sat") == [2]
    # Docs 5 and 6 hold every phrase term, but only as "americas" / "subbank" at the phrase position.
    assert hits("bank of america") == [3]
    # With two spare tokens doc 5 is a real proximity match ("bank of americas, unlike america").
    assert sorted(hits("bank of america", slop=2)) == [3, 5]
    # The first textual hit "a a" sits inside "ba"; the valid one overlaps it.
    assert 7 in hits("a a")
    assert hits("sat cat") == []  # order matters
    assert hits("the mat", slop=0) == [2] and hits("the sat", slop=1) == [2]


def test_phrase_windows_score_best_verified_window():
    windows = ["alpha beta", "beta alpha alpha", "gamma", "alpha beta alpha beta"]
    offsets = np.array([0, 2, 4])
    bm25 = BM25Index(windows, doc_offsets=offsets, cpu_backend="numpy")
    idx, sc = bm25.search_phrase("alpha beta", k=2, texts=windows)
    assert idx.tolist() == [1, 0]
    win_scores = np.array([bm25._score_windows_single("alpha beta")[w] for w in range(4)])
    assert sc[0] == pytest.approx(win_scores[3]) and sc[1] == pytest.approx(win_scores[0])


def test_ordered_phrase_match_repeated_words():
    toks = "new new york new york".split()
    assert ordered_phrase_match(toks, ["new", "new", "york"])
    assert not ordered_phrase_match(toks, ["york", "york"])
    assert ordered_phrase_match(toks, ["york", "york"], slop=1)
    assert not ordered_phrase_match(toks, [], slop=3)


def test_ordinary_bm25_unchanged_by_phrase_api():
    rng = np.random.default_rng(3)
    docs = _random_corpus(rng, 80)
    a = BM25Index(docs, cpu_backend="numpy")
    before = a.search(["new york", "bank"], k=7)
    a.search_phrase("new york", k=3, texts=docs)
    after = a.search(["new york", "bank"], k=7)
    for x, y in zip(before, after):
        np.testing.assert_array_equal(x, y)


# ---------------------------------------------------------------------------
# fs-3wbc: exact-ID pins, ladder, priors, dedup
# ---------------------------------------------------------------------------

_IDS = ["EPA-HQ-OAR-2021-0317", "EPA-HQ-OAR-2021-0318", "EPA-HQ-OAR-2021-0319", "42 U.S.C. § 1983", "RFC 9110"]


def _confusable_pipeline(**kw):
    n_noise = 12
    texts = [
        "Docket EPA-HQ-OAR-2021-0317 ozone transport rule",
        "Docket EPA-HQ-OAR-2021-0318 ozone transport rule comments ozone transport",
        "Docket EPA-HQ-OAR-2021-0319 ozone transport rule hearing",
        "Civil action for deprivation of rights under 42 U.S.C. § 1983",
        "HTTP Semantics RFC 9110",
    ] + [f"ozone transport commentary number {i}" for i in range(n_noise)]
    n = len(texts)
    rng = np.random.default_rng(0)
    vecs = rng.standard_normal((n, 32)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    exact = ExactKeyIndex.from_doc_keys(
        [[k] for k in _IDS] + [None] * n_noise, aliases=[(4, "http semantics", "ietf")]
    )
    pipe = HybridRetrievalPipeline(
        dense_index=CompactRetrievalIndex(vecs, mode="fp32", cpu_backend="numpy"),
        bm25_index=BM25Index(texts, cpu_backend="numpy"),
        doc_texts=texts,
        exact_index=exact,
        **kw,
    )
    return pipe, vecs


_QUERY_FORMS = {
    0: ["EPA-HQ-OAR-2021-0317", "epa hq oar 2021 0317", "comments on docket EPAHQOAR20210317?"],
    3: ["42 USC 1983", "section 1983 claims under 42 U.S.C. 1983"],
    4: ["rfc9110", "what does RFC-9110 say"],
}


@pytest.mark.parametrize("mode", ["dense", "bm25", "hybrid"])
def test_exact_id_pins_rank1_over_dense_confusables(mode):
    pipe, vecs = _confusable_pipeline()
    queries, qvecs, targets = [], [], []
    for target, forms in _QUERY_FORMS.items():
        for q in forms:
            queries.append(q)
            # Dense confusable control: the query vector points at a *different* document.
            qvecs.append(vecs[(target + 1) % 5])
            targets.append(target)
    qv = np.stack(qvecs)
    for b in (1, 2, 4, 8, len(queries)):
        idx, sc = pipe.search(queries[:b], qv[:b], k=5, mode=mode)
        assert idx[:, 0].tolist() == targets[:b]
        assert np.all(np.diff(sc, axis=1)[idx[:, 1:] >= 0] <= 0)
        assert len(set(idx[0].tolist()) - {-1}) == int(np.count_nonzero(idx[0] >= 0))
    hits = pipe.search_detailed(queries, qv, k=5, mode=mode)
    for row, target in zip(hits, targets):
        assert row[0].doc_idx == target and row[0].exact_pin
        assert not any(h.exact_pin for h in row[1:])
    # Negative control: without the exact index the dense confusable wins rank 1.
    plain = HybridRetrievalPipeline(
        dense_index=pipe.dense_index, bm25_index=pipe.bm25_index, doc_texts=pipe.doc_texts
    )
    if mode == "dense":
        idx, _ = plain.search(queries, qv, k=5, mode=mode)
        assert all(r != t for r, t in zip(idx[:, 0].tolist(), targets))


def test_exact_pins_on_partitioned_pipeline_keep_int64_ids():
    pipe, vecs = _confusable_pipeline()
    n = pipe.num_docs
    maps = [np.arange(0, n, 2), np.arange(1, n, 2)]
    part = HybridRetrievalPipeline(
        dense_partitions=[CompactRetrievalIndex(vecs[m], mode="fp32", cpu_backend="numpy") for m in maps],
        dense_partition_doc_ids=maps,
        bm25_index=pipe.bm25_index,
        doc_texts=pipe.doc_texts,
        exact_index=pipe.exact_index,
    )
    plain_idx, _ = HybridRetrievalPipeline(
        dense_partitions=part.dense_partitions, dense_partition_doc_ids=maps, bm25_index=pipe.bm25_index
    ).search(["ozone"], vecs[:1], k=4, mode="hybrid")
    idx, _ = part.search(["RFC 9110", "ozone"], vecs[:2], k=4, mode="hybrid")
    assert idx.dtype == plain_idx.dtype and idx[0, 0] == 4


def test_exact_ood_abstains_and_respects_filters_and_scope():
    pipe, vecs = _confusable_pipeline()
    ood = ["EPA-HQ-OAR-2021-9999", "qwzx plmkn", "RFC 99110", "1983", "ozone", "", "§§§", "42 USC 19833"]
    hits = pipe.search_detailed(ood, np.repeat(vecs[:1], len(ood), axis=0), k=5, mode="hybrid")
    assert not any(h.exact_pin for row in hits for h in row)
    # Filtered negative: a disallowed exact match is never pinned or returned.
    allow = np.ones(pipe.num_docs, dtype=bool)
    allow[0] = False
    row = pipe.search_detailed("EPA-HQ-OAR-2021-0317", vecs[0], k=5, mode="hybrid", allow_mask=allow)
    assert all(h.doc_idx != 0 for h in row) and not any(h.exact_pin for h in row)
    # Scoped alias pins only inside its scope.
    assert not pipe.search_detailed("http semantics", vecs[0], k=3, mode="bm25")[0].exact_pin
    pinned = pipe.search_detailed("http semantics", vecs[0], k=3, mode="bm25", exact_scope="ietf")[0]
    assert pinned.doc_idx == 4 and pinned.exact_pin


def test_exact_key_normalization_and_ambiguity():
    assert normalize_exact_key("  RFC_9110. ") == "rfc-9110" == normalize_exact_key("rfc 9110")
    assert compact_exact_key("401(k)") == "401k" == compact_exact_key("401 K")
    index = ExactKeyIndex(3)
    index.add(0, "12-34")
    index.add(1, "1-234")
    assert [p.doc_idx for p in index.lookup("12-34")] == [0]
    amb = index.lookup("1234")
    assert {p.doc_idx for p in amb} == {0, 1} and all(p.ambiguous for p in amb)
    with pytest.raises(ValueError):
        index.add(2, "7")
    with pytest.raises(ValueError):
        index.add(2, "abc", scope="x")


def test_pin_ranked_row_keeps_scores_monotone():
    idx, sc, pin = pin_ranked_row(np.array([5, 3, 9, -1]), np.array([0.9, 0.5, 0.1, -1e30]), [9, 7], 4)
    assert idx.tolist() == [9, 7, 5, 3] and pin.tolist() == [True, True, False, False]
    assert np.all(np.diff(sc) <= 0) and sc[0] == pytest.approx(0.9)
    idx, sc, _ = pin_ranked_row(np.full(3, -1), np.full(3, -1e30), [4], 3)
    assert idx.tolist() == [4, -1, -1] and sc[0] == 0.0 and not np.isnan(sc).any()


def test_lexical_ladder_tiers_and_abstention():
    docs = [
        "ozone transport rule",
        "ozone hearing schedule",
        "regulatory transport docket",
        "regulation of ozone",
        "transport",
    ]
    bm25 = BM25Index(docs, cpu_backend="numpy")
    res = lexical_ladder(bm25, "ozone transport", k=5)
    assert res.tier == "and" and res.indices[res.indices >= 0].tolist() == [0]
    np.testing.assert_allclose(res.scores[0], bm25.score_all("ozone transport")[0], rtol=1e-6)
    res = lexical_ladder(bm25, "regul* transport", k=5)
    assert res.tier == "prefix" and res.indices[0] == 2
    res = lexical_ladder(bm25, "ozone hearing transport rule", k=5)
    assert res.tier == "soft_or" and set(res.indices[res.indices >= 0].tolist()) == {0, 1}
    # The typo tier is opt-in: even with a df floor that admits the fix, the default abstains.
    assert lexical_ladder(bm25, "trasnport", k=5, min_typo_df=1).tier == "abstain"
    typo = dict(typo=True, min_typo_df=1)
    res = lexical_ladder(bm25, "trasnport", k=5, **typo)
    assert res.tier == "typo_and" and res.corrections == {"trasnport": "transport"}
    # The document-frequency floor rejects rare targets ("transport" has df 3 here).
    assert lexical_ladder(bm25, "trasnport", k=5, typo=True, min_typo_df=4).tier == "abstain"
    # Typo fallback never fires when an earlier tier already has hits.
    assert lexical_ladder(bm25, "ozone trasnport", k=5, **typo).tier == "soft_or"
    # Edit budget scales with length: two edits need six or more characters (Dice passes in both cases).
    assert lexical_ladder(bm25, "ruleqq", k=5, **typo).corrections == {"ruleqq": "rule"}
    assert lexical_ladder(bm25, "rulqq", k=5, **typo).tier == "abstain"
    # Never rewrite into a vocabulary term shorter than min_typo_chars (FiQA: "jcpg" -> "jcp").
    short = BM25Index(["jcp filing", "ozone"], cpu_backend="numpy")
    assert lexical_ladder(short, "jcpg", k=5, **typo).tier == "abstain"
    for junk in ["qwzxv plmokn", "zzzz", "", "RFC-99999", "1983", "xq"]:
        res = lexical_ladder(bm25, junk, k=5, **typo)
        assert res.tier == "abstain" and (res.indices == -1).all(), junk
    allow = np.array([False, True, True, True, True])
    assert lexical_ladder(bm25, "ozone transport", k=5, allow_mask=allow).indices[0] != 0


def test_authority_prior_preserves_raw_scores():
    pipe, vecs = _confusable_pipeline()
    n = pipe.num_docs
    prior = np.linspace(0.0, 1.0, n)
    boosted, _ = _confusable_pipeline(authority_prior=prior, authority_weight=0.5)
    q = "ozone transport rule"
    base = pipe.search_detailed(q, vecs[1], k=n, mode="hybrid")
    got = boosted.search_detailed(q, vecs[1], k=5, mode="hybrid")
    base_by_doc = {h.doc_idx: h for h in base}
    adjusted = sorted(base, key=lambda h: -(h.score + 0.5 * prior[h.doc_idx]))[:5]
    assert [h.doc_idx for h in got] == [h.doc_idx for h in adjusted]
    for h in got:
        ref = base_by_doc[h.doc_idx]
        assert h.raw_score == pytest.approx(ref.score)
        assert h.dense_score == ref.dense_score and h.bm25_score == ref.bm25_score
        assert h.score == pytest.approx(ref.score + 0.5 * prior[h.doc_idx], rel=1e-5)
    assert prior_oversample_k(10, 100_000) == 512 and prior_oversample_k(200, 100_000) == 800
    assert prior_oversample_k(10, 50) == 50 and prior_oversample_k(10, 5) == 10
    idx, adj, raw = apply_authority_prior(np.array([0, 1, -1]), np.array([1.0, 0.9, -1e30]), [0.0, 1.0])
    assert idx.tolist() == [1, 0, -1] and raw.tolist()[:2] == pytest.approx([0.9, 1.0])
    with pytest.raises(ValueError):
        apply_authority_prior(np.array([0]), np.array([1.0]), [np.nan])


def _letter(rng, body, hard, serial):
    name = f"{rng.choice(['Maria', 'John', 'Wei'])} {rng.choice(['Garcia', 'Smith', 'Chen'])}"
    if hard:
        sents = body.split(". ")
        sents.insert(int(rng.integers(0, len(sents))), "As a retired teacher this matters to my family")
        body = ". ".join(sents)
    return f"Dear Administrator,\n{body}\nSincerely, {name}, {100 + serial} Oak St"


def test_dedup_collapses_campaigns_with_summed_counts():
    rng = np.random.default_rng(5)
    vocab = [f"w{i}" for i in range(400)]
    template = ". ".join(" ".join(rng.choice(vocab, 12)) for _ in range(15))
    distinct = [". ".join(" ".join(rng.choice(vocab, 12)) for _ in range(15)) for _ in range(30)]
    letters = [_letter(rng, template, hard=i % 2 == 0, serial=i) for i in range(40)]
    exact_copies = [template.upper(), "  " + template + "  "]
    texts = [template] + letters + exact_copies + distinct + ["", "   ", ""]
    counts = [None] * len(texts)
    counts[1] = 5
    counts[2] = float("nan")
    res = deduplicate(texts, duplicate_count=counts)
    campaign = list(range(0, 1 + len(letters) + len(exact_copies)))
    assert set(res.exemplar[campaign].tolist()) == {0}
    assert res.group_count[0] == len(campaign) - 1 + 5
    assert res.group_size[0] == len(campaign)
    rest = range(len(campaign), len(texts))
    assert all(res.exemplar[i] == i for i in rest), "distinct and empty documents must stay singletons"
    assert res.exact_merges == len(exact_copies) and res.near_merges == len(letters)
    assert res.num_groups == len(texts) - len(campaign) + 1
    assert res.dedup_ratio == pytest.approx(len(texts) / res.num_groups)
    assert not np.isnan(res.group_count.astype(float)).any()
    empty = deduplicate([])
    assert empty.num_groups == 0 and empty.dedup_ratio == 1.0
    with pytest.raises(ValueError):
        deduplicate(["a", "b"], duplicate_count=[-1, None])
    # Query-time collapse keeps the best-ranked member and reports the group count.
    idx, sc, cnt = collapse_ranked(np.array([5, 0, 3, len(campaign), -1]), np.arange(5.0)[::-1], res, k=3)
    assert idx.tolist() == [5, len(campaign), -1] and cnt[0] == res.group_count[0] and cnt[1] == 1


def test_pipeline_dedup_reports_duplicate_counts():
    texts = ["ozone rule comment form letter text"] * 3 + ["unique ozone analysis", "ozone hearing"]
    res = deduplicate(texts, duplicate_count=[2, None, 4, None, None])
    vecs = np.eye(5, 8, dtype=np.float32)
    pipe = HybridRetrievalPipeline(
        dense_index=CompactRetrievalIndex(vecs, mode="fp32", cpu_backend="numpy"),
        bm25_index=BM25Index(texts, cpu_backend="numpy"),
        doc_texts=texts,
        dedup=res,
    )
    hits = pipe.search_detailed("ozone rule comment", vecs[1], k=5, mode="hybrid")
    groups = [res.exemplar[h.doc_idx] for h in hits]
    assert len(groups) == len(set(groups)) == 3
    form = [h for h in hits if res.exemplar[h.doc_idx] == 0][0]
    assert form.duplicate_count == 7
    idx, _ = pipe.search(["ozone rule comment", "ozone"], np.stack([vecs[1], vecs[3]]), k=5, mode="hybrid")
    assert (idx[:, 3:] == -1).all()


# ---------------------------------------------------------------------------
# fs-3n29: context bookmarks
# ---------------------------------------------------------------------------


def _legacy_split(doc_texts, sub_chunk_chars=256):
    """The pre-extraction split_subchunk_spans body, kept as the equivalence oracle."""
    width = max(32, int(sub_chunk_chars))
    sub_texts, offsets = [], [0]
    for raw_text in doc_texts:
        txt = str(raw_text or "")
        n = len(txt)
        if n == 0:
            sub_texts.append("")
            offsets.append(len(sub_texts))
            continue
        pos, count_before = 0, len(sub_texts)
        while pos < n:
            end = min(n, pos + width)
            if end < n:
                floor_snap = pos + int(width * 0.85)
                snap = max(txt.rfind(" ", floor_snap, end), txt.rfind("\n", floor_snap, end))
                if snap > pos:
                    end = snap + 1
            piece = txt[pos:end]
            if piece.strip():
                sub_texts.append(piece)
            if end >= n:
                break
            pos = end
        if len(sub_texts) == count_before:
            sub_texts.append(txt)
        offsets.append(len(sub_texts))
    return sub_texts, np.asarray(offsets, dtype=np.int32)


def _unicode_docs(rng, n):
    alphabet = list("abc xyz\n") + ["é", "ß", "漢", "字", "🙂", "Ω", "\t", "  "]
    docs = ["", "   ", "\n\n\n", "x" * 700, ("word " * 90).strip()]
    for _ in range(n):
        docs.append("".join(rng.choice(alphabet, int(rng.integers(0, 900)))))
    return docs


@pytest.mark.parametrize("width", [16, 64, 256])
def test_subchunk_spans_match_legacy_split(width):
    docs = _unicode_docs(np.random.default_rng(width), 40)
    got_texts, got_off = split_subchunk_spans(docs, sub_chunk_chars=width)
    want_texts, want_off = _legacy_split(docs, sub_chunk_chars=width)
    assert got_texts == want_texts
    np.testing.assert_array_equal(got_off, want_off)
    for doc in docs:
        assert all(doc[s:e] for s, e in subchunk_char_spans(doc, width) if doc)


def test_context_map_recovers_every_span_exactly():
    docs = _unicode_docs(np.random.default_rng(1), 60)
    ids = [f"doc-{i}" for i in range(len(docs))]
    cmap = ContextMap.build(docs, doc_ids=ids, sub_chunk_chars=64)
    sub_texts, offsets = split_subchunk_spans(docs, sub_chunk_chars=64)
    assert cmap.num_rows == len(sub_texts)
    np.testing.assert_array_equal(cmap.row_offsets, offsets)
    for row in range(cmap.num_rows):
        for verify in ("document", "span"):
            span = cmap.resolve(cmap.handle(row), docs, verify=verify)
            doc = docs[span.doc_idx]
            assert span.text == sub_texts[row] == doc[span.char_start : span.char_end]
            assert doc.encode()[span.byte_start : span.byte_end] == span.text.encode()
            assert span.doc_id == ids[span.doc_idx] and span.row in cmap.rows_for_doc(span.doc_idx)
            assert span.chunk_idx == row - offsets[span.doc_idx]
    restored = ContextMap.from_bytes(cmap.to_bytes())
    assert len(cmap.to_bytes()) == cmap.nbytes
    assert restored.resolve(cmap.handle(7), docs).text == sub_texts[7]
    # Callable sources (e.g. SeekableTextStore.get_doc) work the same way.
    assert cmap.resolve(cmap.handle(3), lambda i: docs[i]).text == sub_texts[3]


def test_context_map_fails_closed_on_stale_inputs():
    docs = ["alpha beta gamma " * 20, "delta epsilon " * 30, "zeta"]
    cmap = ContextMap.build(docs, sub_chunk_chars=48)
    row = cmap.rows_for_doc(0)[1]
    h = cmap.handle(row)
    # Same-length edit outside the span: document mode catches it, span mode returns the unchanged span.
    edited = list(docs)
    edited[0] = "X" + docs[0][1:]
    with pytest.raises(StaleContextError):
        cmap.resolve(h, edited)
    assert cmap.resolve(h, edited, verify="span").text == cmap.resolve(h, docs).text
    # Same-length edit inside the span fails in both modes.
    s = cmap.resolve(h, docs)
    inside = list(docs)
    inside[0] = docs[0][: s.char_start] + "Q" + docs[0][s.char_start + 1 :]
    for verify in ("document", "span"):
        with pytest.raises(StaleContextError):
            cmap.resolve(h, inside, verify=verify)
    with pytest.raises(StaleContextError):
        cmap.resolve(h, [docs[0] + "!", docs[1], docs[2]], verify="span")
    with pytest.raises(StaleContextError):
        cmap.resolve(h, lambda i: None)
    # Handles from another version of document 0 are foreign for every row, including untouched rows whose
    # span text is identical; rows of unchanged documents keep their handles.
    other = ContextMap.build(edited, sub_chunk_chars=48)
    for r in cmap.rows_for_doc(0):
        assert other.handle(r) != cmap.handle(r)
        for verify in ("document", "span"):
            with pytest.raises(StaleContextError):
                cmap.resolve(other.handle(r), docs, verify=verify)
    for r in cmap.rows_for_doc(1):
        assert other.handle(r) == cmap.handle(r)
    tag = h.split("~")[1]
    with pytest.raises(StaleContextError):
        cmap.resolve(f"w{cmap.num_rows}~{tag}", docs)
    for bad in ["w1", "x1~00000000", "w-1~0000000000000000", f"w{row}~{tag.upper()}", f"w{row}~{tag[:8]}"]:
        with pytest.raises(ValueError):
            cmap.resolve(bad, docs)
    # Corrupted or over-budget serialized maps are rejected.
    blob = bytearray(cmap.to_bytes())
    blob[-1] ^= 0x01
    with pytest.raises(StaleContextError):
        ContextMap.from_bytes(bytes(blob))
    with pytest.raises(ValueError):
        ContextMap.from_bytes(bytes(blob[:-1]))
    with pytest.raises(ContextBudgetError):
        ContextMap.build(docs, sub_chunk_chars=48, max_map_bytes=cmap.nbytes - 1)
    with pytest.raises(ContextBudgetError):
        ContextMap.from_bytes(cmap.to_bytes(), max_map_bytes=cmap.nbytes - 1)
    assert ContextMap.build(docs, sub_chunk_chars=48, max_map_bytes=cmap.nbytes).nbytes == cmap.nbytes
    with pytest.raises(UnicodeEncodeError):
        ContextMap.build(["bad \ud800 surrogate"])


# ---------------------------------------------------------------------------
# Review round 1 regressions (P0-1..3, P1-1..4)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("short_doc", [0, 1])
def test_full_identifier_beats_embedded_prefix_in_both_orders(short_doc):
    long_doc = 1 - short_doc
    index = ExactKeyIndex(2)
    index.add(short_doc, "42 U.S.C.")
    index.add(long_doc, "42 U.S.C. § 1983")
    for q in ["42 U.S.C. § 1983", "42 USC 1983 claims", "under 42 U.S.C. § 1983 today"]:
        assert [p.doc_idx for p in index.lookup(q)] == [long_doc], q
    assert [p.doc_idx for p in index.lookup("42 U.S.C.")] == [short_doc]
    # Two separate mentions pin both, the longer identifier first.
    assert [p.doc_idx for p in index.lookup("42 U.S.C. and 42 U.S.C. § 1983")] == [long_doc, short_doc]
    # Filtering out the full identifier never promotes its prefix to an exact pin.
    allow = np.ones(2, dtype=bool)
    allow[long_doc] = False
    assert index.lookup("42 U.S.C. § 1983", allow_mask=allow) == []


def test_bookmarks_bind_document_identity_and_version():
    docs = ["alpha beta gamma delta " * 6, "same text in both maps " * 4]
    a = ContextMap.build(docs, doc_ids=["A0", "A1"], sub_chunk_chars=32)
    b = ContextMap.build(docs, doc_ids=["B0", "B1"], sub_chunk_chars=32)
    assert a.num_rows == b.num_rows
    for row in range(a.num_rows):
        assert a.handle(row) != b.handle(row)
        for verify in ("document", "span"):
            with pytest.raises(StaleContextError):
                b.resolve(a.handle(row), docs, verify=verify)
        assert b.resolve(b.handle(row), docs).doc_id in {"B0", "B1"}


def test_span_mode_rejects_shifted_utf8_offsets():
    text = ["a" * 32 + "target"]
    cmap = ContextMap.build(text, sub_chunk_chars=32)
    h = cmap.handle(1)
    assert cmap.resolve(h, text, verify="span").text == "target"
    shifted = ["é" + text[0][1:]]  # same characters after position 0, every byte offset +1
    for verify in ("document", "span"):
        with pytest.raises(StaleContextError):
            cmap.resolve(h, shifted, verify=verify)
    # A legitimate span still reports the byte range that holds its text in the source.
    span = cmap.resolve(h, text, verify="span")
    assert text[0].encode()[span.byte_start : span.byte_end] == b"target"


def test_unknown_identifiers_abstain_and_embedded_ids_are_mandatory():
    docs = [
        "Docket EPA-HQ-OAR-2021-0317 ozone transport rule comments",
        "ozone hearing schedule",
        "42 U.S.C. 1983 civil action",
        "comments on ozone",
        "top ozone ranking",
    ]
    bm25 = BM25Index(docs, cpu_backend="numpy")
    for q in [
        "EPA-HQ-OAR-2021-9999",
        "EPA HQ OAR 2021 9999",
        "comments on EPA-HQ-OAR-2021-9999",
        "42 USC 1984",
        "what about 42 U.S.C. § 1984",
    ]:
        for typo in (False, True):
            res = lexical_ladder(bm25, q, k=5, typo=typo, min_typo_df=1)
            assert res.tier == "abstain" and (res.indices == -1).all(), (q, typo)
    hit = lexical_ladder(bm25, "comments on EPA-HQ-OAR-2021-0317", k=5)
    assert hit.indices[hit.indices >= 0].tolist() == [0]
    # Every identifier part exists somewhere ("0318" is an invoice number), so only the mandatory
    # identifier filter stops soft OR from returning docket ...-0317 for docket ...-0318.
    known_parts = BM25Index(docs + ["invoice 0318 paid"], cpu_backend="numpy")
    res = lexical_ladder(known_parts, "comments on EPA-HQ-OAR-2021-0318", k=5)
    assert res.tier == "abstain" and (res.indices == -1).all()
    # Bare numbers are not identifiers: natural queries keep soft OR.
    assert identifier_spans("top 10 ozone") == (False, "")
    assert lexical_ladder(bm25, "top 10 ozone", k=5).tier == "soft_or"
    assert identifier_spans("EPA HQ OAR 2021 0317") == (True, "EPA HQ OAR 2021 0317")


def test_dedup_deepens_past_campaigns_larger_than_the_pool():
    n_camp, n_noise, d = 600, 99, 32
    texts = (
        ["ozone campaign letter text"] * n_camp
        + ["ozone unique analysis of regional transport effects"]
        + [f"noise document number {i}" for i in range(n_noise)]
    )
    rng = np.random.default_rng(0)
    vecs = rng.standard_normal((len(texts), d)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    v0 = np.zeros(d, dtype=np.float32)
    v0[0] = 1.0
    vecs[:n_camp] = v0  # the campaign outranks the unique document on dense and BM25
    vecs[n_camp] = 0.0
    vecs[n_camp, :2] = [0.9, np.sqrt(1 - 0.81)]
    res = deduplicate(texts)
    assert res.group_size[0] == n_camp > prior_oversample_k(2, len(texts))
    pipe = HybridRetrievalPipeline(
        dense_index=CompactRetrievalIndex(vecs, mode="fp32", cpu_backend="numpy"),
        bm25_index=BM25Index(texts, cpu_backend="numpy"),
        doc_texts=texts,
        dedup=res,
    )
    for mode in ("hybrid", "dense", "bm25"):
        idx, _ = pipe.search(["ozone"] * 2, np.stack([v0, v0]), k=2, mode=mode)
        assert idx.tolist() == [[0, n_camp]] * 2, mode
    hits = pipe.search_detailed("ozone", v0, k=2, mode="hybrid")
    assert [(h.doc_idx, h.duplicate_count) for h in hits] == [(0, n_camp), (n_camp, 1)]


def test_dedup_counts_stay_exact_integers():
    # 2**53 + 1 is not representable as float64, so any float round trip (input or sum) loses a count.
    res = deduplicate(["same text here", "same text here", "other"], duplicate_count=[2**53 + 1, 1, None])
    assert int(res.group_count[0]) == 2**53 + 2 and res.group_count.dtype == np.int64
    assert int(res.weight[0]) == 2**53 + 1
    with pytest.raises(ValueError, match="int64"):
        deduplicate(["a b", "a b"], duplicate_count=[2**63 - 1, 1])
    for bad in (1.5, -1, float("inf"), "3"):
        with pytest.raises(ValueError):
            deduplicate(["a b"], duplicate_count=[bad])
    assert deduplicate(["a b"], duplicate_count=[np.int64(7)]).group_count.tolist() == [7]


def test_hit_positional_constructor_is_unchanged():
    hit = HybridSearchHit(1, "d", 0.5, 0.1, 0.2, 1, 0.3, 2, 0.4, "keep", "rrf")
    assert hit.fusion_mode == "rrf" and hit.exact_pin is False and hit.raw_score is None
    assert HybridSearchHit(1, "d", 0.5, 0.1, exact_pin=True, duplicate_count=3).duplicate_count == 3
    with pytest.raises(TypeError):
        HybridSearchHit(1, "d", 0.5, 0.1, 0.2, 1, 0.3, 2, 0.4, "keep", "rrf", True)


def test_phrase_search_composes_with_dehyphenate_linebreaks():
    docs = [
        "inter-\nnational treaty signed in 1995",
        "unrelated archival record",
    ]
    bm25 = BM25Index(docs, dehyphenate_linebreaks=True)
    idx, sc = bm25.search_phrase("international treaty", k=2, texts=docs)
    assert idx[0] == 0 and sc[0] > 0.0
    idx_s, sc_s = bm25.search_phrase("international signed", k=2, texts=docs, slop=2)
    assert idx_s[0] == 0 and sc_s[0] > 0.0


# ---------------------------------------------------------------------------
# fs-h3du: proximity regex, wave top-k, ContextMap O(1)/mmap/budget,
# pre-rerank/retry-safe dedup, ExactKeyIndex scaling, dedup exemplar anchor
# ---------------------------------------------------------------------------


def test_proximity_regex_adversarial_and_wave_partition_parity():
    import time

    adv_docs = [
        "afoo bar foo baz",
        "afoo bar baz",
        "afoo foo baz",
        "afoo x y baz",
        "afoo x y foo z baz",
        "a b c d e f",
        "a b c d e f a d f",
        "a b c d e",
        "x a b a b",
        "foo_bar baz",
    ]
    bm25 = BM25Index(adv_docs, cpu_backend="numpy")
    cases = [
        ("foo baz", 1, {0, 2, 4, 9}),
        ("a d f", 2, {6}),
        ("a c e", 2, {5, 6, 7}),
        ("a a", 1, {8}),
        ("bar baz", 0, {1, 9}),
        ("foo baz", 100, {0, 2, 4, 9}),  # slop > _PROX_REGEX_MAX_SLOP fallback
    ]
    for phrase, slop, want_set in cases:
        got, _ = bm25.search_phrase(phrase, k=len(adv_docs), texts=adv_docs, slop=slop)
        got_list = [int(d) for d in got if d >= 0]
        assert set(got_list) == want_set, (phrase, slop)
        assert got_list == _oracle_phrase(bm25, adv_docs, phrase, slop), (phrase, slop)

    # Worst-case zero-hit ReDoS adversarial docs: atomic proximity regex must stay O(n * slop) with
    # zero exponential backtracking (verified against ordered_phrase_match, not combinations()).
    redos_docs = ["z " + ("a " * 500), ("a " * 500) + "z"]
    bm25_redos = BM25Index(redos_docs, cpu_backend="numpy")
    t0 = time.perf_counter()
    for ph, sl, want in (
        ("a a a a a a z", 5, [1]),
        ("a a a a a a a a z", 20, [1]),
        ("a a a a a a z", 50, [1]),
    ):
        got, _ = bm25_redos.search_phrase(ph, k=2, texts=redos_docs, slop=sl)
        assert [int(d) for d in got if d >= 0] == want
        ph_toks = bm25_redos.tokenize_unfiltered(ph)
        ref_hits = [
            i for i, doc in enumerate(redos_docs) if ordered_phrase_match(bm25_redos.tokenize_unfiltered(doc), ph_toks, sl)
        ]
        assert [int(d) for d in got if d >= 0] == ref_hits
    assert (time.perf_counter() - t0) < 2.0, "proximity regex took too long on adversarial repeated-token input"

    # Wave argpartition tie-exactness across >600 tied candidates spanning multiple waves (64, 256, ...).
    tied_docs = [
        ("alpha beta gamma" if i % 7 == 0 else "alpha x y z beta gamma")
        for i in range(640)
    ]
    bm25_tied = BM25Index(tied_docs, cpu_backend="numpy")
    for slop in (0, 2):
        want = _oracle_phrase(bm25_tied, tied_docs, "alpha beta", slop)
        for k_val in (5, 10, 70):
            got, sc, stats = bm25_tied.search_phrase(
                "alpha beta", k=k_val, texts=tied_docs, slop=slop, return_stats=True
            )
            assert [int(d) for d in got if d >= 0] == want[:k_val], (slop, k_val)
            assert stats.extra_posting_bytes == 0


def test_context_map_ascii_mmap_byte_span_and_streaming_budget(tmp_path):
    from fast_search.hybrid import MmapTextStore

    docs = [
        "The quick brown fox jumps over the lazy dog. " * 200,  # pure ASCII
        "é" + ("section 42 filing clause alpha beta gamma. " * 200),  # multi-byte UTF-8 prefix
        "",
        "   ",
    ]
    cmap = ContextMap.build(docs, doc_ids=["d0", "d1", "d2", "d3"], sub_chunk_chars=64)
    blob = cmap.to_bytes()
    assert blob.startswith(b"FSCM0001")
    restored = ContextMap.from_bytes(blob)
    assert restored.num_rows == cmap.num_rows

    store_path = MmapTextStore.write(tmp_path / "cm.txtbin", docs)
    with MmapTextStore.open(store_path) as store:
        for doc_i in range(len(docs)):
            rows = list(cmap.rows_for_doc(doc_i))
            for r in (rows[0], rows[-1]):
                h = cmap.handle(r)
                ref = cmap.resolve(h, docs, verify="document")
                for src in (docs, store):
                    for mode in ("document", "span", "byte_span"):
                        got = cmap.resolve(h, src, verify=mode)
                        assert got == ref, (doc_i, r, type(src).__name__, mode)

        # Shifted UTF-8 ('a' -> 'é', +1 byte) must fail in ALL modes including byte_span.
        h_tail0 = cmap.handle(cmap.rows_for_doc(0)[-1])
        shifted_1 = ["é" + docs[0][1:]] + docs[1:]
        sh1_path = MmapTextStore.write(tmp_path / "sh1.txtbin", shifted_1)
        with MmapTextStore.open(sh1_path) as sh1_store:
            for src in (shifted_1, sh1_store):
                for mode in ("document", "span", "byte_span"):
                    with pytest.raises(StaleContextError):
                        cmap.resolve(h_tail0, src, verify=mode)

        # Same-byte-length UTF-8 edit ('Th' -> 'é', char_len - 1, byte_len unchanged):
        # verify='document' and verify='span' MUST reject; verify='byte_span' verifies exact bytes.
        same_bytes = ["é" + docs[0][2:]] + docs[1:]
        sb_path = MmapTextStore.write(tmp_path / "sb.txtbin", same_bytes)
        with MmapTextStore.open(sb_path) as sb_store:
            for src in (same_bytes, sb_store):
                for mode in ("document", "span"):
                    with pytest.raises(StaleContextError):
                        cmap.resolve(h_tail0, src, verify=mode)
                resolved_bs = cmap.resolve(h_tail0, src, verify="byte_span")
                assert resolved_bs.text == cmap.resolve(h_tail0, docs, verify="document").text

        # Tampered span bytes MUST fail in all three modes.
        ref_tail = cmap.resolve(h_tail0, docs, verify="document")
        tampered = [
            docs[0][: ref_tail.char_start] + "Z" + docs[0][ref_tail.char_start + 1 :]
        ] + docs[1:]
        tamp_path = MmapTextStore.write(tmp_path / "tamp.txtbin", tampered)
        with MmapTextStore.open(tamp_path) as tamp_store:
            for src in (tampered, tamp_store):
                for mode in ("document", "span", "byte_span"):
                    with pytest.raises(StaleContextError):
                        cmap.resolve(h_tail0, src, verify=mode)

        # Foreign-doc / foreign-map handles fail in all 3 modes.
        other_map = ContextMap.build(docs, doc_ids=["x0", "x1", "x2", "x3"], sub_chunk_chars=64)
        for mode in ("document", "span", "byte_span"):
            with pytest.raises(StaleContextError):
                cmap.resolve(other_map.handle(cmap.rows_for_doc(0)[-1]), store, verify=mode)

    # Streaming max_map_bytes enforcement: stops early without reading all docs.
    reads = 0

    def counting_source(i: int) -> str:
        nonlocal reads
        reads += 1
        return f"document {i} " + ("payload text " * 40)

    # Budget below fixed per-doc header/table cost rejects before reading ANY doc.
    with pytest.raises(ContextBudgetError):
        ContextMap.build(counting_source, num_docs=1000, sub_chunk_chars=64, max_map_bytes=1024)
    assert reads == 0

    # Budget above fixed base cost for 50 docs but far below total spans stops early.
    with pytest.raises(ContextBudgetError):
        ContextMap.build(counting_source, num_docs=50, sub_chunk_chars=64, max_map_bytes=4096)
    assert 0 < reads < 50


def test_dedup_deepening_potas_no_double_update_and_reranker_pre_dedup():
    from fast_search.potas import PoTASCalibrator

    n_camp, n_uniq, d = 600, 100, 32
    rng = np.random.default_rng(0)
    vecs = rng.standard_normal((n_camp + n_uniq, d)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    v0 = np.zeros(d, dtype=np.float32)
    v0[0] = 1.0
    vecs[:n_camp] = v0
    vecs[n_camp] = 0.0
    vecs[n_camp, :2] = [0.9, np.sqrt(1.0 - 0.81)]
    texts = (
        ["ozone campaign letter text"] * n_camp
        + ["ozone unique regional analysis"]
        + [f"noise doc {i}" for i in range(n_uniq - 1)]
    )
    dd = deduplicate(texts)

    # 1. Partitioned PoTAS: deepening must NOT double-update calibrator state for B=1 or B=16.
    # Add tiny jitter to campaign embeddings so per-partition score distributions are non-degenerate
    # (raw_cal.used_fallback == False) and PoTAS actually updates its EMA state on Pass 0.
    vecs_potas = vecs.copy()
    vecs_potas[:n_camp] += rng.normal(0.0, 0.02, size=(n_camp, d)).astype(np.float32)
    vecs_potas /= np.linalg.norm(vecs_potas, axis=1, keepdims=True)
    p0_ids = np.arange(0, n_camp + n_uniq, 2, dtype=np.int64)
    p1_ids = np.arange(1, n_camp + n_uniq, 2, dtype=np.int64)
    for batch_sz in (1, 16):
        cal = PoTASCalibrator()
        pipe_part = HybridRetrievalPipeline(
            dense_partitions=[
                CompactRetrievalIndex(vecs_potas[p0_ids], mode="fp32", cpu_backend="numpy"),
                CompactRetrievalIndex(vecs_potas[p1_ids], mode="fp32", cpu_backend="numpy"),
            ],
            dense_partition_doc_ids=[p0_ids, p1_ids],
            bm25_index=BM25Index(texts, cpu_backend="numpy"),
            doc_texts=texts,
            dedup=dd,
            potas_calibrator=cal,
        )
        qs = ["ozone"] + [f"noise doc {i}" for i in range(batch_sz - 1)]
        qvs = np.vstack([v0[None, :]] + ([vecs_potas[n_camp + 1 : n_camp + batch_sz]] if batch_sz > 1 else []))
        idx, _ = pipe_part.search(qs, qvs, k=2, mode="dense")
        assert int(cal._queries_seen) == batch_sz
        assert int(dd.exemplar[idx[0, 0]]) == 0 and int(idx[0, 1]) == n_camp

    # 2. Reranker + dedup + authority_prior: single rerank call on distinct groups, no post-rerank overwrite.
    for mode in ("hybrid_rerank", "dense_rerank"):
        rr_calls: list[dict[str, int]] = []

        class CountingReranker:
            prior_weight = 0.0
            deduplicate_labels = False

            def rerank(self, query, candidates, limit=None):
                groups = {int(dd.exemplar[c["doc_idx"]]) for c in candidates}
                rr_calls.append({"n_cands": len(candidates), "unique_groups": len(groups)})
                res = []
                for c in candidates[: (limit or len(candidates))]:
                    sc = 0.99 if c["doc_idx"] == n_camp else 0.10
                    res.append({"doc_idx": c["doc_idx"], "score": sc})
                res.sort(key=lambda x: -x["score"])
                return res

        prior = np.zeros(n_camp + n_uniq, dtype=np.float64)
        prior[0] = 2.0  # Huge campaign prior must NOT overwrite post-rerank ranking
        pipe_rr = HybridRetrievalPipeline(
            dense_index=CompactRetrievalIndex(vecs, mode="fp32", cpu_backend="numpy"),
            bm25_index=BM25Index(texts, cpu_backend="numpy"),
            doc_texts=texts,
            dedup=dd,
            authority_prior=prior,
            authority_weight=1.0,
            reranker=CountingReranker(),
            rerank_top_k=20,
        )
        hits = pipe_rr.search_detailed("ozone", v0, k=2, mode=mode)
        assert len(rr_calls) == 1, (mode, rr_calls)
        assert rr_calls[0]["unique_groups"] == rr_calls[0]["n_cands"] >= 2, (mode, rr_calls)
        assert [h.doc_idx for h in hits] == [n_camp, 0], (mode, hits)
        assert hits[0].duplicate_count == 1 and hits[1].duplicate_count == n_camp
        assert hits[0].raw_score is not None and hits[1].raw_score is not None

        # Exact pins in rerank mode stay rank 1 without introducing duplicate groups.
        exact = ExactKeyIndex.from_doc_keys([None] * n_camp + [None] + [["DOC-UNIQUE-99"]] + [None] * (n_uniq - 2))
        pipe_pin = HybridRetrievalPipeline(
            dense_index=CompactRetrievalIndex(vecs, mode="fp32", cpu_backend="numpy"),
            bm25_index=BM25Index(texts, cpu_backend="numpy"),
            doc_texts=texts,
            dedup=dd,
            exact_index=exact,
            authority_prior=prior,
            authority_weight=1.0,
            reranker=CountingReranker(),
            rerank_top_k=20,
        )
        pinned_hits = pipe_pin.search_detailed("ozone DOC-UNIQUE-99", v0, k=3, mode=mode)
        assert pinned_hits[0].doc_idx == n_camp + 1 and pinned_hits[0].exact_pin
        assert len({int(dd.exemplar[h.doc_idx]) for h in pinned_hits}) == len(pinned_hits)


def test_exact_key_lookup_long_query_and_dedup_exemplar_chaining_guard():
    keys = [[f"FIQA-2019-{i:05d}"] for i in range(200)]
    keys[10] = ["42 U.S.C. § 1983"]
    keys[11] = ["AB"]  # 2-char compact key
    ex = ExactKeyIndex.from_doc_keys(keys, aliases=[(12, "http semantics", "ietf")])
    long_filler = " ".join(["rollover", "taxes", "mutual", "fund"] * 64)
    assert ex.lookup(long_filler) == []
    embedded = f"{long_filler} § 42 U.S.C. 1983 and AB plus FIQA201900042"
    got_docs = {p.doc_idx for p in ex.lookup(embedded)}
    assert got_docs == {10, 11, 42}
    assert [p.doc_idx for p in ex.lookup("http semantics", scope="ietf")] == [12]

    # Single-linkage chaining guard: J(A, B) = 36/40 = 0.90 >= 0.85, J(B, C) = 36/40 = 0.90 >= 0.85,
    # but J(A, C) = 34/42 = 0.8095 < 0.85.
    base = [f"tok{i}" for i in range(40)]
    doc_a = " ".join(base)
    doc_b = " ".join(["x0", "x1"] + base[2:])
    doc_c = " ".join(["x0", "x1"] + base[2:38] + ["y0", "y1"])
    # Mix short (<3 tok) and long docs to cover flat-buffer short+long scattering too.
    corpus = [doc_a, doc_b, doc_c, "solo", "two words"]
    res_anchored = deduplicate(corpus, jaccard_threshold=0.85, anchor_exemplar=True)
    # A and B merge, but C is below threshold vs exemplar A and must stay separate.
    assert res_anchored.exemplar[0] == res_anchored.exemplar[1] == 0
    assert res_anchored.exemplar[2] != res_anchored.exemplar[0]
    res_chained = deduplicate(corpus, jaccard_threshold=0.85, anchor_exemplar=False)
    assert res_chained.exemplar[0] == res_chained.exemplar[1] == res_chained.exemplar[2] == 0
