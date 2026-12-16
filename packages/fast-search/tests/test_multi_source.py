"""Failure probes for the multi-source benchmark."""

from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from multi_source_score import judge

DOCS = ["East is red", "West is blue", "red blue"]
GOLD = [dict(source=0, answer="red", offset=8), dict(source=1, answer="blue", offset=8)]


def row(**changes):
    reply = dict(answer="red", source=1, answer2="blue", source2=2)
    reply.update(changes)
    return dict(valid=True, ids=[0, 1, 2], reply=reply)


def test_claim_and_source():
    assert judge(DOCS, GOLD, row())["supported"]
    for change in (
        dict(source=2, source2=1),
        dict(source2=3),
        dict(source2=0),
        dict(source=True),
        dict(source=4),
        dict(answer="re"),
        dict(answer2="red"),
    ):
        assert not judge(DOCS, GOLD, row(**change))["supported"]
    assert judge(DOCS, GOLD, row(source2=3))["exact"]
    with pytest.raises(ValueError):
        judge(DOCS, [dict(GOLD[0], offset=7)], row())
    with pytest.raises(ValueError):
        judge(DOCS, GOLD, dict(row(), ids=[0, 0, 2]))


def test_abstention():
    missing = [dict(source=None, answer="gold", offset=0)]
    blank = row(answer="", source=0, answer2="", source2=0)
    result = judge(DOCS, missing, blank)
    assert result["abstained"] and not result["covered"] and not result["supported"]
    for bad in (dict(blank, valid=False), row(), row(answer="", source2=0, answer2="")):
        scored = judge(DOCS, missing, bad)
        assert not scored["abstained"] and not scored["exact"]
    assert not result["claims"][0]["supported"]
    assert not result["claims"][0]["correct_source"]


def test_direct_lookup_and_easy_query_bypass():
    from multi_source import ARMS, Search

    search = Search(["Aster runs", "Aster walks", "valley", "Juniper dances"])
    assert search.lookup("Where is Aster?") is None
    assert search.lookup("Where is Juniper?") == 3
    for arm in ARMS:
        assert search.rank(["Where is Juniper?"], [0, 1, 2, 3], arm) == dict(
            ids=[0, 1, 2], trace=[]
        )
    result = search.rank(
        ["Where is Aster?", "Where is Juniper?"], [0, 1, 2, 3], "lookup"
    )
    assert result == dict(ids=[0, 3, 1], trace=["lookup"])


def test_literal_split_only_after_failed_rerank():
    from multi_source import Search

    search = Search(["forest", "forest", "forest", "marsh cattail"])
    parts = ["forest", "marsh cattail"]
    rank = [0, 1, 2, 3]
    assert search.rank(parts, rank, "lookup")["ids"] == [0, 1, 2]
    assert search.rank(parts, rank, "split") == dict(ids=[0, 3, 1], trace=["rerank"])
    assert search.rank(parts, rank[:3], "split") == dict(
        ids=[0, 3, 1], trace=["rerank", "split"]
    )


def test_legal_span_requires_every_character_from_the_right_file():
    from multi_source_score import coverage

    spans = [("a", 0, 10), ("a", 10, 20), ("b", 10, 20), ("a", 20, 30)]
    ref = [("a", 7, 13)]
    assert coverage("LegalBench", ref, [0, 1, 2], spans)["covered"]
    assert not coverage("LegalBench", ref, [0, 2, 3], spans)["covered"]


def test_generated_evaluation_keeps_raw_and_scored_validity():
    import json
    from hashlib import sha256

    from multi_source_score import evaluate

    driver = Path(__file__).resolve().parents[1] / "benchmarks/multi_source.py"
    raw = json.dumps({"unseen": dict(docs=DOCS, questions=[["East?"]] * 16)}).encode()
    gold = {"unseen": [[dict(GOLD[0], question="East?")]] * 16}
    # Both rows satisfy the generation schema. The second invents an extra answer.
    rows = [row() if i % 2 else row(answer2="", source2=0) for i in range(16)]
    arms = ("one", "lookup", "rerank", "split")
    batches = [
        dict(
            dataset="unseen",
            requested=b,
            admitted=b,
            active=b,
            rep=rep,
            arm=arm,
            start=start,
            rows=rows[start : start + b],
            elapsed=1.0,
        )
        for b in (1, 2, 4, 8, 16)
        for rep, order in enumerate((arms, arms[::-1]))
        for arm in order
        for start in range(0, 16, b)
    ]
    result = dict(
        inputs=sha256(raw).hexdigest(),
        driver=sha256(driver.read_bytes()).hexdigest(),
        batches=batches,
    )
    cases, timings = evaluate(raw, gold, result, True)
    assert len(cases) == 640 and len(timings) == 40
    assert all(c["raw_valid"] for c in cases)
    assert all(c["valid"] == c["supported"] == (c["index"] % 2 == 0) for c in cases)
    assert rows[1]["valid"] is True
    from multi_source_score import summarize

    gold["unseen"][0] = [dict(GOLD[0], question="East?", source=None)]
    rows[0].update(row(answer="", source=0, answer2="", source2=0))
    rows[2].update(row(answer="East is red", source=1, answer2="", source2=0))
    cases, timings = evaluate(raw, gold, result, True)
    assert all(t["correct_per_s"] * t["seconds"] == 6 for t in timings)
    assert all(t["correct_abstentions_per_s"] * t["seconds"] == 1 for t in timings)
    for entry in summarize(cases):
        if entry["dataset"] == "unseen.absent":
            assert entry["correct_abstention"] == 1 and not entry["supported"]
        else:
            assert entry["contains"] == 7 and entry["supported"] == 6


def test_rerank_can_recover_third_passage_displaced_by_lookup():
    from multi_source import Search

    search = Search(["meadow", "valley", "marsh cattail", "Juniper"])
    parts = ["Juniper", "marsh cattail"]
    order = [0, 1, 2, 3]
    assert search.rank(parts, order, "lookup")["ids"] == [0, 3, 1]
    for arm in ("rerank", "split"):
        assert search.rank(parts, order, arm) == dict(
            ids=[0, 3, 2], trace=["lookup", "rerank"]
        )


def test_span_containment_requires_a_copy_from_the_correct_source():
    longer = judge(DOCS, GOLD, row(answer="East is red"))
    assert longer["contains"] and not longer["supported"]
    assert not judge(DOCS, GOLD, row(answer="almost red"))["contains"]
    assert not judge(DOCS, GOLD, row(answer="red blue", source=3))["contains"]
    blank = row(answer="", source=0, answer2="", source2=0)
    assert not judge(DOCS, GOLD, blank)["correct_abstention"]
    missing = [dict(source=None, answer="not supplied", offset=0)]
    assert judge(DOCS, missing, blank)["correct_abstention"]


def test_split_requires_a_subject_after_the_conjunction():
    from multi_source import parts_of, subjects

    assert not parts_of(
        ["Does Country A require us to destroy or return Secret Information?"]
    )
    parts = parts_of(["Were Scott Derrickson and Ed Wood of the same nationality?"])
    assert subjects(parts[0]) == ["scott derrickson"]
    assert subjects(parts[1]) == ["ed wood"]


def test_only_annotated_occurrence_counts():
    docs = ["red; redacted; red apple", "b", "c"]
    ref = [dict(source=0, answer="red", offset=0)]
    for answer in ("redacted", "red apple", "re"):
        assert not judge(docs, ref, row(answer=answer, answer2="", source2=0))[
            "contains"
        ]
    ref[0]["offset"] = 15
    assert judge(docs, ref, row(answer="red apple", answer2="", source2=0))["contains"]


def test_ambiguous_or_needs_a_comparison_cue():
    from multi_source import parts_of, subjects

    assert not parts_of(
        ["Does Country A protect Confidential Information or Trade Secrets?"]
    )
    assert parts_of(["Is the Empire State Building or the Eiffel Tower older?"])
    assert subjects("Has Scott Derrickson directed films?") == ["scott derrickson"]
    assert parts_of(["Who was born first Phyllis Diller or Tina Fey?"])
    assert parts_of(["Which team won more games, East or West?"])
    assert not parts_of(
        [
            "Does the agreement between Aster and Juniper include a right of first refusal?"
        ]
    )


def test_archived_generation_requires_matching_driver_and_prefixes(tmp_path):
    import json
    from hashlib import sha256
    from multi_source_score import evaluate

    questions = [["East?"]] * 17
    raw = json.dumps({"unseen": dict(docs=DOCS, questions=questions)}).encode()
    gold = {"unseen": [[dict(GOLD[0], question="East?")]] * len(questions)}
    arms = ("one", "lookup", "rerank", "split")
    batches = [
        dict(
            dataset="unseen",
            requested=b,
            admitted=n,
            active=n,
            rep=rep,
            arm=arm,
            start=i,
            rows=[row(answer2="", source2=0)] * n,
            elapsed=1,
        )
        for b in (1, 2, 4, 8, 16)
        for rep, order in enumerate((arms, arms[::-1]))
        for arm in order
        for i in range(0, 17, b)
        for n in [min(b, 17 - i)]
    ]
    current = Path(__file__).resolve().parents[1] / "benchmarks/multi_source.py"
    result = dict(
        inputs=sha256(raw).hexdigest(),
        driver=sha256(current.read_bytes()).hexdigest(),
        batches=batches,
    )
    assert len(evaluate(raw, gold, result, True)[0]) == 17 * 40
    result["batches"] = [x for x in batches if x["requested"] == 16 or x["start"] < 16]
    with pytest.raises(ValueError, match="incomplete"):
        evaluate(raw, gold, result, True)
    old = tmp_path / "archived.py"
    old.write_bytes(b"old generation driver")
    result["driver"] = sha256(old.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="stale"):
        evaluate(raw, gold, result, True)
    cases, timing = evaluate(raw, gold, result, True, legacy_driver=old)
    assert len(cases) == (4 * 16 + 17) * 8
    assert all(t["n"] == (17 if t["requested"] == 16 else 16) for t in timing)
    old.write_bytes(b"changed")
    with pytest.raises(ValueError, match="stale"):
        evaluate(raw, gold, result, True, legacy_driver=old)
