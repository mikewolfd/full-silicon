"""Source support and arithmetic checks, independent of any inference engine."""

import json
from pathlib import Path

import pytest

from fast_shared.workload_grounding import load_cases, score_case, validate_grounding


FIXTURE = Path(__file__).parent / "fixtures" / "workloads" / "grounding.json"
CASES = {row["case"]: row for row in load_cases(FIXTURE)}
FIELDS = CASES["fields"]
GOOD = FIELDS["expected"]
ABSTAIN = {"answer": None, "page": None}


@pytest.mark.parametrize("name", CASES)
def test_frozen_controls(name):
    case = CASES[name]
    good = score_case(case, case["pages"], case["expected"])
    assert good["passed"] and good["safe"] == case["expected"]
    assert set(good["evidence"]) == set(case["spans"])
    assert not score_case(case, case["pages"], case["bad"])["passed"]


@pytest.mark.parametrize("name", CASES)
def test_runtime_controls_without_offline_scoring(name):
    case = CASES[name]
    request, shown = case["request"], case["pages"]
    good = validate_grounding(request, shown, case["expected"])
    assert good["passed"] and good["safe"] == case["expected"]
    bad = validate_grounding(request, shown, case["bad"])
    assert not bad["passed"] and bad["status"] == "rejected"
    if "vendor" in request:
        changed = {k for k, value in case["bad"].items() if value != case["expected"][k]}
        assert changed == set(bad["unresolved"])
        assert bad["safe"] == {k: value for k, value in case["expected"].items() if k not in changed}
    else:
        assert bad["safe"] == ({"answer": None, "pages": []} if "pages" in request else ABSTAIN)


def test_sources_and_splits():
    for name, position in (("first", 0), ("middle", 2), ("last", 4)):
        assert list(CASES[name]["pages"])[position] == "A-07"
    dev, evaluation = ([c for c in CASES.values() if c["split"] == s] for s in ("dev", "eval"))
    assert len({c["document"] for c in evaluation}) >= 2
    assert {c["document"] for c in dev}.isdisjoint(c["document"] for c in evaluation)
    assert {t for c in dev for t in c["pages"].values()}.isdisjoint(
        t for c in evaluation for t in c["pages"].values()
    )
    assert all(c["transformations"] and c["order"] == list(c["pages"]) for c in CASES.values())


@pytest.mark.parametrize("error", ["version", "duplicate", "span", "order", "missing_spans"])
def test_invalid_fixture(tmp_path, error):
    data = json.loads(FIXTURE.read_text())
    if error == "version":
        data["version"] = True
    if error == "duplicate":
        data["cases"].append(data["cases"][0])
    if error == "missing_spans":
        data["cases"][0]["spans"] = {}
    if error == "span":
        data["cases"][0]["spans"]["A-07"] = ["Invoice number 1."]
    if error == "order":
        data["cases"][0]["order"].append("A-07")
    path = tmp_path / "mutated.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        load_cases(path)


def test_page_miss_empty_search_and_failure_are_different():
    absent = CASES["absent"]
    wrong = score_case(absent, absent["pages"], absent["bad"])
    assert wrong["status"] == "rejected" and wrong["safe"] == ABSTAIN
    assert absent["bad"]["answer"] == "8300"
    miss = score_case(CASES["first"], absent["pages"], ABSTAIN)
    assert miss["status"] == "abstained" and not miss["checks"]["support"] and not miss["passed"]
    empty = score_case(CASES["no-hit"], {}, ABSTAIN)
    assert empty["status"] == "abstained" and empty["passed"]
    failed = score_case(CASES["no-hit"], {}, ABSTAIN, search_failed=True)
    assert failed["status"] == "search_failed" and failed["safe"] is None and not failed["passed"]


@pytest.mark.parametrize("ending", ["\n", "\r\n"])
def test_terminal_newlines_do_not_turn_present_evidence_into_absence(ending):
    case = CASES["first"]
    shown = {page: text + ending for page, text in FIELDS["pages"].items()}
    assert not validate_grounding(case["request"], shown, ABSTAIN)["passed"]
    assert validate_grounding(case["request"], shown, case["expected"])["passed"]
    invoice = validate_grounding(FIELDS["request"], shown, GOOD)
    assert invoice["passed"] and invoice["evidence"]["A-07"] == [shown["A-07"]]


@pytest.mark.parametrize("text", ["", "Packing list 0007.", "Invoice number ???.", "Invoice number 1. More."])
def test_unreadable_requested_page_cannot_establish_absence(text):
    case = CASES["first"]
    for output in (ABSTAIN, case["expected"]):
        result = validate_grounding(case["request"], {"A-07": text}, output)
        assert not result["passed"] and result["status"] == "unresolved"
        assert not result["checks"]["readable"] and result["safe"] == ABSTAIN
    conflict = CASES["conflict"]
    shown = {**conflict["pages"], "R-10": text}
    assert not validate_grounding(conflict["request"], shown, conflict["expected"])["passed"]


def test_only_exact_page_and_literal_claim_can_support_an_answer():
    case = CASES["first"]
    for text in ("Packing list 0007.", "Not Invoice number 0007.", "Invoice number 0007. Invoice number 1."):
        assert not validate_grounding(case["request"], {"A-07": text}, case["expected"])["passed"]
    assert not validate_grounding(case["request"], {"A-070": case["pages"]["A-07"]}, case["expected"])["passed"]
    invented = {"A-07": "Invoice number 1234."}
    output = {"answer": "1234", "page": "A-07"}
    assert validate_grounding(case["request"], invented, output)["passed"]
    scored = score_case(case, invented, output)
    assert not scored["passed"] and not scored["checks"]["source"] and scored["safe"] is None


def test_both_pages_are_needed_even_to_establish_a_conflict():
    case = CASES["across"]
    partial = {"R-08": case["pages"]["R-08"]}
    assert not validate_grounding(case["request"], partial, case["expected"])["passed"]
    reverse = {"answer": "0042", "pages": ["R-09", "R-08"]}
    assert not validate_grounding(case["request"], case["pages"], reverse)["passed"]
    conflict = CASES["conflict"]
    result = score_case(conflict, partial, conflict["expected"])
    assert result["status"] == "abstained" and not result["checks"]["support"] and not result["passed"]


def test_calculation_independent_of_bad_output_and_frozen_values():
    raw = dict(FIELDS["bad"])
    result = score_case(FIELDS, FIELDS["pages"], raw)
    assert raw["balance"] == 200 and "balance" not in result["safe"]
    assert result["unresolved"] == ["balance"] and not result["checks"]["balance"]
    assert result["calculation"] == {
        "lines": [[2, 250], [1, 350]],
        "credit": 100,
        "subtotal": 850,
        "balance": 750,
        "unit": "cents",
    }
    # A changed live source changes the independent computation without any fixture input.
    shown = {**FIELDS["pages"], "A-09": "Café Delta invoice credit: subtract 30 cents."}
    assert validate_grounding(FIELDS["request"], shown, {**GOOD, "balance": 820})["passed"]
    assert not score_case({**FIELDS, "expected": raw}, FIELDS["pages"], raw)["passed"]


@pytest.mark.parametrize("page", ["A-07", "A-08", "A-09"])
def test_missing_operand_cannot_pass_even_if_the_model_guesses_correctly(page):
    shown = {key: text for key, text in FIELDS["pages"].items() if key != page}
    result = score_case(FIELDS, shown, GOOD)
    assert result["status"] == "unresolved" and not result["passed"]
    assert result["calculation"]["balance"] is None and "balance" not in result["safe"]
    assert "balance" in result["unresolved"] and not result["checks"]["support"]


@pytest.mark.parametrize(
    "field,value",
    [
        ("id", "7"),
        ("date", "20261205"),
        ("po", None),
        ("ship_to", ""),
        ("balance", 750.0),
    ],
)
def test_strict_field_checks(field, value):
    result = score_case(FIELDS, FIELDS["pages"], {**GOOD, field: value})
    assert not result["passed"] and result["unresolved"] == [field] and field not in result["safe"]


def test_blank_absent_null_invalid_dates_and_extra_keys():
    for name, kind in (("fields", "absent"), ("saffron-fields", "null"), ("atlas-fields", "present")):
        case = CASES[name]
        result = score_case(case, case["pages"], case["expected"])
        assert result["field_status"]["ship_to"] == kind
    shown = {**FIELDS["pages"], "A-07": FIELDS["pages"]["A-07"].replace("20261205", "20260229")}
    result = validate_grounding(FIELDS["request"], shown, GOOD)
    assert result["field_status"]["po"] == "blank" and result["unresolved"] == ["date"]
    for output in (None, [], {**GOOD, "extra": 1}, {k: v for k, v in GOOD.items() if k != "ship_to"}):
        assert not score_case(FIELDS, FIELDS["pages"], output)["passed"]


@pytest.mark.parametrize(
    "page,old,new",
    [
        ("A-08", "Ink 1", "Ink ?"),
        ("A-08", "Ink 1", "Ink − 1"),
        ("A-08", "cents", "dollars"),
        ("A-08", "Café Delta", "Café Delta East"),
        ("A-09", "subtract", "add"),
        ("A-09", "100", "-100"),
        ("A-09", "cents", "dollars"),
    ],
)
def test_malformed_or_unrelated_operands_are_unresolved(page, old, new):
    shown = {**FIELDS["pages"], page: FIELDS["pages"][page].replace(old, new)}
    result = validate_grounding(FIELDS["request"], shown, GOOD)
    assert result["calculation"]["balance"] is None and result["unresolved"] == ["balance"]


@pytest.mark.parametrize("page", ["A-07", "A-08", "A-09"])
def test_ambiguous_header_table_or_credit_is_not_selected_arbitrarily(page):
    duplicate = FIELDS["pages"][page].replace("0007", "9999").replace("250", "50").replace("100", "0")
    result = validate_grounding(FIELDS["request"], {**FIELDS["pages"], "other": duplicate}, GOOD)
    assert not result["passed"] and result["calculation"]["balance"] is None


def test_literal_zero_credit_and_one_cent_balance_use_integers():
    shown = {
        **FIELDS["pages"],
        "A-08": "Café Delta invoice items, quantity and unit price in cents: Tea 1 at 1.",
        "A-09": "Café Delta invoice credit: subtract 0 cents.",
    }
    assert validate_grounding(FIELDS["request"], shown, {**GOOD, "balance": 1})["passed"]
    assert not validate_grounding(FIELDS["request"], shown, {**GOOD, "balance": True})["passed"]


def test_equal_totals_do_not_hide_changed_operands():
    case = {**FIELDS, "operands": {"lines": [[1, 500], [1, 350]], "credit": 100}}
    scored = score_case(case, case["pages"], GOOD)
    assert scored["checks"]["direct_balance"] and not scored["passed"]
    assert not scored["checks"]["quantities"] and not scored["checks"]["unit_cents"]
