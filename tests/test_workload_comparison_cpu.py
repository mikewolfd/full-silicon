"""Functional checks for source selection and setting evidence. No model loads."""

from hashlib import sha256
import json
from types import SimpleNamespace

import pytest

from fast_gemma4 import cli
from fast_gemma4.engine import FastGemma4Engine
from scripts import check_workload_grounding as check

ALL = check.load_cases(check.FIXTURE)
CASES = {c["case"]: c for c in ALL}
DENSE = check.FIXTURE.with_name("grounding-local-rag.json")
DIGEST = sha256(check.FIXTURE.read_bytes()).hexdigest()


def test_frozen_schedule_and_source_selection():
    check.check_controls(ALL)
    ranks = check.load_rankings(DENSE, ALL, DIGEST)
    assert ranks["source_revision"].startswith("ed0ec92e")
    assert len(list(check.schedule(ALL, True))) == 121
    assert len(list(check.schedule(ALL, False))) == 99
    assert check.retrieve(CASES["absent"], "scope", None) == []
    assert check.retrieve(CASES["first"], "dense", ranks)[0] == "A-07"
    assert check.retrieve(CASES["first"], "keyword", None)
    assert check.retrieve(CASES["across"], "scope", None) == [
        p for p in CASES["across"]["pages"] if p in CASES["across"]["request"]["pages"]
    ]
    with pytest.raises(ValueError, match="fixture"):
        check.load_rankings(DENSE, ALL, "wrong")
    with pytest.raises(ValueError, match="IDs"):
        check.load_rankings(DENSE, ALL[1:], DIGEST)


@pytest.mark.parametrize(
    "key",
    ["rankings", "source_revision", "prefix", "filter", "weights_sha256", "index"],
)
def test_changed_retrieval_evidence_is_refused(tmp_path, key):
    data = json.loads(DENSE.read_text())
    if key == "rankings":
        data[key]["first"].reverse()
    else:
        data[key] = "different"
    path = tmp_path / "rank.json"
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    with pytest.raises(ValueError, match="retrieval evidence"):
        check.load_rankings(path, ALL, DIGEST)


def test_gold_cannot_mask_broken_runtime_validator(monkeypatch):
    monkeypatch.setattr(
        check,
        "validate_grounding",
        lambda request, pages, output: dict(passed=True, safe=output),
    )
    with pytest.raises(ValueError, match="Runtime failed.*bad"):
        check.check_controls(ALL)


def measure(
    case,
    setting="native",
    route="full",
    parsed=None,
    finish="stop",
    observed=None,
    k=None,
):
    spec = dict(case=case["case"], setting=setting, route=route, k=k)
    args = cli.build_parser().parse_args(["generate", *check.SETTINGS[setting]])
    result = SimpleNamespace(
        prompt_tokens=20,
        completion_tokens=10,
        text=json.dumps(parsed),
        parsed=parsed,
        generation_settings=observed or {},
        finish_reason=finish,
        valid_schema=True,
    )
    engine = SimpleNamespace(generate=lambda *a, **kw: result)
    return spec, {**check.measure(engine, args, case, spec, None), "checkpoint": "abc"}


def test_search_failure_empty_search_and_unfinished_outputs_are_distinct():
    case = CASES["absent"]
    _, empty = measure(case, route="scope", parsed=case["expected"])
    assert empty["search"] == "empty" and empty["passed"]
    _, failed = measure(case, route="invalid", parsed=case["expected"])
    assert failed["search"] == "failed" and not failed["passed"]
    assert failed["validation"]["safe"] is None
    _, cut = measure(case, parsed=case["expected"], finish="length")
    assert not cut["passed"] and cut["validation"]["safe"] is None


def test_missed_field_and_type_change_remain_visible_even_when_both_fail():
    case = CASES["fields"]
    good = case["expected"]
    a = measure(case, parsed={**good, "po": "wrong"}, observed={"json_layout": "fixed"})
    b = measure(
        case,
        "compact",
        parsed={**good, "balance": float(good["balance"]), "id": "wrong"},
        observed={"json_layout": "compact"},
    )
    summaries = check.reports([a[0], b[0]], [a[1], b[1]])
    stats = summaries["settings"]["compact"]
    assert (
        stats["both_failed"]
        == stats["changed_values"]
        == stats["change_observed"]
        == ["fields"]
    )
    assert stats["fields_lost"] == ["fields.id", "fields.balance"]
    assert stats["fields_gained"] == ["fields.po"]
    assert check.fingerprint({"a": 1}) != check.fingerprint({"a": 1.0})


def test_reports_require_complete_consistent_pairs():
    case = CASES["first"]
    a, ref = measure(case, parsed=case["expected"])
    b, row = measure(case, "compact", parsed=case["bad"])
    stats = check.reports([a, b], [ref, row])["settings"]["compact"]
    assert stats["lost"] == stats["missing_observations"] == ["first"]
    for rows in ([row], [row, ref], [ref, ref]):
        with pytest.raises(ValueError):
            check.reports([a, b], rows)
    for key in ("input_sha256", "checkpoint", "split", "scenario", "document"):
        with pytest.raises(ValueError, match=key):
            check.reports([a, b], [ref, {**row, key: "different"}])
        with pytest.raises(ValueError, match=key):
            check.reports([a, b], [{**ref, key: None}, {**row, key: None}])
    assert check.reports([a, b], [ref, {**row, "error": "failed"}])["settings"][
        "compact"
    ]["unverified"]


def test_only_observed_feature_counts():
    ref = {"observed": {"mode_used": "gpu", "slot_kv_i8": True}}
    assert check.observed_change(ref, {**ref, "setting": "gpu"}) == "same_observations"
    row = {"setting": "cache-off", "observed": {"kv_i8": False, "slot_kv_i8": True}}
    assert check.observed_change(ref, row) == "request_not_applied"
    del row["observed"]["slot_kv_i8"]
    assert check.observed_change(ref, row) == "missing_observations"
    row["observed"]["slot_kv_i8"] = False
    assert check.observed_change(ref, row) == "change_observed"


def test_single_response_exposes_only_unambiguous_observations():
    stats = {"slot_kv_i8": False, "kv_i8": True, "per_item_json_layout": ["compact"]}
    batch = SimpleNamespace(items=[SimpleNamespace()], stats=stats)
    engine = SimpleNamespace(generate_batch=lambda *a, **kw: batch)
    settings = FastGemma4Engine.generate(engine, "question").generation_settings
    assert settings == {"slot_kv_i8": False, "kv_i8": True, "json_layout": "compact"}
    stats["two_pass_thinking"] = True
    assert FastGemma4Engine.generate(engine, "question").generation_settings == {
        "two_pass_thinking": True
    }
