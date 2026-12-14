"""Exercise qualification on the same Parquet and JSONL inputs as the public scorer."""

import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from fast_shared.outcome_eval import hub_loader
from fast_shared.outcome_eval.structured import evaluate_structured_extraction
from scripts.bench_lib import observations


def _liquidai(root, gold, **source):
    path = root / "liquidai_extraction" / "test_unseen.parquet"
    path.parent.mkdir(exist_ok=True)
    rows = [
        dict(id=k, document=f"invoice {k}", schema='{"type":"object","required":["amount"]}',
             extraction=gold, **source)
        for k in ("a", "b")
    ]
    pq.write_table(pa.Table.from_pylist(rows), path)
    lock = {"datasets": {"liquidai_extraction": {"tier1": {}}}}
    return hub_loader.load_liquidai_extraction(cache_dir=root, local_files_only=True, lock=lock, max_items=2)


def _bfcl(root, answers, **source):
    folder = root / "bfcl_v3"
    folder.mkdir(exist_ok=True)
    questions = [dict(id=k, question=[[{"content": k}]], **source) for k in ("a", "b")]
    (folder / "questions").write_text("\n".join(map(json.dumps, questions)))
    (folder / "answers").write_text(answers)
    splits = {"simple": {"questions": "questions", "answers": "answers"}}
    lock = {"datasets": {"bfcl_v3": {"tier1": {}, "splits": splits}}}
    return hub_loader.load_bfcl_v3(cache_dir=root, local_files_only=True, lock=lock)


def test_exact_reference_survives_public_decoding_and_changes_case_hashes(tmp_path):
    exact = '{"amount":45.00000000000000001}'
    rounded = '{"amount":45.0}'
    rows = _liquidai(tmp_path, exact)
    ordinary = _liquidai(tmp_path, rounded)
    assert rows[0]["extraction"] == ordinary[0]["extraction"] == {"amount": 45.0}
    assert "extraction_json" not in ordinary[0]
    assert evaluate_structured_extraction(rows, [rounded, exact])["grounded_field_f1"] == 1.0
    assert observations.critical_cases(rows, [rounded, exact], [], []) == {"liquidai_extraction": [rows[0]["id"]]}
    assert observations.critical_cases(ordinary, [rounded, exact], [], []) == {"liquidai_extraction": [rows[1]["id"]]}
    assert observations.fingerprint(rows) != observations.fingerprint(ordinary)
    assert observations.qwen4_cases(rows, [], ["a", "b"])["case_sha256"] != (
        observations.qwen4_cases(ordinary, [], ["a", "b"])["case_sha256"]
    )


@pytest.mark.parametrize("gold", ['{"x":{"amount":4500,"amount":45}}', '{"amount":NaN}', '{"amount":1e400}', "null"])
def test_ambiguous_or_malformed_extraction_reference_fails_closed(tmp_path, gold):
    with pytest.raises(ValueError):
        _liquidai(tmp_path, gold)


_ANSWER = '{"id":"a","ground_truth":[{"pay":{"amount":[45.0]}}]}'
_ANSWERS = _ANSWER + "\n" + _ANSWER.replace('"a"', '"b"')


@pytest.mark.parametrize("answers", [
    _ANSWERS.replace("45.0", "45.00000000000000001"),
    _ANSWERS.replace('"amount":', '"amount":[4500],"amount":'),
    _ANSWERS.replace("45.0", "NaN"),
    _ANSWERS + "\n" + _ANSWER,
    _ANSWERS.replace('[{"pay":{"amount":[45.0]}}]', 'null'),
])
def test_lossy_ambiguous_or_missing_tool_reference_fails_closed(tmp_path, answers):
    with pytest.raises(ValueError, match="reference"):
        _bfcl(tmp_path, answers)


@pytest.mark.parametrize("field", ["source_id", "document_id", "template_id"])
def test_loaders_preserve_explicit_source_even_when_it_matches_case_id(tmp_path, field):
    extraction = _liquidai(tmp_path, '{"amount":45}', **{field: "a"})
    tools = _bfcl(tmp_path, _ANSWERS, **{field: "a"})
    record = observations.case_identity("a", "cat4", "mlx", "on", liquidai_extraction=extraction, bfcl_v3=tools)
    assert record["source_ids"] == ["liquidai_extraction/a"] * 2 + ["bfcl_v3/a"] * 2
    assert all(row[field] == "a" for row in extraction + tools)
