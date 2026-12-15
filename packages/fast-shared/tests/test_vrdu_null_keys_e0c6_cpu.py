"""Pure-CPU regression tests for `fs-e0c6`: VRDU null-key preservation in `normalize_vrdu_parse` / `evaluate_vrdu`."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from fast_shared.outcome_eval.hub_loader import build_vrdu_schema, load_vrdu
from fast_shared.outcome_eval.ocr import evaluate_vrdu, normalize_vrdu_parse
from fast_shared.outcome_eval.structured import validate_against_jsonschema


def _ad_buy_meta() -> dict[str, Any]:
    return {
        "entity_name_to_match_func": {
            "advertiser": "GeneralStringMatch",
            "gross_amount": "PriceMatch",
            "flight_from": "DateMatch",
            "product": "GeneralStringMatch",
            "channel": "GeneralStringMatch",
            "sub_amount": "PriceMatch",
        },
        "entity_appearance_pattern": {
            "advertiser": "unrepeated",
            "gross_amount": "unrepeated",
            "flight_from": "unrepeated",
            "product": "unrepeated",
            "channel": "line_item",
            "sub_amount": "line_item",
        },
    }


def _registration_meta() -> dict[str, Any]:
    return {
        "entity_name_to_match_func": {
            "file_date": "DateMatch",
            "registrant_name": "GeneralStringMatch",
            "registration_num": "NumericalStringMatch",
            "signer_title": "GeneralStringMatch",
        },
        "entity_appearance_pattern": {
            "file_date": "unrepeated",
            "registrant_name": "unrepeated",
            "registration_num": "unrepeated",
            "signer_title": "unrepeated",
        },
    }


def _materialize_oracle_json(gt_parse: dict[str, Any], schema: dict[str, Any]) -> str:
    """Emit schema-compliant oracle JSON with explicit `null` for absent required fields."""
    props = schema.get("properties") or {}
    obj: dict[str, Any] = {}
    for k in schema.get("required") or []:
        if k in gt_parse:
            obj[k] = gt_parse[k]
        elif props.get(k, {}).get("type") == "array":
            obj[k] = []
        else:
            obj[k] = None
    return json.dumps(obj, ensure_ascii=False)


def test_normalize_vrdu_parse_preserve_null_keys_and_all_null_line_items_hazard_cpu() -> None:
    meta = _ad_buy_meta()
    raw = {
        "advertiser": "Acme PAC",
        "gross_amount": "($42.5)",
        "flight_from": None,
        "product": "   ",
        "line_items": [
            {"channel": "KMSP", "sub_amount": None},
            {"channel": None, "sub_amount": None},
            {"channel": "", "sub_amount": "  "},
        ],
    }

    kept = normalize_vrdu_parse(raw, meta, preserve_null_keys=True)
    assert kept["advertiser"] == "Acme PAC"
    assert kept["gross_amount"] == "-42.50"
    assert "flight_from" in kept and kept["flight_from"] is None
    assert "product" in kept and kept["product"] is None
    # Hazard #1: all-null / blank line_items rows MUST be dropped while partial non-null rows keep null leaves.
    assert kept["line_items"] == [{"channel": "KMSP", "sub_amount": None}]
    assert validate_against_jsonschema(kept, build_vrdu_schema(meta)) is True

    stripped = normalize_vrdu_parse(raw, meta, preserve_null_keys=False)
    assert "flight_from" not in stripped
    assert "product" not in stripped
    assert stripped["line_items"] == [{"channel": "KMSP"}]


def test_evaluate_vrdu_oracle_null_keys_and_schema_enforcement_cpu() -> None:
    ad_meta = _ad_buy_meta()
    ad_schema = build_vrdu_schema(ad_meta)
    reg_meta = _registration_meta()
    reg_schema = build_vrdu_schema(reg_meta)

    ad_items = [
        {
            "id": "ad-partial",
            "schema": ad_schema,
            "meta": ad_meta,
            "gt_parse": {
                "advertiser": "Acme Civic PAC",
                "gross_amount": "$1,250.00",
                "line_items": [{"channel": "KMSP"}],
            },
        },
        {
            "id": "ad-empty-page",
            "schema": ad_schema,
            "meta": ad_meta,
            "gt_parse": {"line_items": []},
        },
    ]
    reg_items = [
        {
            "id": "reg-partial",
            "schema": reg_schema,
            "meta": reg_meta,
            "gt_parse": {
                "file_date": "23rd day of March -1962",
                "registrant_name": "Civic Group LLP",
            },
        },
        {
            "id": "reg-empty-page",
            "schema": reg_schema,
            "meta": reg_meta,
            "gt_parse": {},
        },
    ]

    # 1. Honest schema-compliant oracle emitting `null` for absent required fields MUST score 1.0000.
    ad_oracle_preds = [
        json.dumps(
            {
                "advertiser": "Acme Civic PAC",
                "gross_amount": "1250",
                "flight_from": None,
                "product": None,
                "line_items": [{"channel": "KMSP", "sub_amount": None}],
            }
        ),
        json.dumps(
            {
                "advertiser": None,
                "gross_amount": None,
                "flight_from": None,
                "product": None,
                # Hazard #1: all-null placeholder row vs gold=[] must not break Hungarian F1.
                "line_items": [{"channel": None, "sub_amount": None}],
            }
        ),
    ]
    ev_ad = evaluate_vrdu(ad_items, ad_oracle_preds)
    assert ev_ad["valid_schema_rate"] == pytest.approx(1.0)
    assert ev_ad["grounded_field_f1"] == pytest.approx(1.0)
    assert ev_ad["anls"] == pytest.approx(1.0)

    reg_oracle_preds = [
        json.dumps(
            {
                "file_date": "1962-03-23",
                "registrant_name": "Civic Group LLP",
                "registration_num": None,
                "signer_title": None,
            }
        ),
        json.dumps(
            {
                "file_date": None,
                "registrant_name": None,
                "registration_num": None,
                "signer_title": None,
            }
        ),
    ]
    ev_reg = evaluate_vrdu(reg_items, reg_oracle_preds)
    assert ev_reg["valid_schema_rate"] == pytest.approx(1.0)
    assert ev_reg["grounded_field_f1"] == pytest.approx(1.0)
    assert ev_reg["anls"] == pytest.approx(1.0)

    # 2. Missing a required key MUST score valid_schema_rate == 0.0000.
    missing_req = json.dumps(
        {
            "file_date": "1962-03-23",
            "registrant_name": "Civic Group LLP",
            "registration_num": None,
            # `signer_title` genuinely omitted!
        }
    )
    ev_miss = evaluate_vrdu([reg_items[0]], [missing_req])
    assert ev_miss["valid_schema_rate"] == pytest.approx(0.0)
    assert ev_miss["grounded_field_f1"] == pytest.approx(0.0)

    # 3. Extra key (both non-null AND null) MUST fail additionalProperties=False -> 0.0000.
    for extra_val in ("unexpected", None):
        extra_pred = json.dumps(
            {
                "file_date": "1962-03-23",
                "registrant_name": "Civic Group LLP",
                "registration_num": None,
                "signer_title": None,
                "hallucinated_extra": extra_val,
            }
        )
        ev_extra = evaluate_vrdu([reg_items[0]], [extra_pred])
        assert ev_extra["valid_schema_rate"] == pytest.approx(0.0)
        assert ev_extra["grounded_field_f1"] == pytest.approx(0.0)

    # 4. Non-null hallucination on an absent field still lowers grounded_field_f1 (0 shift on non-null scoring).
    halluc_pred = json.dumps(
        {
            "file_date": "1962-03-23",
            "registrant_name": "Civic Group LLP",
            "registration_num": "9999",
            "signer_title": None,
        }
    )
    ev_hal = evaluate_vrdu([reg_items[0]], [halluc_pred])
    assert ev_hal["valid_schema_rate"] == pytest.approx(1.0)
    assert ev_hal["grounded_field_f1"] == pytest.approx(2.0 / 3.0)


@pytest.mark.parametrize("dataset_key", ["vrdu_ad_buy", "vrdu_registration"])
def test_evaluate_vrdu_live_tier2_cached_oracle_100pct_cpu(dataset_key: str) -> None:
    """When local Tier-2 VRDU cache exists, 100%-oracle emitting null keys scores 1.0000 across all n=100 pages."""
    cache_root = Path.home() / ".cache" / "fast-silicon" / "outcome-benchmarks"
    if not (cache_root / dataset_key).is_dir():
        pytest.skip(f"Local VRDU cache not populated for {dataset_key}")
    try:
        items = load_vrdu(dataset_key, tier="tier2", download_pdfs=False, local_files_only=True)
    except Exception as exc:
        pytest.skip(f"Local VRDU Tier-2 lockfile unavailable for {dataset_key}: {exc}")
    assert len(items) == 100
    oracle_preds = [_materialize_oracle_json(item["gt_parse"], item["schema"]) for item in items]
    ev = evaluate_vrdu(items, oracle_preds)
    assert ev["valid_schema_rate"] == pytest.approx(1.0)
    assert ev["grounded_field_f1"] == pytest.approx(1.0)
    assert ev["anls"] == pytest.approx(1.0)
