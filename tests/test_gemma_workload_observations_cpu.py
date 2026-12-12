"""Gemma structured responses through the outcome worker, scorer and qualification checks."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from tokenizers import AddedToken, Tokenizer, decoders, pre_tokenizers
from tokenizers.models import BPE

from fast_gemma4 import engine, speculative
from fast_gemma4.grammar import new_doc_matcher
from fast_gemma4.tokenizer import FastGemma4Tokenizer
from scripts import benchmark_outcomes as bo
from scripts.bench_lib.workload_qualification import _observed_change
from scripts.bench_lib.workloads import observed_cases, schema_sha256, validate_manifest


SCHEMA = {
    "type": "object", "properties": {"id": {"type": "string"}},
    "required": ["id"], "additionalProperties": False,
}


@pytest.fixture
def run(tmp_path, monkeypatch):
    """Use the real Gemma compiler and validator with scripted replies and no model load."""
    tokens = ["<pad>", "<eos>", "<bos>"] + sorted(pre_tokenizers.ByteLevel.alphabet())
    raw = Tokenizer(BPE(vocab={s: i for i, s in enumerate(tokens)}, merges=[]))
    raw.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    raw.decoder = decoders.ByteLevel()
    raw.add_special_tokens([AddedToken(s, special=True) for s in tokens[:3]])
    raw.save(str(tmp_path / "tokenizer.json"))
    tok = FastGemma4Tokenizer(tmp_path / "tokenizer.json")
    tok.eos_token_id = 1
    eng = object.__new__(engine.FastGemma4Engine)
    eng.model = SimpleNamespace(model_dir=tmp_path / "toy", vocab_size=tok.vocab_size,
                                new_to_old=np.arange(tok.vocab_size, dtype=np.int32))
    eng.tokenizer = tok
    eng._grammar_cache = {}
    eng.close = lambda: None
    monkeypatch.setattr(engine, "FastGemma4Engine", lambda **kw: eng)
    monkeypatch.setattr(bo, "FourBucketMemoryProbe", lambda **kw: None)
    monkeypatch.setattr(bo, "DeviceMemoryGuard", lambda: SimpleNamespace(arm=lambda: None, check=lambda: (True, None)))
    monkeypatch.setattr(bo, "_mx_sync", lambda: None)
    monkeypatch.setattr(bo, "_mx_reset_peak", lambda: None)
    monkeypatch.setattr(bo, "_memory_4bucket_dict", lambda _: {"combined_with_model_mapped_gb": 1.0})

    def generate(prompts, *, per_doc_grammars, batch_size, **kwargs):
        stats = dict(docs=len(prompts), b_slots=batch_size, peak_active_slots=batch_size, mode_used="gpu",
                     mask_fallbacks=1, completion_tokens=10,
                     slot_kv_i8=True, speculative=False, per_item_json_layout=[])
        items = []
        for i, prompt in enumerate(prompts):
            helper = per_doc_grammars[i] if per_doc_grammars else None
            _, layout = new_doc_matcher(helper, i)
            stats["per_item_json_layout"].append(layout)
            if prompt == "discard":
                continue
            answer = {"id": "wrong" if prompt == "regress" and layout == "compact" else "42"}
            text = json.dumps(answer, separators=helper.separators if helper else None)
            ids = tok.encode(text)
            accepted = helper is None or helper.validate_token_sequence(ids)
            items.append(engine.GenerationItem(text, answer, ids, 1, len(ids), True, accepted,
                                               "length" if prompt == "truncated" else "stop"))
        return engine.GenerationBatchResult(items, stats)

    eng.generate_batch = generate

    def evaluate(*flags, cases=(("ordinary", "A"),)):
        source = tmp_path / "cases.jsonl"
        rows = [
            dict(id=str(i), case=str(i), scenario="structured-extraction", subtask="invoice",
                 prompt=p, system_prompt=s, schema=SCHEMA, gold={"id": "42"}, exact_fields=["id"])
            for i, (p, s) in enumerate(cases)
        ]
        source.write_text("".join(json.dumps(row) + "\n" for row in rows))
        extra = bo._parse_extra_flags(["--categories", "7", "--external-structured-eval", str(source), *flags])
        row, = bo._run_llm_worker(
            "fast-gemma4", tier="tier1", config_label="toy", extra=extra, lock={}, cache_dir=tmp_path,
            local_files_only=True, max_items=None, smoke=False, include_unconstrained=False,
            home=tmp_path, host_mem_gb=24,
        )
        return row, vars(extra)

    return evaluate


def test_actual_layout_change_and_unchanged_gpu_reach_scorer(run):
    seen = []
    for flags, layout in (([], "fixed"), (["--mode", "gpu"], "fixed"),
                          (["--gemma-json-layout", "compact"], "compact"),
                          (["--gemma-json-layout", "flexible"], "flexible")):
        row, parsed = run(*flags, "--batch-size", "1", cases=[("regress", "A")])
        assert row["per_item_valid"] == [True]
        assert row["per_item_effective_scores"] == ([0.15] if layout == "compact" else [1.0])
        assert _observed_change(row, {"gemma_json_layout"}, parsed) == {"gemma_json_layout": layout}
        seen.append(_observed_change(row, {"mode"}, parsed))
        diag = row["diagnostics"]
        assert diag["mask_fallback_rate"] == 0.1
        assert diag["request_count"] == 1 and diag["delivery"] == "buffered"
        assert 0 < diag["first_useful_seconds"][0] <= row["wall_sec"]
    assert seen == [{"mode": "gpu"}] * 4


@pytest.mark.parametrize("width", [1, 2, 4, 8, 16])
def test_grouped_replies_deliver_together_in_original_order(run, width):
    cases = [("ordinary", "A"), ("truncated", "B")] + [("ordinary", "A")] * 16
    row, _ = run("--batch-size", str(width), cases=cases)
    diag = row["diagnostics"]
    assert diag["request_count"] == 2
    assert diag["observed_batch_size"] == width
    assert [r["peak_active_slots"] for r in diag["buffered_requests"]] == [width, 1]
    first, incomplete = diag["first_useful_seconds"]
    assert first > 0 and incomplete is None
    assert diag["per_item_first_useful_seconds"] == [first, None] + [first] * 16
    assert not row["per_item_valid"][1] and row["per_item_effective_scores"][1] == 0


def test_missing_reply_cannot_be_replaced_by_default_stop(run):
    with pytest.raises(ValueError, match="1 replies for 2 prompts"):
        run(cases=[("ordinary", "A"), ("discard", "A")])


def test_case_hashes_bind_original_rows_and_small_batches_cannot_qualify_larger_widths(run, tmp_path):
    row, parsed = run("--batch-size", "16", cases=[("a", "A"), ("b", "B"), ("é", "A")])
    diag = row["diagnostics"]
    assert diag["batch_size"] == 16 and diag["observed_batch_size"] == 2
    assert diag["json_layout"] == "fixed" and diag["buffered_requests"][0]["item_indices"] == [0, 2]
    assert _observed_change(row, {"gemma_json_layout"}, parsed) is None
    cases = list(map(json.loads, (tmp_path / "cases.jsonl").read_text().splitlines()))
    assert diag["schema_sha256"] == [schema_sha256(case["schema"]) for case in cases]
    properties = {"first": {"type": "string"}, "second": {"type": "number"}}
    assert schema_sha256({"properties": properties}) != schema_sha256({"properties": dict(reversed(properties.items()))})
    observed = list(observed_cases(row, diag["item_ids"]))
    assert [o["case"] for o in observed] == ["0", "1", "2"]
    expected = [
        dict(scenario="structured-extraction", subtask="invoice", model="toy", interface="_worker",
             route=row["benchmark"], chip="cpu", option_pair="layout", arm=arm, cycle=1, repeat=1, **item)
        for arm in ("baseline", "candidate") for item in observed
    ]
    validate_manifest({"cases": cases, "expected": expected})
    cases[2]["prompt"] = "changed"
    with pytest.raises(ValueError, match="case_sha256 differs"):
        validate_manifest({"cases": cases, "expected": expected})


@pytest.mark.parametrize("width", [1, 2, 4, 8, 16])
def test_real_slot_refills_observe_cache_and_occupancy(monkeypatch, width):
    # Stop on the first token so a single call admits 19 documents in several waves.
    monkeypatch.setattr(speculative, "mx", SimpleNamespace(eval=lambda *args: None))
    admitted = []

    def prefill(docs, slots, *_args, **_kwargs):
        admitted.extend(doc[0] for doc in docs)
        return None, np.ones(len(slots)), list(map(len, docs))

    model = SimpleNamespace(
        new_to_old=np.arange(2),
        make_slot_cache=lambda *a, **kw: {"kv_i8": False},
        prefill_slots_lazy_lg=prefill,
    )
    result = speculative.run_decode_rolling(
        model, frozenset({1}), None, {}, [[i] for i in range(19)], b_slots=width, kv_i8=True,
    )
    assert result["peak_active_slots"] == result["b_slots"] == width
    assert sorted(admitted) == list(range(19))
    assert result["slot_kv_i8"] is False
    assert result["ane_covered_tokens"] == 0
    assert result["per_item_json_layout"] == [None] * 19


def test_stale_missing_or_mixed_observations_do_not_verify():
    stats = dict(docs=2, mode_used="gpu", kv_i8=True, speculative=True, speculative_backend="mtp",
                 mtp_proposed=0, per_item_json_layout=["fixed", "compact"])
    assert bo._gemma_batch_options(stats, 2, True) == {"mode": "gpu"}
    assert bo._gemma_batch_options(stats, 1, True) == {}
    assert bo._gemma_batch_options(dict(stats, two_pass_thinking=True), 2, True) == {}
    stats.update(per_item_json_layout=["fixed", "fixed"], slot_kv_i8=False, mtp_proposed=3)
    applied = bo._gemma_batch_options(stats, 2, False)
    assert applied == dict(mode="gpu", kv_i8=False, no_kv_i8=True, mtp_drafter=True)
    row = {"diagnostics": {"effective_options": bo._gemma_batch_options(stats, 2, True)}}
    assert _observed_change(row, {"gemma_json_layout"}, {"gemma_json_layout": "compact"}) is None
