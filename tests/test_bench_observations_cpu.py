from types import SimpleNamespace

import pytest

from scripts.bench_lib import observations


def test_identity_matches_score_order_and_source_groups():
    record = observations.case_identity(
        "baseline", "cat3", "mlx", "none",
        ifbench_test=[{"id": 0, "document_id": 1}, {"id": 2, "document_id": 1}],
        ifeval=[], math_500=[{"id": "c"}, {}],
    )
    assert record["item_ids"] == ["0", "2", "c", ""]
    assert record["source_ids"] == ["ifbench_test/1", "ifbench_test/1", "math_500/c", ""]
    assert record["slice_ids"] == ["ifbench_test", "ifbench_test", "math_500", "math_500"]
    assert record["arm_label"] == "baseline"


@pytest.mark.parametrize("left,right", [("e8", "l5"), ("e8", "xort"), ("l5", "xort")])
def test_overlay_collision_before_construction(monkeypatch, left, right):
    monkeypatch.setattr(observations, "_discover_layers", lambda *_: [10])
    with pytest.raises(ValueError, match="conflicting"):
        observations.load_checked_qwen4(
            lambda **_: pytest.fail("model loaded"), {f"{c}_dir": c for c in (left, right)}
        )


def test_realized_layer_sets_must_match_even_after_successful_load(monkeypatch):
    layers = {"l5": [0], "xort": [1, 2], "e8": [3]}
    monkeypatch.setattr(observations, "_discover_layers", lambda codec, _: layers[codec])
    model = SimpleNamespace(_e8_load_stats={"loaded_e8_layers": [3]},
                            _l5_load_stats={"loaded_l5_layers": [0]})
    closed = []
    engine = SimpleNamespace(model=model, _xort_installed_layers=[2, 1], close=lambda: closed.append(True))
    options = {f"{codec}_dir": codec for codec in layers}
    _, installed = observations.load_checked_qwen4(lambda **_: engine, options)
    assert installed == layers
    engine._xort_installed_layers = [2]
    with pytest.raises(ValueError, match="mismatch"):
        observations.load_checked_qwen4(lambda **_: engine, options)
    assert closed == [True]


def test_critical_substitutions_by_case():
    ids = observations.critical_cases(
        [{"extraction": {"total": 3}, "id": str(i)} for i in range(4)],
        ['{"total": 3}', '{"total": 4}', '{}', '{"total": 3, "id": "F"}'],
        [{"id": "bad", "split": "irrelevance"}, {"id": "ok", "split": "irrelevance"}],
        ['{"tool_calls":[{"name":"buy","arguments":{}}]}', '{"tool_calls":[]}'],
    )
    assert ids == {"liquidai_extraction": ["1", "3"], "bfcl_v3": ["bad"]}


def test_exact_peak_includes_close_and_requires_combined_probe():
    metric = "peak_combined_with_model_mapped_bytes"
    rows = [{"memory_4bucket_gb": {metric: 19_200_000_001, "mapped_available": True}}]
    observations.record_peaks(rows, 17_000_000_000)
    assert rows[0]["peak_bytes"] == 19_200_000_001
    observations.record_peaks(rows, 19_200_000_002)
    assert rows[0].pop("peak_bytes") == 19_200_000_002
    rows[0]["memory_4bucket_gb"]["mapped_available"] = False
    observations.record_peaks(rows, 19_200_000_002)
    assert "peak_bytes" not in rows[0]


@pytest.mark.parametrize("update,reason", [
    ({}, None), ({"used_bytes": 201}, "swap_growth"), ({"used_bytes": -1}, "pressure_invalid"),
    ({"swapouts": 10, "used_bytes": 100}, "paging_activity"), ({"pageouts": 8}, "pressure_counter_reset"),
    ({"pageouts": True}, "pressure_invalid"), ({"swapouts": "0"}, "pressure_invalid"),
])
def test_pressure_counter_validity(update, reason):
    from scripts.bench_lib import pressure

    start = {"used_bytes": 200, "pageouts": 9, "swapouts": 9}
    assert pressure.assess({"start": start, "end": {**start, **update}})[1] == reason


def test_pressure_endpoint_failure(monkeypatch):
    from scripts.bench_lib import pressure

    samples = iter([{"used_bytes": 0, "swapouts": 0, "pageouts": 0}, None])
    monkeypatch.setattr(pressure, "sample", lambda: next(samples))
    with pressure.window(True) as data:
        assert data["start"]["used_bytes"] == 0
    assert pressure.assess(data) == (None, "pressure_invalid")


def test_duplicate_documents_share_one_source():
    ids = observations.case_identity("a", "cat4", "mlx", "on",
                                     extraction=[{"id": i, "document": "same"} for i in (1, 2)])
    assert len(set(ids["source_ids"])) == 1


def test_packed_layer_replacement_changes_fingerprint(tmp_path):
    import hashlib
    import json
    from scripts.bench_lib import strict

    root = tmp_path / "e8"
    root.mkdir()
    layer = root / "test.safetensors"
    layer.write_bytes(b"original")
    (root / "e8_manifest.json").write_text(json.dumps({"layer_files": {"0": layer.name}}))
    (tmp_path / "receipt.json").write_text(json.dumps({
        "revision": "base", "sha256": {layer.name: hashlib.sha256(layer.read_bytes()).hexdigest()},
    }))
    digest = strict.pack_identity("e8", root, verify=True)
    assert strict.pack_identity("e8", root) == digest
    layer.write_bytes(b"replacement")
    assert strict.pack_identity("e8", root) != digest
    with pytest.raises(ValueError, match="checksum failed"):
        strict.pack_identity("e8", root, verify=True)


def test_memory_covers_load_spike():
    key = "peak_combined_with_model_mapped_bytes"
    phase = {"mapped_available": True, "four_bucket_v6": {key: 20_000_000_000}}
    rows = [{"memory_4bucket_gb": {key: 17_000_000_000, "mapped_available": True},
             "diagnostics": {"memory_phases": {"after_load": phase}}}]
    observations.record_peaks(rows, 18_000_000_000)
    assert rows[0]["peak_bytes"] == 20_000_000_000


@pytest.mark.parametrize("codec", ["native", "e8", "l5"])
def test_dispatch_canary_cli_requires_packs_only_for_overlays(codec):
    import subprocess
    import sys
    from pathlib import Path

    script = Path(__file__).resolve().parents[1] / "scripts" / "qwen4_trace_canary.py"
    flags = [] if codec == "native" else ["--codec", codec]
    proc = subprocess.run([sys.executable, str(script), "unused", *flags], capture_output=True, text=True)
    message = "pass a fresh --out path" if codec == "native" else "--packs is required"
    assert proc.returncode == 2 and message in proc.stderr


@pytest.mark.parametrize("base, candidate", [(16, 1), (1, 16)])
def test_screen_needs_a_full_batch_in_each_capability(tmp_path, monkeypatch, base, candidate):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import freeze_qwen4_screen as screen

    monkeypatch.setattr(screen.strict, "worker_model", lambda _: tmp_path)
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "model.safetensors.index.json").write_text('{"weight_map":{"a":"a.safetensors"}}')
    for name in ("a.safetensors", "tiktoken.model"):
        (tmp_path / name).touch()
    monkeypatch.setattr(screen.bench, "load_lockfile", lambda _: ({}, "sha"))
    monkeypatch.setattr(screen.bench, "_resolve_gauntlet_slice", lambda _: (None, None, None))
    monkeypatch.setattr(screen.bench, "resolve_cache_dir", lambda _: tmp_path)
    monkeypatch.setattr(screen.bench, "load_liquidai_extraction", lambda **kw: [{}] * 16)
    monkeypatch.setattr(screen.bench, "load_bfcl_v3", lambda **kw: [{}] * 8)
    with pytest.raises(ValueError, match="B=16 needs at least 16 cases per capability"):
        screen.freeze(tmp_path, batch=base, candidate_batch=candidate)


@pytest.mark.parametrize("host,ceiling", [(8, 6), (16, 6), (24, 6), (36, 8), (48, 8)])
def test_qwen4_impossible_width_rejected_before_loading(host, ceiling):
    from scripts.bench_lib.strict import check_qwen4_slots

    for requested in (1, 2, 4, 6, 8, 9, 16, 32):
        if requested > ceiling:
            with pytest.raises(ValueError, match=f"engine maximum of {ceiling}"):
                check_qwen4_slots(host * 2**30, requested)
        else:
            check_qwen4_slots(host * 2**30, requested)


def test_request_digest_binds_rendering_schema_order_and_decoding():
    from fast_shared._codec_trace import request_digest

    values = dict(encoded_prompts=[[1, 2], [3]], schemas=[{"a": 1, "b": 2}, None],
                  max_tokens=384, temperature=0, thinking=False, whitespace_flexible=True)
    digest = request_digest(**values)
    for name, changed in dict(encoded_prompts=[[1], [2, 3]], schemas=[{"b": 2, "a": 1}, None],
                              max_tokens=512, temperature=1, thinking=True, whitespace_flexible=False).items():
        assert request_digest(**{**values, name: changed}) != digest


def test_diagnostic_changes_only_instruction_and_keeps_disjoint_cases(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import benchmark_outcomes as bench
    from qwen4_diagnose import intent_cases

    base = dict(id="irrelevance_43", functions=[{"name": "evolve_creatures"}], is_irrelevance=True)
    rows = [base, dict(id="other")]
    monkeypatch.setattr(bench, "load_lockfile", lambda _: ({}, "sha"))
    monkeypatch.setattr(bench, "load_bfcl_v3", lambda **kw: rows)
    monkeypatch.setattr(bench, "_resolve_gauntlet_slice", lambda name: (None, name, None))
    monkeypatch.setattr(bench, "filter_list_by_gauntlet",
                        lambda data, key, profile: data[:1] if profile == "medium-2m" else data)
    assert intent_cases(fresh=True) == rows[1:]
    cases = intent_cases()
    assert [row["is_irrelevance"] for row in cases] == [True, False, True, True]
    assert all(row["functions"] == base["functions"] for row in cases)
    assert cases[1]["ground_truth"][0]["evolve_creatures"]["generations"] == [17]


def test_rolling_steps_validate_refill_partial_completion_and_silent_clamp():
    from copy import deepcopy

    trace = dict(slot_ceiling=6, step_widths=[2, 2, 1, 2, 1, 1],
                 step_cases=[["prefill", [0, 1]], ["decode", [0, 1]], ["prefill", [2]],
                             ["decode", [1, 2]], ["drain", [1]], ["decode", [1]]],
                 case_windows=[[0, 0, 2], [1, 0, 6], [2, 2, 5]],
                 admissions=[dict(forwards=dict(prefill=2, decode=4))])

    def check(t):
        return observations._step_issue(t, 2, 3, 24 * 2**30)

    assert check(trace) is None
    for mutate in (
        lambda t: t["step_widths"].pop(),
        lambda t: t["step_widths"].__setitem__(4, True),
        lambda t: t["step_cases"][3][1].__setitem__(0, 0),
        lambda t: t["step_cases"][3][1].__setitem__(0, 2),
        lambda t: t["case_windows"][2].__setitem__(2, None),
        lambda t: t["admissions"][0]["forwards"].update(decode=2),
        lambda t: t.update(slot_ceiling=1),
    ):
        bad = deepcopy(trace)
        mutate(bad)
        assert check(bad)
    trace["step_cases"][4][0] = "decode"
    assert check(trace) == "silent decode clamp"


@pytest.mark.parametrize("n", [400, 800])
def test_required_recipient_checked_on_each_output_before_averaging(n):
    rows = [dict(id=str(i), document=f"document {i}", extraction={"recipient": "A"},
                 schema={"required": ["recipient"]}) for i in range(n)]
    requests = ["a" * 64, "b" * 64]
    frozen = observations.qwen4_cases(rows, [], requests)
    frozen["calibration_sha256"] = "f" * 64
    ids = [item["id"] for item in rows]
    outputs = ['{"recipient":"A"}'] * n

    def issue():
        return observations._case_issue(frozen, dict(frozen, item_ids=ids), ids, ["liquidai_extraction"] * n, outputs)

    assert issue() is None
    outputs[0] = '{"amount":4500}'
    assert issue() == "missing required field for 0: recipient"
    outputs[0] = '{"recipient":"A","recipient":"B"}'
    assert issue() == "invalid required output for 0"
    for field in ("extraction", "document"):
        changed = [dict(rows[0], **{field: "changed"}), *rows[1:]]
        assert observations.qwen4_cases(changed, [], requests)["case_sha256"] != frozen["case_sha256"]
    assert observations.qwen4_cases(rows, [], requests[::-1])["case_sha256"] != frozen["case_sha256"]


def test_calibration_identity_requires_explicit_or_verified_weight_only_source(tmp_path):
    import json
    from scripts.bench_lib import strict

    archived = json.loads((strict.REPO_ROOT / "docs/benchmarks/codec-screen/packs.json").read_text())
    receipt = tmp_path / "receipt.json"
    receipt.write_text(json.dumps(archived))
    assert strict.calibration_hash(tmp_path / "l5") == strict.calibration_hash()
    archived["sha256"].popitem()
    receipt.write_text(json.dumps(archived))
    with pytest.raises(ValueError, match="lacks calibration"):
        strict.calibration_hash(tmp_path / "l5")
    receipt.write_text(json.dumps(dict(archived, calibration_sha256="invalid")))
    with pytest.raises(ValueError, match="invalid calibration"):
        strict.calibration_hash(tmp_path / "l5")
    receipt.write_text(json.dumps(dict(archived, calibration_sha256="f" * 64)))
    assert strict.calibration_hash(tmp_path / "l5") == "f" * 64


def test_bfcl_variants_keep_case_identity_but_share_question_source():
    question = [[{"role": "user", "content": "Show the balance."}]]
    first = {"id": "check", "question": question, "functions": [{"name": "balance"}]}
    second = {"id": "abstain", "question": [[{"content": "Show the balance.", "role": "user"}]],
              "functions": [{"name": "pay"}]}
    third = {"id": "other", "question": [[{"role": "user", "content": "Pay the balance."}]]}
    rows = [first, second, third]
    record = observations.case_identity("a", "cat4", "mlx", "on", bfcl_v3=rows)
    assert record["item_ids"] == ["check", "abstain", "other"]
    frozen = observations.qwen4_cases([], rows, ["a" * 64, "b" * 64])
    assert frozen["source_grouping"] == "document-bfcl-question-v1"
    assert frozen["extraction_check"] == "exact-json-fields-v1"
    a, b, c = record["source_ids"]
    assert a == b and a != c
    assert "balance" not in a
    reversed_rows = observations.case_identity("b", "cat4", "mlx", "on", bfcl_v3=rows[::-1])
    assert reversed_rows["source_ids"] == [c, b, a]


def test_bfcl_explicit_source_precedes_question_fallback():
    item = {"id": "case", "question": [[{"role": "user", "content": "Which tool?"}]]}
    rows = [dict(item, source_id="case"), dict(item, template_id="topic"), dict(item, document_id=""),
            {"id": "missing", "question": []}]
    record = observations.case_identity("a", "cat4", "mlx", "on", bfcl_v3=rows)
    assert record["source_ids"] == ["bfcl_v3/case", "bfcl_v3/topic", "", ""]


def test_critical_extraction_checks_exact_amounts_and_duplicate_keys():
    gold = {"items": [{"amount": 0.1}]}
    examples = [dict(id=str(i), extraction=gold) for i in range(5)]
    examples.append(dict(id="raw", extraction='{"amount": 45.00000000000000001}'))
    outputs = [
        '{"items":[{"amount":0.10}]}',
        '{"items":[{"amount":1e-1}]}',
        '{"items":[{"amount":0.10000000000000001}]}',
        '{"items":[{"amount":4500,"amount":0.1}]}',
        '{"items":[{"amount":NaN}]}',
        '{"amount":45}',
    ]
    assert observations.critical_cases(examples, outputs, [], []) == {
        "liquidai_extraction": ["2", "3", "4", "raw"]
    }
