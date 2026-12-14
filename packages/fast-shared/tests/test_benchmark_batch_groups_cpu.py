"""Check the benchmark with real file publication, deterministic engines and known times."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from fast_shared import worker_bridge


@pytest.fixture
def bench(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import benchmark_batch_groups as harness

    monkeypatch.setattr(harness, "check_uma_headroom", lambda *a, **kw: 12)
    monkeypatch.setattr(harness, "_peak_bytes", lambda: 2_000_000_000)
    monkeypatch.setattr(harness, "_swap_mib", lambda: 0)
    return harness


@pytest.mark.parametrize("width", [1, 2, 4, 8, 16, 32])
@pytest.mark.parametrize("group", [1, 2, 4])
def test_real_bridge_group_size_and_observed_prefill(bench, monkeypatch, group, width):
    events = []

    class Engine:
        supported_generation_options = {"batch_size", "mode", "seed", "speculative", "temperature"}

        def __init__(self, **options):
            assert options["prefix_cache_mb"] == 0 and options["local_files_only"]
            self.model = SimpleNamespace(prefill_slots_lazy_lg=lambda *a: None)
            events.append("open")

        def generate_batch(self, prompts, **kwargs):
            n = len(prompts)
            assert kwargs["batch_size"] == width and n <= width
            self.model.prefill_slots_lazy_lg(prompts, range(n))
            events.append(n)
            rows = [SimpleNamespace(text="42", token_ids=[3, 4], finish_reason="stop") for _ in prompts]
            stats = dict(docs=n, mode_used="gpu", kv_i8=False, rolling=True, prompt_tokens=n,
                         prefill_sec=.01, decode_sec=.1, completion_tokens=2*n, prefix_reused_tokens=0, peak_gb=2)
            return SimpleNamespace(items=rows, stats=stats)

        def close(self):
            events.append("close")

    def run(cmd, *, worker_out_arg, worker_out_file, **kw):
        assert cmd[2] == "fast_shared.worker_bridge"
        assert kw["env"]["PYTHONPATH"] == f"{bench.SCRIPT.parent}:bundle/src"
        assert worker_bridge.main([*cmd[3:], worker_out_arg, str(worker_out_file)]) == 0
        return {"status": "ok", "payload": json.loads(worker_out_file.read_text())}

    monkeypatch.setitem(sys.modules, "fast_gemma4.engine", SimpleNamespace(FastGemma4Engine=Engine))
    monkeypatch.setenv("PYTHONPATH", "bundle/src")
    monkeypatch.setattr(bench, "run_isolated_json_worker", run)
    result = bench.trial(bench.workload(width), group, "unused", width)
    assert events == ["open", *([width] * group), "close"] * (4 // group)
    assert [job["prefills"] for job in result["jobs"]] == [[[width]] * group] * (4 // group)
    assert result["peak_bytes"] == 4_000_000_000
    assert result["engine_loads"] == 4 // group and result["engine_calls"] == 4
    assert result["load_s"] == sum(j["import_s"] + j["init_s"] for j in result["jobs"])
    assert len(result["rows"]) == 4 * width and all(r["correct"] for r in result["rows"])
    # This double does not create subprocesses. The evidence must reject PID reuse.
    assert result["valid"] == (group == 4)


def _runs():
    return [dict(group=g, rows=[{"text": "42"}], valid=True, correct_per_s=10 if g == 1 else 15,
                 cold_s=1, peak_bytes=6_400_000_000+(g-1), swap_delta_mib=0) for g in [1, 2, 2, 1]*2]


def test_matched_pairs_and_decimal_buckets(bench):
    report = bench.compare(_runs())
    assert report["screen_passed"] and report["gain"] == .5
    assert report["fitting_gb"] == [[8, 16, 24, 36, 48], [16, 24, 36, 48]]
    assert report["paired_correct_per_s"]["n_paired"] == 4
    for bad in ([], _runs()[:-1], _runs()[1:] + _runs()[:1]):
        with pytest.raises(ValueError, match="ABBA"):
            bench.compare(bad)


@pytest.mark.parametrize("key,value,gate", [
    ("cold_s", 1.06, "cold"), ("swap_delta_mib", 1, "no_swap"), ("valid", False, "parity"),
    ("rows", [{"text": "34"}], "parity"), ("peak_bytes", 38_400_000_001, "memory"),
    ("correct_per_s", 0, "gain"),
])
def test_failed_or_uncertain_arm_cannot_win(bench, key, value, gate):
    runs = _runs()
    runs[1][key] = value
    comparison = bench.compare(runs)
    assert not comparison["gates"][gate] and not comparison["screen_passed"]


def test_pilot_peaks_and_parity_are_independent_of_timed_speed(bench):
    pilot = _runs()[:2]
    pilot[0].update(peak_bytes=6_400_000_001, correct_per_s=200)
    pilot[1].update(peak_bytes=12_800_000_001, correct_per_s=5)
    report = bench.compare(_runs(), pilot)
    assert report["valid"] and report["peak_is_estimate"] and report["gain"] == .5
    assert report["fitting_gb"] == [[16, 24, 36, 48], [24, 36, 48]]
    assert report["peak_bytes"] == [r["peak_bytes"] for r in pilot]
    with pytest.raises(ValueError, match="Pilot groups"):
        bench.compare(_runs(), pilot[::-1])
    pilot[0]["rows"][0]["ids"] = [100]
    assert not bench.compare(_runs(), pilot)["valid"]


def test_mixed_partial_and_width_mismatch(bench, monkeypatch):
    chunks = bench.workload(8, mixed=True)
    assert [len(c) for c in chunks] == [8, 8, 8, 4]
    monkeypatch.setattr(bench, "launch", lambda *a: ({"stats": {}}, {"prefills": [[4]]}))
    with pytest.raises(RuntimeError, match="Admission mismatch"):
        bench.trial(chunks, 1, "unused", 8)


@pytest.mark.parametrize("failure", [
    None, "wrong_answer", "swap", "wired", "timed_failure", "timed_token_drift", "inconclusive",
])
def test_bundle_cli_persists_evidence(bench, monkeypatch, tmp_path, failure):
    import fast_gemma4.paths as paths

    output = tmp_path / "result.json"
    for name in ("model.safetensors", "config.json", "tokenizer.json"):
        (tmp_path / name).write_bytes(b"test")

    def check_output(cmd, **kwargs):
        if cmd[0] == "git":
            raise FileNotFoundError()
        return "48000000000" if cmd[-1] == "hw.memsize" else "test chip"

    count = 0

    def trial(chunks, g, model, width):
        nonlocal count
        count += 1
        record = _runs()[0 if g == 1 else 1]
        record["jobs"] = [dict(published_s=i) for i in range(1, 1 + 4 // g)]
        if failure == "wrong_answer" and g == 2:
            record.update(valid=False, rows=[{"text": "43"}])
        if failure == "timed_token_drift" and count > 2:
            # All measured rows agree with one another, but not the cold pilot.
            record["rows"][0]["ids"] = [99]
        if failure == "timed_failure" and count == 4:
            record["valid"] = False
        if failure == "inconclusive":
            record["correct_per_s"] = 10
        if failure == "swap":
            record["swap_delta_mib"] = 1
        return record

    monkeypatch.setattr(paths, "resolve_paths", lambda: SimpleNamespace(
        resolve_model_dir=lambda **kwargs: tmp_path, resolve_tokenizer_json=lambda m: m / "tokenizer.json"))
    monkeypatch.setattr(bench.subprocess, "check_output", check_output)
    monkeypatch.setattr(bench.importlib.metadata, "version", lambda name: "test")
    monkeypatch.setattr(bench, "is_gpu_lock_inherited", lambda: True)
    monkeypatch.setenv("FAST_WORKER_JOB_ID", "test")
    limit = 6_399_999_999 if failure == "wired" else 6_400_000_001
    monkeypatch.setenv("FAST_WORKER_SAFE_WIRED_LIMIT_BYTES", str(limit))
    monkeypatch.setattr(bench, "trial", trial)
    monkeypatch.setattr(sys, "argv", ["bench", "--groups", "2", "--out", str(output)])
    interrupted = failure in ("swap", "wired")
    valid = failure in (None, "inconclusive")
    if not valid:
        with pytest.raises(RuntimeError if interrupted else SystemExit):
            bench.main()
    else:
        bench.main()
    report = json.loads(output.read_text())
    assert report["environment"]["revision"] == "script-sha256:" + report["environment"]["harness_sha256"]
    case, = report["cases"]
    assert len(report["environment"]["source_sha256"]) == 64
    assert report["environment"]["safe_wired_limit_bytes"] == limit
    assert report["environment"]["memory_limit_bytes"] == limit
    assert report["complete"] == (not interrupted)
    assert report["valid"] == valid
    assert [t["group"] for t in case["pilot"]] == ([1] if interrupted else [1, 2])
    if interrupted or failure == "wrong_answer":
        assert not case["trials"] and "comparison" not in case
    else:
        assert [t["group"] for t in case["trials"]] == [1, 2, 2, 1] * 2
        assert case["pilot_passed"]
        assert case["comparison"]["valid"] == valid
        assert case["comparison"]["gates"]["parity"] == valid
        assert case["comparison"]["screen_passed"] == (failure is None)


def test_restores_count_only_applied_disk_chunks(bench, monkeypatch, tmp_path):
    from fast_shared.prefix_tree import PrefixMatch, PrefixTree

    class Disk:
        disk_hits = 5

        def get(self, *args):
            self.disk_hits += 1
            return SimpleNamespace(chunks=(object(), object()))

        def observe(self, *args, **kwargs):
            pass

    class Engine:
        def __init__(self, **kwargs):
            self.model = SimpleNamespace(prefill_slots_lazy_lg=None)
            self.prefix_disk_store = Disk()
            self.prefix_tree = PrefixTree(byte_budget=1 << 20, chunk_tokens=256, disk_store=self.prefix_disk_store)

        def generate_batch(self, prompts):
            if prompts[0] == "read":
                applied, discarded = self.prefix_disk_store.get("entry").chunks
            else:
                applied = object()
            # This successful match includes one RAM-backed chunk.
            match = PrefixMatch(keys=("a", "b"), chunks=(applied, object()), reused_tokens=512)
            self.prefix_tree.record(match, restored=True)
            return SimpleNamespace(stats={"prefix_reused_tokens": 512, "prefix_disk": {"disk_hits": 6}})

        def close(self):
            pass

    monkeypatch.setitem(sys.modules, "fast_gemma4.engine", SimpleNamespace(FastGemma4Engine=Engine))
    clock = iter((10, 11, 14, 16, 17))
    monkeypatch.setattr(bench, "perf_counter", lambda: next(clock))
    output = tmp_path / "proof.json"
    measured = bench.MeasuredEngine(output, "test", prefix_disk_dir=str(tmp_path))
    measured.generate_batch(["read"])
    measured.generate_batch(["ram"])
    measured.close()
    proof = json.loads(output.read_text())
    assert proof["import_s"] == 1 and proof["init_s"] == 3 and proof["load_s"] == 4
    assert proof["close_s"] == 1
    assert proof["calls"] == [
        {"restored_tokens": 256, "disk_hit_delta": 1},
        {"restored_tokens": 0, "disk_hit_delta": 0},
    ]


@pytest.mark.parametrize("scenario", [
    "primed", "singleton", "miss", "isolated", "edited", "drift", "bad_delta", "excess", "missing", "same_pid", "read_only",
])
def test_private_disk_probe_requires_a_measured_hit_and_checks_boundaries(bench, monkeypatch, scenario):
    roots = []

    def launch(chunks, model_dir, width, **options):
        index = len(roots)
        roots.append(options.get("prefix_disk_dir"))
        reader = len(chunks) == 2
        primed = index == 7
        restored = reader and (scenario != "miss" if primed else scenario == "singleton")
        cached = [0, 0, 3072, 3072] if len(chunks) == 4 else [3072, 0] if reader else [0]
        if (scenario == "isolated" and index == 8) or (scenario == "edited" and primed):
            cached[-1] = 3072
        # A disk read alone cannot prove restoration. Even a cumulative hit
        # paired with a RAM hit does not establish a disk restore on this call.
        stats = [{"prefix_reused_tokens": n, "prefix_disk": {"disk_hits": int(reader)}} for n in cached]
        calls = [dict(restored_tokens=3072 if restored and i == 0 else 0,
                      disk_hit_delta=int(reader and i == 0)) for i in range(len(chunks))]
        if scenario == "read_only" and index == 8:
            calls[0]["disk_hit_delta"] = 1
        if scenario == "bad_delta" and primed:
            calls[0]["disk_hit_delta"] = 0
        if scenario == "excess" and primed:
            calls[0]["restored_tokens"] += 1
        if scenario == "missing":
            calls.clear()
        items = [{"text": "42", "token_ids": [1 if scenario == "drift" and primed else 0]} for _ in chunks]
        return dict(items=items, stats=stats[0], chunk_stats=stats), dict(
            pid=0 if scenario == "same_pid" else index, peak_bytes=10, load_s=0.5, calls=calls)

    monkeypatch.setattr(bench, "launch", launch)
    if scenario not in ("primed", "singleton", "miss"):
        with pytest.raises(RuntimeError):
            bench.cache_probe("model", 8_000_000_000)
        return
    result = bench.cache_probe("model", 8_000_000_000)
    assert result["reuse_observed"] == (scenario != "miss")
    assert result["singleton_reuse_observed"] == (scenario == "singleton")
    assert result["engine_loads"] == 9 and result["engine_calls"] == 14 and result["load_s"] == 4.5
    assert not roots[0] and len(set(roots[1:6])) == 1 and roots[6] == roots[7]
    assert len({roots[1], roots[7], roots[8]}) == 3
    assert not Path(roots[1]).parent.exists() and not result["qualified"]
    reader = result["children"][7]
    assert reader["disk_hits"] == [1, 1]
    assert reader["disk_hit_delta"] == [1, 0]
    assert reader["restored_tokens"] == ([0, 0] if scenario == "miss" else [3072, 0])
