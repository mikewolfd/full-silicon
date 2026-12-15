"""Exercise startup stop boundaries without initializing MLX or opening a model."""

import os
import re
import sys
from types import SimpleNamespace

import pytest

from scripts.bench_lib import qwen4_startup as startup


def make_timeline(monkeypatch):
    point = dict(used_bytes=20, pageouts=2, swapouts=1)
    monkeypatch.setattr(startup.pressure, "sample", lambda: point.copy())
    monkeypatch.setattr(startup, "process_io", lambda: dict(read_bytes=0, written_bytes=0))
    stats = dict(mapped_files=dict(available=True, model_bytes=1),
                 phys_footprint=dict(phys_footprint_bytes=10, lifetime_max_phys_footprint_bytes=11),
                 peak_combined_with_model_mapped_bytes=12)
    meter = SimpleNamespace(snapshot=lambda **kw: stats)
    guard = SimpleNamespace(armed=True, check=lambda: (None, None))
    mx = SimpleNamespace(get_active_memory=lambda: 5, get_cache_memory=lambda: 1, get_peak_memory=lambda: 6)
    timeline = startup.Timeline(meter, guard, mx, lambda: SimpleNamespace(get=lambda key: 0), 12)
    timeline.mark("start")
    return point, stats, timeline


@pytest.mark.parametrize("key,issue", [
    ("pageouts", "paging_activity"), ("swapouts", "paging_activity"), ("used_bytes", "swap_growth"),
])
def test_stop_before_next_layer_and_preserve_close(monkeypatch, key, issue):
    point, _, trace = make_timeline(monkeypatch)
    point[key] += 1
    with pytest.raises(startup.StopProbe, match=issue):
        trace.mark("materialize.layers.0")
    trace.mark("closed", closing=True)
    assert [e.get("issue") for e in trace.events] == [None, issue, issue]
    assert trace.events[0]["counters"][key] + 1 == trace.events[-1]["counters"][key]


def test_intra_run_swap_rebound_and_missing_counters(monkeypatch):
    point, _, trace = make_timeline(monkeypatch)
    point["used_bytes"] -= 1
    trace.mark("tokenizer")
    point["used_bytes"] += 1
    with pytest.raises(startup.StopProbe, match="swap_growth"):
        trace.mark("ple")
    point.pop("pageouts")
    with pytest.raises(startup.StopProbe, match="pressure_invalid"):
        trace.mark("loaded")


@pytest.mark.parametrize("issue", ["missing_memory_data", "memory_limit", "device_guard"])
def test_guard_data_and_limits_fail_closed(monkeypatch, issue):
    _, stats, trace = make_timeline(monkeypatch)
    if issue == "memory_limit":
        stats["peak_combined_with_model_mapped_bytes"] += 1
    elif issue == "device_guard":
        trace.guard.armed = False
    else:
        stats["mapped_files"]["available"] = False
    with pytest.raises(startup.StopProbe, match=issue):
        trace.mark("loaded")


def test_cache_change_only_on_new_verified_reader(tmp_path, monkeypatch):
    from fast_shared import runtime_lessons

    path = tmp_path / "a.safetensors"
    path.write_bytes(b"test")
    seen = []
    monkeypatch.setattr(runtime_lessons, "set_fd_nocache",
                        lambda fd, *a, **kw: seen.append(os.fstat(fd).st_ino) or True)
    with path.open("rb") as file:
        fd = file.fileno()
        monkeypatch.setattr(startup, "shard_fds", lambda p: {fd})
        with pytest.raises(startup.StopProbe, match="reader_count_0"):
            startup.bypass_cache(path, {fd})
        startup.bypass_cache(path, set())
        assert seen == [path.stat().st_ino] and file.read() == b"test"
        wrong = tmp_path / "b.safetensors"
        wrong.touch()
        with pytest.raises(startup.StopProbe, match="reader_changed"):
            startup.bypass_cache(wrong, set())
        monkeypatch.setattr(startup, "shard_fds", lambda p: {fd, fd + 1})
        with pytest.raises(startup.StopProbe, match="reader_count_2"):
            startup.bypass_cache(path, set())


@pytest.mark.parametrize("end,issue", [(78, None), (79, "host_wired_over_limit"), (None, "host_wired_missing")])
def test_parent_captures_close_and_refuses_unknown_wired(monkeypatch, end, issue):
    from fast_shared import runtime_lessons

    state = SimpleNamespace(wired_bytes=20, host_mem_bytes=100)
    monkeypatch.setattr(runtime_lessons, "sample_host_memory", lambda: state)
    with startup.monitor_wired(100) as evidence:
        state.wired_bytes = end
    assert evidence["samples"] + evidence["unavailable"] >= 2
    assert startup.wired_issue(evidence) == issue
    state.wired_bytes = None
    with startup.monitor_wired(100) as refused:
        assert startup.wired_issue(refused) == "host_wired_missing"


def test_sample_residency_uses_bounded_windows_and_rounds_partial_pages(tmp_path, monkeypatch):
    chunk = 64 << 20
    page = os.sysconf("SC_PAGE_SIZE")
    with (tmp_path / "a.safetensors").open("wb") as f:
        f.truncate(chunk + 1)
    (tmp_path / "b.safetensors").write_bytes(b"abc")
    calls, phases = [], []

    def sample(fd, start, length, page_bytes):
        assert os.lseek(fd, 0, os.SEEK_CUR) == 0
        calls.append((start, length))
        return (length + page_bytes - 1) // page_bytes

    monkeypatch.setattr(startup, "_resident_pages", sample)
    result = startup.sample_residency(tmp_path, phases.append)
    assert calls == [(0, chunk), (chunk, 1), (0, 3)]
    assert result["resident_bytes"] == chunk + 2 * page
    assert phases == ["residency.1", "residency.2"]


def test_sample_residency_refuses_missing_data_and_stops_on_pressure(tmp_path, monkeypatch):
    with pytest.raises(startup.StopProbe, match="no_shards"):
        startup.sample_residency(tmp_path, pytest.fail)
    (tmp_path / "a.safetensors").write_bytes(b"abc")
    (tmp_path / "b.safetensors").touch()
    monkeypatch.setattr(startup, "_resident_pages", lambda *_: 0)

    def stop(phase):
        assert phase == "residency.1"
        raise startup.StopProbe("paging_activity")

    with pytest.raises(startup.StopProbe, match="paging_activity"):
        startup.sample_residency(tmp_path, stop)
    with pytest.raises(startup.StopProbe, match="empty_shard"):
        startup.sample_residency(tmp_path, lambda _: None)


def test_read_only_residency_query_on_small_file(tmp_path):
    page = os.sysconf("SC_PAGE_SIZE")
    path = tmp_path / "tiny.safetensors"
    path.write_bytes(b"a" * (page + 1))
    result = startup.sample_residency(tmp_path, lambda _: None)
    assert result["resident_bytes"] in (0, page, 2 * page)
    assert path.read_bytes() == b"a" * (page + 1)


def fake_checkpoint(monkeypatch, on_eval=lambda: None):
    calls = []
    shards = {
        "a.safetensors": {"model.layers.0.weight": 3},
        "b.safetensors": {"model.layers.0.scales": 2, "lm_head.weight": 7},
    }

    def load(path):
        calls.append(("load", path))
        return {name: SimpleNamespace(nbytes=n) for name, n in shards[os.path.basename(path)].items()}

    def evaluate(*args):
        partial = isinstance(args[0], dict)
        arrays = args[0].values() if partial else args
        calls.append(("partial" if partial else "final", [a.nbytes for a in arrays]))
        on_eval()
        return "evaluated"

    def complete(model, component, values):
        result = loader.mx.eval(*values.values())
        values.clear()
        return result

    def head(model, values, names):
        return loader.mx.eval(values["weight"])

    loader = SimpleNamespace(
        mx=SimpleNamespace(load=load, eval=evaluate),
        _canonical=lambda k: k.removeprefix("model."), _LAYER=re.compile(r"layers\.\d+\."),
        _complete=complete, _finish_head=head, _ple_tables=lambda: None,
    )
    engine = SimpleNamespace(Qwen4Tokenizer=type("Tokenizer", (), {}), _WIRED_LIMIT=75)
    module = SimpleNamespace(_checkpoint=loader, engine=engine)
    monkeypatch.setitem(sys.modules, "fast_qwen4", module)
    return module, calls


def toy_load(loader):
    values = {"weight": loader.mx.load("dir/a.safetensors")["model.layers.0.weight"]}
    assert loader.mx.eval(values) == "evaluated"
    shard = loader.mx.load("dir/b.safetensors")
    values["scales"] = shard["model.layers.0.scales"]
    assert loader._complete(None, "layers.0", values) == "evaluated"
    assert loader._finish_head(None, {"weight": shard["lm_head.weight"]}, {"weight": "lm_head.weight"}) == "evaluated"


def test_loader_trace_preserves_dispatch_and_counts_logical_bytes(monkeypatch):
    _, _, timeline = make_timeline(monkeypatch)
    module, calls = fake_checkpoint(monkeypatch)
    loader = module._checkpoint
    originals = vars(loader).copy()
    toy_load(loader)
    control = calls.copy()
    calls.clear()
    with startup.loader_events(timeline.mark):
        assert loader.mx is not originals["mx"]
        toy_load(loader)
    assert vars(loader) == originals
    assert calls == control == [
        ("load", "dir/a.safetensors"), ("partial", [3]),
        ("load", "dir/b.safetensors"), ("final", [3, 2]), ("final", [7]),
    ]
    rows = [row for row in timeline.events if "operation" in row]
    assert [(r["shard"], r["component"], r["operation"], r["boundary"],
             r["new_bytes"], r["component_bytes"], r["pending_bytes"]) for r in rows] == [
        ("a.safetensors", "layers.0", "partial", "before", 3, 3, 0),
        ("a.safetensors", "layers.0", "partial", "after", 3, 3, 3),
        ("b.safetensors", "layers.0", "complete", "before", 2, 5, 3),
        ("b.safetensors", "layers.0", "complete", "after", 2, 5, 0),
        ("b.safetensors", "lm_head", "head", "before", 7, 7, 0),
        ("b.safetensors", "lm_head", "head", "after", 7, 7, 0),
    ]
    for row in rows:
        assert row["io"] == {"read_bytes": 0, "written_bytes": 0}
        assert row["active"] == 5 and row["peak"] == 6 and row["combined_peak"] == 12
        assert row["vm"]["Pages free"] == 0 and row["counters"]["pageouts"] == 2


@pytest.mark.parametrize("failure", ["paging_activity", "pressure_invalid", "missing_process_io", "missing_memory_data"])
def test_partial_failure_restores_hooks_and_stops_before_next_shard(monkeypatch, failure):
    point, _, timeline = make_timeline(monkeypatch)

    def disrupt():
        if failure == "paging_activity":
            point["pageouts"] += 1
        elif failure == "pressure_invalid":
            point.pop("swapouts")
        elif failure == "missing_memory_data":
            timeline.read_vm = lambda: {}
        else:
            def unavailable():
                raise OSError("counters unavailable")
            monkeypatch.setattr(startup, "process_io", unavailable)

    module, calls = fake_checkpoint(monkeypatch, disrupt)
    loader = module._checkpoint
    originals = vars(loader).copy()
    tokenizer_init = module.engine.Qwen4Tokenizer.__init__
    with pytest.raises(startup.StopProbe, match=failure), startup.loader_events(timeline.mark):
        toy_load(loader)
    timeline.mark("closed", closing=True)
    assert vars(loader) == originals
    assert module.engine.Qwen4Tokenizer.__init__ is tokenizer_init
    assert calls == [("load", "dir/a.safetensors"), ("partial", [3])]
    assert [(e["phase"], e["issue"]) for e in timeline.events[-2:]] == [
        ("partial.layers.0", failure), ("closed", failure),
    ]


def test_unidentified_partial_is_never_evaluated(monkeypatch):
    _, _, timeline = make_timeline(monkeypatch)
    module, calls = fake_checkpoint(monkeypatch)
    with pytest.raises(startup.StopProbe, match="unidentified_partial_component"), startup.loader_events(timeline.mark):
        module._checkpoint.mx.eval({"unknown": SimpleNamespace(nbytes=7)})
    assert not calls


@pytest.mark.parametrize("failure", ["residency_required", "snapshot_changed", "outside_control_range", "no_component_observed", "invalid_wired_limit", None])
def test_admission_runs_after_residency_and_before_construction(tmp_path, monkeypatch, failure):
    from contextlib import nullcontext
    from scripts.bench_lib import strict

    _, _, timeline = make_timeline(monkeypatch)
    timeline.events.clear()
    timeline.guard.lines = (73, 74)
    timeline.guard.arm = lambda: None
    timeline.mx.synchronize = lambda: None
    monkeypatch.setattr(startup, "Timeline", lambda *args: timeline)
    monkeypatch.setitem(sys.modules, "mlx", SimpleNamespace(core=timeline.mx))
    monkeypatch.setitem(sys.modules, "mlx.core", timeline.mx)
    monkeypatch.setitem(sys.modules, "fast_shared.bench", SimpleNamespace(
        DeviceMemoryGuard=lambda: timeline.guard, FourBucketMemoryProbe=lambda **kw: timeline.meter,
    ))
    monkeypatch.setattr(strict, "host_metadata", lambda: {"capacity_bytes": 100})
    identities = iter(["snapshot", "changed" if failure == "snapshot_changed" else "snapshot"])
    monkeypatch.setattr(strict, "model_identity", lambda root: dict(snapshot_fingerprint=next(identities)))
    (tmp_path / "a.safetensors").write_bytes(b"abc")
    monkeypatch.setattr(startup, "_resident_pages", lambda *_: 1)
    module, calls = fake_checkpoint(monkeypatch)
    args = SimpleNamespace(model=tmp_path, probe="startup", sample_residency=failure != "residency_required",
                           nocache=False)

    def admit(request, data):
        assert request is args and data["device_guard_lines"] == [73, 74]
        assert data["residency"]["resident_bytes"] == data["page_bytes"]
        assert [e["phase"] for e in data["events"]] == ["start", "residency.1"]
        calls.append("admit")
        if failure == "outside_control_range":
            raise ValueError(failure)

    def construct(*args, **kwargs):
        calls.append("construct")
        if failure == "invalid_wired_limit":
            module.engine._WIRED_LIMIT = None
            toy_load(module._checkpoint)
        if not failure:
            toy_load(module._checkpoint)
        return nullcontext(SimpleNamespace(model=SimpleNamespace(_cold_expert_offload_ratio=0)))

    monkeypatch.setitem(sys.modules, "scripts.bench_lib.qwen4_admission", SimpleNamespace(require_admission=admit))
    module.FastQwen4Engine = construct
    result = startup.run(args, lambda: {})
    assert result.get("stopped") == failure and result["events"][-1]["phase"] == "closed"
    if failure == "invalid_wired_limit":
        assert calls == ["admit", "construct"]
    elif failure in (None, "no_component_observed"):
        assert calls[:2] == ["admit", "construct"]
    else:
        assert calls == (["admit"] if failure == "outside_control_range" else [])


def test_tied_head_counts_input_bytes_once(monkeypatch):
    _, _, timeline = make_timeline(monkeypatch)
    module, _ = fake_checkpoint(monkeypatch)
    loader = module._checkpoint
    loader.mx.load = lambda path: {"embed_tokens.weight": SimpleNamespace(nbytes=9)}
    with startup.loader_events(timeline.mark):
        values = {"weight": loader.mx.load("a.safetensors")["embed_tokens.weight"]}
        loader._finish_head(None, values, {"weight": "embed_tokens.weight"})
        loader._complete(None, "embed_tokens", values)
    assert [(r["operation"], r["new_bytes"]) for r in timeline.events if r.get("boundary") == "after"] == [
        ("head", 0), ("complete", 9),
    ]


def test_single_parameter_dictionary_in_final_materialization(monkeypatch):
    _, _, timeline = make_timeline(monkeypatch)
    module, calls = fake_checkpoint(monkeypatch)
    loader = module._checkpoint
    # _materialize calls mx.eval(*[module.parameters()]) without packed groups.
    loader._complete = lambda model, component, values: loader.mx.eval(dict(values))
    loader._finish_head = lambda model, values, names: loader.mx.eval({"new": SimpleNamespace(nbytes=7)})
    toy_load(loader)
    control = calls.copy()
    calls.clear()
    with startup.loader_events(timeline.mark):
        toy_load(loader)
    assert calls == control
    assert [e["operation"] for e in timeline.events if e.get("boundary") == "after"] == [
        "partial", "complete", "head",
    ]
