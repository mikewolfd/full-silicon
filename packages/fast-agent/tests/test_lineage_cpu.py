"""Pure-CPU unit, concurrency, redaction, and regression tests for `fast_agent.lineage`."""

from __future__ import annotations

import json
import multiprocessing
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
from typing import Any

import pytest

import fast_agent.lineage as lineage
from fast_agent.lineage import (
    ALLOWED_RESULTS_BY_STATUS,
    ExperimentNode,
    ExperimentResult,
    ExperimentStatus,
    LineageCorruptionError,
    LineageError,
    LineageLedger,
    LineageValidationError,
    Relation,
    WarningCode,
    append_experiment,
    atomic_write_text,
    audit_lineage,
    redact_leaks,
    redact_value,
    render_lineage_json,
    render_lineage_markdown,
    validate_lineage,
    validate_safe_id,
)
from fast_agent.models import DagValidationError, validate_safe_id as models_validate_safe_id


# ------------------------------------------------------------------ Helpers


def _synthetic_home_mac(user: str, suffix: str) -> str:
    return "".join(("/", "U", "sers", "/")) + f"{user}/{suffix}"


def _synthetic_home_linux(user: str, suffix: str) -> str:
    return "".join(("/", "h", "ome", "/")) + f"{user}/{suffix}"


def _synthetic_tilde(suffix: str) -> str:
    return "".join(("~", "/")) + suffix


def _mp_worker_append(args: tuple[str, int, int]) -> dict[str, Any]:
    """Top-level spawn-safe worker appending `events_per_worker` events under `flock`."""
    ledger_dir, worker_idx, events_per_worker = args
    ledger = LineageLedger(ledger_dir)
    created_ids: list[str] = []
    appended = 0
    pair_count = events_per_worker // 2
    remainder = events_per_worker % 2
    for j in range(pair_count):
        eid = f"w{worker_idx}-exp-{j:02d}"
        rel = Relation.CONTROL if (j % 2 == 1) else Relation.CHILD
        var_name = f"var_{worker_idx}_{j}"
        ledger.append(
            experiment_id=eid,
            relation=rel,
            parent_experiment_id="root-0",
            status=ExperimentStatus.PLANNED,
            hypothesis=f"Worker {worker_idx} trial {j} hypothesis",
            change_summary=f"Tune {var_name}",
            changed_variables=[var_name],
            lane_id=f"L{worker_idx}",
            node_id=f"N{worker_idx}_{j}",
            metrics={"step": j},
        )
        appended += 1
        created_ids.append(eid)

        if j == pair_count - 1 and remainder == 1:
            ledger.append(
                experiment_id=eid,
                status=ExperimentStatus.RUNNING,
                metrics={"progress": 0.5},
            )
            appended += 1

        ledger.append(
            experiment_id=eid,
            status=ExperimentStatus.COMPLETED,
            result=ExperimentResult.NEUTRAL,
            parent_comparison_evidence=f"vs root-0: delta=0.00{j}",
            metrics={"score": round(0.5 + 0.001 * (worker_idx * 20 + j), 4)},
            artifacts=[f"w{worker_idx}/exp_{j}/verdict.json"],
        )
        appended += 1

        if j % 5 == 0:
            _ = ledger.audit(strict=True)
            _ = ledger.render_json(output_path=os.path.join(ledger_dir, "lineage_live.json"))
            _ = ledger.render_markdown(output_path=os.path.join(ledger_dir, "lineage_live.md"))

    return {"worker": worker_idx, "appended": appended, "created": len(created_ids)}


def _mp_worker_root_race(args: tuple[str, int]) -> tuple[int, bool, str]:
    """Top-level spawn-safe worker racing to create a root experiment."""
    ledger_dir, worker_idx = args
    ledger = LineageLedger(ledger_dir)
    try:
        ledger.append(
            experiment_id=f"root-race-{worker_idx}",
            relation=Relation.ROOT,
            status=ExperimentStatus.COMPLETED,
            result=ExperimentResult.BASELINE,
            hypothesis=f"Race root {worker_idx}",
        )
        return (worker_idx, True, "ok")
    except LineageValidationError as exc:
        return (worker_idx, False, str(exc))


def _measure_bare_import_latency(runs: int = 10) -> dict[str, Any]:
    """Measure fresh-subprocess `import fast_agent.lineage` latency and inspect `sys.modules`."""
    pkg_src = str(Path(lineage.__file__).resolve().parents[1])
    probe_code = (
        "import json, sys, time\n"
        "before = set(sys.modules)\n"
        "t0 = time.perf_counter()\n"
        "import fast_agent.lineage\n"
        "dt_ms = (time.perf_counter() - t0) * 1000.0\n"
        "newly = sorted(set(sys.modules) - before - {'fast_agent', 'fast_agent.lineage'})\n"
        "stdlib = sys.stdlib_module_names | set(sys.builtin_module_names)\n"
        "non_stdlib_new = sorted(m for m in newly if m.split('.')[0] not in stdlib)\n"
        "forbidden_loaded = sorted(m for m in ('numpy', 'mlx', 'torch', 'scipy', 'pandas', 'yaml', 'pydantic', 'fast_shared', 'fast_worker') if m in sys.modules)\n"
        "print(json.dumps({'dt_ms': dt_ms, 'newly': newly, 'non_stdlib_new': non_stdlib_new, 'forbidden': forbidden_loaded}))\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = pkg_src
    timings: list[float] = []
    non_stdlib_seen: set[str] = set()
    forbidden_seen: set[str] = set()
    newly_loaded_sample: list[str] = []
    for _ in range(runs):
        proc = subprocess.run(
            [sys.executable, "-c", probe_code],
            capture_output=True,
            text=True,
            check=True,
            env=env,
        )
        rec = json.loads(proc.stdout.strip())
        timings.append(float(rec["dt_ms"]))
        non_stdlib_seen.update(rec["non_stdlib_new"])
        forbidden_seen.update(rec["forbidden"])
        newly_loaded_sample = rec["newly"]

    no_site_code = (
        "import json, sys\n"
        f"sys.path.insert(0, {pkg_src!r})\n"
        "import fast_agent.lineage\n"
        "stdlib = sys.stdlib_module_names | set(sys.builtin_module_names) | {'__main__', 'builtins', 'fast_agent', 'fast_agent.lineage'}\n"
        "non_stdlib_all = sorted(m for m in sys.modules if m.split('.')[0] not in stdlib and not m.startswith('_frozen_'))\n"
        "print(json.dumps({'non_stdlib_all': non_stdlib_all}))\n"
    )
    no_site_proc = subprocess.run(
        [sys.executable, "-S", "-c", no_site_code],
        capture_output=True,
        text=True,
        check=True,
    )
    no_site_rec = json.loads(no_site_proc.stdout.strip())

    return {
        "runs": runs,
        "timings_ms": [round(x, 4) for x in timings],
        "median_ms": round(statistics.median(timings), 4),
        "min_ms": round(min(timings), 4),
        "max_ms": round(max(timings), 4),
        "non_stdlib_new": sorted(non_stdlib_seen),
        "non_stdlib_all_no_site": no_site_rec["non_stdlib_all"],
        "forbidden_loaded": sorted(forbidden_seen),
        "newly_loaded_modules": newly_loaded_sample,
    }


def _run_concurrency_stress(base_dir: Path, *, num_workers: int = 8, events_per_worker: int = 20) -> dict[str, Any]:
    """Run multi-process `flock` append stress test and return metrics."""
    ledger_dir = base_dir / "stress_ledger"
    ledger = LineageLedger(ledger_dir)
    ledger.append(
        experiment_id="root-0",
        relation=Relation.ROOT,
        status=ExperimentStatus.COMPLETED,
        result=ExperimentResult.BASELINE,
        hypothesis="Concurrency stress baseline",
        change_summary="Baseline config",
    )

    t0 = time.perf_counter()
    ctx = multiprocessing.get_context("spawn")
    with ctx.Pool(processes=num_workers) as pool:
        results = pool.map(
            _mp_worker_append,
            [(str(ledger_dir), idx, events_per_worker) for idx in range(num_workers)],
        )
    elapsed_s = time.perf_counter() - t0

    raw_lines = [ln for ln in Path(ledger.ledger_path).read_text(encoding="utf-8").splitlines() if ln.strip()]
    corrupted_lines = 0
    seqs: list[int] = []
    for ln in raw_lines:
        try:
            obj = json.loads(ln)
            seqs.append(int(obj["seq"]))
        except Exception:
            corrupted_lines += 1

    integrity = ledger.verify_integrity(strict=True)
    events = ledger.read_events()
    nodes = ledger.nodes(strict=True)
    leftover_tmps = [p.name for p in ledger_dir.iterdir() if ".tmp." in p.name]

    expected_worker_events = num_workers * events_per_worker
    expected_total_events = 1 + expected_worker_events

    return {
        "num_workers": num_workers,
        "events_per_worker": events_per_worker,
        "worker_events_appended": sum(r["appended"] for r in results),
        "expected_worker_events": expected_worker_events,
        "total_lines": len(raw_lines),
        "expected_total_events": expected_total_events,
        "corrupted_lines": corrupted_lines,
        "seq_strictly_contiguous": seqs == list(range(1, expected_total_events + 1)),
        "node_count": len(nodes),
        "integrity_ok": bool(integrity["ok"]),
        "event_count_verified": len(events),
        "leftover_tmp_files": leftover_tmps,
        "elapsed_s": round(elapsed_s, 4),
    }


# ------------------------------------------------------------------ Core Tests (23)


def test_safe_id_and_vocabulary_validation(tmp_path: Path) -> None:
    assert validate_safe_id("exp-001.a_1") == "exp-001.a_1"
    for bad_id in ("", "   ", "../escape", "a..b", "-leading", "has space", "a" * 65, "bad/slash"):
        with pytest.raises(LineageValidationError):
            validate_safe_id(bad_id)

    ledger = LineageLedger(tmp_path)
    with pytest.raises(LineageValidationError, match="Invalid relation"):
        ledger.append(experiment_id="e0", relation="branch", status="planned")
    with pytest.raises(LineageValidationError, match="Invalid status"):
        ledger.append(experiment_id="e0", relation="root", status="finished")
    with pytest.raises(LineageValidationError, match="Invalid result"):
        ledger.append(experiment_id="e0", relation="root", status="completed", result="awesome")
    with pytest.raises(LineageValidationError, match="Invalid failure_class"):
        ledger.append(experiment_id="e0", relation="root", status="failed", failure_class="bad class!")


def test_topology_root_orphan_self_parent_cycle_and_relation_rules(tmp_path: Path) -> None:
    ledger = LineageLedger(tmp_path)

    with pytest.raises(LineageValidationError, match="existing parent_experiment_id"):
        ledger.append(
            experiment_id="c0",
            relation=Relation.CHILD,
            parent_experiment_id="root-0",
            hypothesis="h",
            changed_variables=["lr"],
        )

    with pytest.raises(LineageValidationError, match="must not declare parent_experiment_id"):
        ledger.append(
            experiment_id="root-0",
            relation=Relation.ROOT,
            parent_experiment_id="ghost",
        )

    root = ledger.append(
        experiment_id="root-0",
        relation=Relation.ROOT,
        status=ExperimentStatus.COMPLETED,
        result=ExperimentResult.BASELINE,
        hypothesis="Baseline measurement",
    )
    assert root.relation == Relation.ROOT
    assert root.parent_experiment_id is None

    with pytest.raises(LineageValidationError, match="Duplicate root"):
        ledger.append(experiment_id="root-1", relation=Relation.ROOT)

    with pytest.raises(LineageValidationError, match="own parent"):
        ledger.append(
            experiment_id="self-1",
            relation=Relation.CHILD,
            parent_experiment_id="self-1",
            hypothesis="self loop",
            changed_variables=["lr"],
        )

    with pytest.raises(LineageValidationError, match="requires parent_experiment_id"):
        ledger.append(
            experiment_id="no-parent",
            relation=Relation.CHILD,
            parent_experiment_id=None,
            hypothesis="orphan",
            changed_variables=["lr"],
        )

    with pytest.raises(LineageValidationError, match="existing parent_experiment_id"):
        ledger.append(
            experiment_id="orphan-1",
            relation=Relation.CONTROL,
            parent_experiment_id="does-not-exist",
            hypothesis="orphan control",
            changed_variables=["lr"],
        )

    for rel in (Relation.CHILD, Relation.CONTROL):
        with pytest.raises(LineageValidationError, match="non-empty changed_variables"):
            ledger.append(
                experiment_id=f"{rel}-novars",
                relation=rel,
                parent_experiment_id="root-0",
                hypothesis="Has hypothesis only",
                changed_variables=[],
            )
        with pytest.raises(LineageValidationError, match="non-empty hypothesis"):
            ledger.append(
                experiment_id=f"{rel}-nohyp",
                relation=rel,
                parent_experiment_id="root-0",
                hypothesis="   ",
                changed_variables=["lr"],
            )
        with pytest.raises(LineageValidationError, match="blank entries"):
            ledger.append(
                experiment_id=f"{rel}-blankvar",
                relation=rel,
                parent_experiment_id="root-0",
                hypothesis="Valid hyp",
                changed_variables=["lr", "  "],
            )

    with pytest.raises(LineageValidationError, match="requires non-empty hypothesis"):
        ledger.append(
            experiment_id="rep-nohyp",
            relation=Relation.REPLICATION,
            parent_experiment_id="root-0",
            hypothesis="",
        )
    with pytest.raises(LineageValidationError, match="forbids changed_variables"):
        ledger.append(
            experiment_id="rep-vars",
            relation=Relation.REPLICATION,
            parent_experiment_id="root-0",
            hypothesis="Try sneaking a var change into replication",
            changed_variables=["seed_mode"],
        )

    with pytest.raises(LineageValidationError, match="forbids changed_variables"):
        ledger.append(
            experiment_id="retry-vars",
            relation=Relation.RETRY,
            parent_experiment_id="root-0",
            changed_variables=["lr"],
        )
    retry_ok = ledger.append(
        experiment_id="retry-clean",
        relation=Relation.RETRY,
        parent_experiment_id="root-0",
        status=ExperimentStatus.PLANNED,
    )
    assert retry_ok.changed_variables == ()

    cyclic_nodes = [
        ExperimentNode(experiment_id="r0", relation=Relation.ROOT, status=ExperimentStatus.COMPLETED),
        ExperimentNode(
            experiment_id="a",
            relation=Relation.CHILD,
            parent_experiment_id="c",
            hypothesis="cycle a",
            changed_variables=("v1",),
        ),
        ExperimentNode(
            experiment_id="b",
            relation=Relation.CHILD,
            parent_experiment_id="a",
            hypothesis="cycle b",
            changed_variables=("v2",),
        ),
        ExperimentNode(
            experiment_id="c",
            relation=Relation.CHILD,
            parent_experiment_id="b",
            hypothesis="cycle c",
            changed_variables=("v3",),
        ),
    ]
    with pytest.raises(LineageValidationError, match="cycle detected"):
        validate_lineage(cyclic_nodes)

    with pytest.raises(LineageValidationError, match="exactly one 'root'"):
        validate_lineage(cyclic_nodes[1:])


def test_immutable_fields_rejected_without_corrupting_ledger(tmp_path: Path) -> None:
    ledger = LineageLedger(tmp_path)
    ledger.append(experiment_id="r0", relation=Relation.ROOT, status=ExperimentStatus.COMPLETED)
    ledger.append(
        experiment_id="e1",
        relation=Relation.CHILD,
        parent_experiment_id="r0",
        status=ExperimentStatus.PLANNED,
        hypothesis="Increase batch size for higher throughput",
        change_summary="Set batch_size=16",
        changed_variables=["batch_size"],
        metrics={"baseline_tok_s": 100.0},
    )
    ledger.append(
        experiment_id="e2",
        relation=Relation.CONTROL,
        parent_experiment_id="r0",
        status=ExperimentStatus.COMPLETED,
        hypothesis="Control run",
        change_summary="Set lr=1e-4",
        changed_variables=["lr"],
        parent_comparison_evidence="vs r0: neutral",
    )

    events_before = len(ledger.read_events())
    bytes_before = Path(ledger.ledger_path).read_bytes()

    mutations: list[dict[str, Any]] = [
        {"relation": Relation.CONTROL},
        {"parent_experiment_id": "e2"},
        {"parent_experiment_id": None},
        {"hypothesis": "Retroactively rewritten hypothesis"},
        {"change_summary": "Retroactively rewritten change summary"},
        {"changed_variables": ["batch_size", "lr"]},
        {"changed_variables": []},
    ]
    for bad_kwargs in mutations:
        with pytest.raises(LineageValidationError, match="Immutable field"):
            ledger.append(experiment_id="e1", status=ExperimentStatus.RUNNING, **bad_kwargs)

    assert len(ledger.read_events()) == events_before
    assert Path(ledger.ledger_path).read_bytes() == bytes_before

    updated = ledger.append(
        experiment_id="e1",
        relation=Relation.CHILD,
        parent_experiment_id="r0",
        hypothesis="Increase batch size for higher throughput",
        change_summary="Set batch_size=16",
        changed_variables=["batch_size"],
        status=ExperimentStatus.RUNNING,
        metrics={"warmup_tok_s": 112.0},
    )
    assert updated.status == ExperimentStatus.RUNNING
    assert updated.metrics == {"baseline_tok_s": 100.0, "warmup_tok_s": 112.0}
    assert updated.event_count == 2

    done = append_experiment(
        ledger,
        experiment_id="e1",
        status=ExperimentStatus.COMPLETED,
        result=ExperimentResult.IMPROVED,
        parent_comparison_evidence="vs r0: +18% throughput",
        metrics={"tok_s": 118.0},
    )
    assert done.status == ExperimentStatus.COMPLETED
    assert done.result == ExperimentResult.IMPROVED
    assert done.changed_variables == ("batch_size",)
    assert done.metrics == {"baseline_tok_s": 100.0, "warmup_tok_s": 112.0, "tok_s": 118.0}
    assert done.event_count == 3


def test_monotonic_status_transitions(tmp_path: Path) -> None:
    ledger = LineageLedger(tmp_path)
    ledger.append(experiment_id="r0", relation=Relation.ROOT, status=ExperimentStatus.COMPLETED)

    for target in (
        ExperimentStatus.PLANNED,
        ExperimentStatus.RUNNING,
        ExperimentStatus.COMPLETED,
        ExperimentStatus.FAILED,
        ExperimentStatus.INVALID,
    ):
        eid = f"p-to-{target}"
        ledger.append(
            experiment_id=eid,
            relation=Relation.CHILD,
            parent_experiment_id="r0",
            status=ExperimentStatus.PLANNED,
            hypothesis=f"Test planned->{target}",
            changed_variables=["v"],
        )
        node = ledger.append(experiment_id=eid, status=target)
        assert node.status == target

    for target in (
        ExperimentStatus.RUNNING,
        ExperimentStatus.COMPLETED,
        ExperimentStatus.FAILED,
        ExperimentStatus.INVALID,
    ):
        eid = f"r-to-{target}"
        ledger.append(
            experiment_id=eid,
            relation=Relation.CHILD,
            parent_experiment_id="r0",
            status=ExperimentStatus.RUNNING,
            hypothesis=f"Test running->{target}",
            changed_variables=["v"],
        )
        node = ledger.append(experiment_id=eid, status=target)
        assert node.status == target

    with pytest.raises(LineageValidationError, match="Invalid status transition"):
        ledger.append(experiment_id="r-to-running", status=ExperimentStatus.PLANNED)

    for term in (ExperimentStatus.COMPLETED, ExperimentStatus.FAILED, ExperimentStatus.INVALID):
        eid = f"r-to-{term}"
        for other in (
            ExperimentStatus.PLANNED,
            ExperimentStatus.RUNNING,
            ExperimentStatus.COMPLETED,
            ExperimentStatus.FAILED,
            ExperimentStatus.INVALID,
        ):
            if other == term:
                continue
            with pytest.raises(LineageValidationError, match="Invalid status transition"):
                ledger.append(experiment_id=eid, status=other)

    enriched_fail = ledger.append(
        experiment_id="r-to-failed",
        status=ExperimentStatus.FAILED,
        failure_class="oom",
        analysis_evidence="Peak 29GB exceeded 24GB ceiling",
    )
    assert enriched_fail.failure_class == "oom"
    assert "29GB" in enriched_fail.analysis_evidence

    enriched_done = ledger.append(
        experiment_id="r-to-completed",
        status=ExperimentStatus.COMPLETED,
        parent_comparison_evidence="vs r0: +1.1% metric",
    )
    assert enriched_done.parent_comparison_evidence == "vs r0: +1.1% metric"


def test_clean_zero_warning_happy_path(tmp_path: Path) -> None:
    ledger = LineageLedger(tmp_path)
    ledger.append(
        experiment_id="e0",
        relation=Relation.ROOT,
        status=ExperimentStatus.COMPLETED,
        result=ExperimentResult.BASELINE,
        hypothesis="Baseline FP16 decode latency",
        change_summary="Stock config",
        metrics={"tok_s": 80.0},
    )
    ledger.append(
        experiment_id="e1",
        relation=Relation.CHILD,
        parent_experiment_id="e0",
        status=ExperimentStatus.COMPLETED,
        result=ExperimentResult.IMPROVED,
        hypothesis="Jointly enable fused RoPE and tile=64",
        change_summary="fused_rope=True, tile=64",
        changed_variables=["fused_rope", "tile_size"],
        parent_comparison_evidence="vs e0: +14.2% tok/s, 0.00 max_abs_diff",
        metrics={"tok_s": 91.4},
    )
    ledger.append(
        experiment_id="e2",
        relation=Relation.CONTROL,
        parent_experiment_id="e0",
        status=ExperimentStatus.COMPLETED,
        result=ExperimentResult.NEUTRAL,
        hypothesis="Isolate fused_rope alone against e0",
        change_summary="fused_rope=True only",
        changed_variables=["fused_rope"],
        parent_comparison_evidence="vs e0: +3.1% tok/s",
        metrics={"tok_s": 82.5},
    )
    ledger.append(
        experiment_id="e3",
        relation=Relation.REPLICATION,
        parent_experiment_id="e1",
        status=ExperimentStatus.COMPLETED,
        result=ExperimentResult.REPLICATED,
        hypothesis="Replicate e1 speedup on fresh ABBA schedule",
        parent_comparison_evidence="vs e1: 91.1 tok/s (-0.3% within noise)",
        metrics={"tok_s": 91.1},
    )
    ledger.append(
        experiment_id="e4",
        relation=Relation.CHILD,
        parent_experiment_id="e1",
        status=ExperimentStatus.COMPLETED,
        result=ExperimentResult.NEUTRAL,
        hypothesis="Test prefetch + unroll together on top of e1",
        changed_variables=["prefetch", "unroll"],
        parent_comparison_evidence="vs e1: +0.2% tok/s (within noise)",
    )
    ledger.append(
        experiment_id="e5",
        relation=Relation.CONTROL,
        parent_experiment_id="e4",
        status=ExperimentStatus.COMPLETED,
        result=ExperimentResult.NEUTRAL,
        hypothesis="Ablate unroll from e4 to isolate prefetch",
        changed_variables=["unroll"],
        parent_comparison_evidence="vs e4: -0.1% tok/s",
    )
    ledger.append(
        experiment_id="e6",
        relation=Relation.CHILD,
        parent_experiment_id="e0",
        status=ExperimentStatus.FAILED,
        result=ExperimentResult.FAILED,
        hypothesis="Try tile=128",
        changed_variables=["tile_size"],
        failure_class="oom",
        analysis_evidence="Threadgroup shared memory exceeded 32KB on tile=128",
    )
    ledger.append(
        experiment_id="e7",
        relation=Relation.RETRY,
        parent_experiment_id="e6",
        status=ExperimentStatus.COMPLETED,
        result=ExperimentResult.NEUTRAL,
        hypothesis="Retry e6 after clearing host caches",
    )

    warnings = audit_lineage(ledger)
    assert warnings == [], f"Expected 0 warnings on clean tree, got {warnings}"


def test_audit_all_six_structural_warning_classes(tmp_path: Path) -> None:
    ledger1 = LineageLedger(tmp_path / "w1")
    ledger1.append(experiment_id="r0", relation=Relation.ROOT, status=ExperimentStatus.COMPLETED)
    ledger1.append(
        experiment_id="c_multi",
        relation=Relation.CHILD,
        parent_experiment_id="r0",
        status=ExperimentStatus.COMPLETED,
        result=ExperimentResult.NEUTRAL,
        hypothesis="Change both lr and wd",
        changed_variables=["lr", "wd"],
        parent_comparison_evidence="vs r0: neutral",
    )
    ledger1.append(
        experiment_id="ctrl_planned",
        relation=Relation.CONTROL,
        parent_experiment_id="r0",
        status=ExperimentStatus.PLANNED,
        hypothesis="Planned orthogonal control",
        changed_variables=["lr"],
    )
    ledger1.append(
        experiment_id="ctrl_unrelated",
        relation=Relation.CONTROL,
        parent_experiment_id="r0",
        status=ExperimentStatus.COMPLETED,
        hypothesis="Unrelated var control",
        changed_variables=["dropout"],
        parent_comparison_evidence="vs r0: neutral",
    )
    ledger1.append(
        experiment_id="ctrl_same_multi",
        relation=Relation.CONTROL,
        parent_experiment_id="r0",
        status=ExperimentStatus.COMPLETED,
        hypothesis="Same 2 vars control",
        changed_variables=["lr", "wd"],
        parent_comparison_evidence="vs r0: neutral",
    )
    ledger1.append(
        experiment_id="child_single",
        relation=Relation.CHILD,
        parent_experiment_id="r0",
        status=ExperimentStatus.COMPLETED,
        hypothesis="Single var child (not control)",
        changed_variables=["lr"],
        parent_comparison_evidence="vs r0: neutral",
    )
    w1 = audit_lineage(ledger1)
    attr_ids = {w.experiment_id for w in w1 if w.code == WarningCode.ATTRIBUTION_RISK}
    assert attr_ids == {"c_multi", "ctrl_same_multi"}

    ledger1.append(
        experiment_id="ctrl_planned",
        status=ExperimentStatus.COMPLETED,
        parent_comparison_evidence="vs r0: isolated lr",
    )
    w1_after = audit_lineage(ledger1)
    assert not any(w.code == WarningCode.ATTRIBUTION_RISK for w in w1_after)

    misuse_nodes = [
        ExperimentNode(experiment_id="r0", relation=Relation.ROOT, status=ExperimentStatus.COMPLETED),
        ExperimentNode(
            experiment_id="bad_retry",
            relation=Relation.RETRY,
            parent_experiment_id="r0",
            status=ExperimentStatus.COMPLETED,
            changed_variables=("lr",),
        ),
        ExperimentNode(
            experiment_id="bad_rep",
            relation=Relation.REPLICATION,
            parent_experiment_id="r0",
            status=ExperimentStatus.COMPLETED,
            hypothesis="Sneaky replication",
            changed_variables=("batch_size",),
            parent_comparison_evidence="vs r0: diff",
        ),
    ]
    w2 = audit_lineage(misuse_nodes)
    misuse_warnings = [w for w in w2 if w.code == WarningCode.RELATION_MISUSE]
    assert {w.experiment_id for w in misuse_warnings} == {"bad_retry", "bad_rep"}
    assert all(w.severity == "error" for w in misuse_warnings)

    legacy_dir = tmp_path / "w2_legacy"
    legacy_ledger = LineageLedger(legacy_dir)
    legacy_ledger.append(experiment_id="r0", relation=Relation.ROOT, status=ExperimentStatus.COMPLETED)
    raw_bad_event = {
        "schema_version": 1,
        "seq": 2,
        "ts": "2026-12-16T00:00:00Z",
        "event_type": "create",
        "experiment_id": "legacy_retry",
        "relation": "retry",
        "parent_experiment_id": "r0",
        "status": "completed",
        "result": "neutral",
        "hypothesis": "",
        "change_summary": "",
        "changed_variables": ["lr"],
        "parent_comparison_evidence": "",
        "analysis_evidence": "",
        "failure_class": "none",
        "metrics": {},
        "artifacts": [],
        "tags": [],
        "notes": "",
    }
    with open(legacy_ledger.ledger_path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(raw_bad_event) + "\n")
    w2_legacy = legacy_ledger.audit(strict=False)
    assert any(w.code == WarningCode.RELATION_MISUSE and w.experiment_id == "legacy_retry" for w in w2_legacy)

    ledger3 = LineageLedger(tmp_path / "w3")
    ledger3.append(experiment_id="r0", relation=Relation.ROOT, status=ExperimentStatus.COMPLETED)
    ledger3.append(
        experiment_id="c_no_ev",
        relation=Relation.CHILD,
        parent_experiment_id="r0",
        status=ExperimentStatus.COMPLETED,
        hypothesis="h1",
        changed_variables=["lr"],
    )
    ledger3.append(
        experiment_id="ctrl_no_ev",
        relation=Relation.CONTROL,
        parent_experiment_id="r0",
        status=ExperimentStatus.COMPLETED,
        hypothesis="h2",
        changed_variables=["lr"],
    )
    ledger3.append(
        experiment_id="rep_no_ev",
        relation=Relation.REPLICATION,
        parent_experiment_id="r0",
        status=ExperimentStatus.COMPLETED,
        hypothesis="h3",
    )
    ledger3.append(
        experiment_id="retry_no_ev",
        relation=Relation.RETRY,
        parent_experiment_id="r0",
        status=ExperimentStatus.COMPLETED,
    )
    ledger3.append(
        experiment_id="planned_no_ev",
        relation=Relation.CHILD,
        parent_experiment_id="r0",
        status=ExperimentStatus.PLANNED,
        hypothesis="h4",
        changed_variables=["lr"],
    )
    w3 = audit_lineage(ledger3)
    mpc_ids = {w.experiment_id for w in w3 if w.code == WarningCode.MISSING_PARENT_COMPARISON}
    assert mpc_ids == {"c_no_ev", "ctrl_no_ev", "rep_no_ev"}

    ledger4 = LineageLedger(tmp_path / "w4")
    ledger4.append(experiment_id="r0", relation=Relation.ROOT, status=ExperimentStatus.COMPLETED)
    ledger4.append(
        experiment_id="f_parent",
        relation=Relation.CHILD,
        parent_experiment_id="r0",
        status=ExperimentStatus.FAILED,
        hypothesis="failed branch",
        changed_variables=["lr"],
        failure_class="oom",
        analysis_evidence="OOM at batch=64",
    )
    ledger4.append(
        experiment_id="inv_parent",
        relation=Relation.CHILD,
        parent_experiment_id="r0",
        status=ExperimentStatus.INVALID,
        hypothesis="invalid branch",
        changed_variables=["seed"],
        failure_class="invalid_setup",
        analysis_evidence="Benchmark timer broken",
    )
    ledger4.append(
        experiment_id="child_of_failed",
        relation=Relation.CHILD,
        parent_experiment_id="f_parent",
        status=ExperimentStatus.COMPLETED,
        hypothesis="Build on failed parent",
        changed_variables=["wd"],
        parent_comparison_evidence="vs f_parent: N/A",
    )
    ledger4.append(
        experiment_id="retry_of_failed",
        relation=Relation.RETRY,
        parent_experiment_id="f_parent",
        status=ExperimentStatus.COMPLETED,
    )
    ledger4.append(
        experiment_id="child_of_invalid",
        relation=Relation.CONTROL,
        parent_experiment_id="inv_parent",
        status=ExperimentStatus.COMPLETED,
        hypothesis="Control on invalid parent",
        changed_variables=["wd"],
        parent_comparison_evidence="vs inv_parent: N/A",
    )
    ledger4.append(
        experiment_id="retry_of_invalid",
        relation=Relation.RETRY,
        parent_experiment_id="inv_parent",
        status=ExperimentStatus.COMPLETED,
    )
    w4 = audit_lineage(ledger4)
    wp_ids = {w.experiment_id for w in w4 if w.code == WarningCode.WEAK_PARENT}
    assert wp_ids == {"child_of_failed", "child_of_invalid", "retry_of_invalid"}

    ledger5 = LineageLedger(tmp_path / "w5")
    ledger5.append(experiment_id="r0", relation=Relation.ROOT, status=ExperimentStatus.COMPLETED)
    ledger5.append(
        experiment_id="imp1",
        relation=Relation.CHILD,
        parent_experiment_id="r0",
        status=ExperimentStatus.COMPLETED,
        result=ExperimentResult.IMPROVED,
        hypothesis="Faster kernel",
        changed_variables=["kernel"],
        parent_comparison_evidence="vs r0: +12%",
    )
    assert {w.experiment_id for w in audit_lineage(ledger5) if w.code == WarningCode.UNREPLICATED_IMPROVEMENT} == {"imp1"}

    ledger5.append(
        experiment_id="rep_planned",
        relation=Relation.REPLICATION,
        parent_experiment_id="imp1",
        status=ExperimentStatus.PLANNED,
        hypothesis="Replicate imp1",
    )
    assert {w.experiment_id for w in audit_lineage(ledger5) if w.code == WarningCode.UNREPLICATED_IMPROVEMENT} == {"imp1"}

    ledger5.append(
        experiment_id="rep_failed_confirm",
        relation=Relation.REPLICATION,
        parent_experiment_id="imp1",
        status=ExperimentStatus.COMPLETED,
        result=ExperimentResult.NOT_REPLICATED,
        hypothesis="Attempt replication",
        parent_comparison_evidence="vs imp1: speedup vanished",
    )
    assert {w.experiment_id for w in audit_lineage(ledger5) if w.code == WarningCode.UNREPLICATED_IMPROVEMENT} == {"imp1"}

    ledger5.append(
        experiment_id="rep_planned",
        status=ExperimentStatus.COMPLETED,
        result=ExperimentResult.IMPROVED,
        parent_comparison_evidence="vs imp1: +11.9% confirmed",
    )
    assert not any(w.code == WarningCode.UNREPLICATED_IMPROVEMENT for w in audit_lineage(ledger5))

    ledger6 = LineageLedger(tmp_path / "w6")
    ledger6.append(experiment_id="r0", relation=Relation.ROOT, status=ExperimentStatus.COMPLETED)
    ledger6.append(
        experiment_id="f_neither",
        relation=Relation.CHILD,
        parent_experiment_id="r0",
        status=ExperimentStatus.FAILED,
        hypothesis="h1",
        changed_variables=["a"],
    )
    ledger6.append(
        experiment_id="f_only_ev",
        relation=Relation.CHILD,
        parent_experiment_id="r0",
        status=ExperimentStatus.FAILED,
        hypothesis="h2",
        changed_variables=["b"],
        analysis_evidence="Crashed at step 10",
        failure_class="none",
    )
    ledger6.append(
        experiment_id="f_only_cls",
        relation=Relation.CHILD,
        parent_experiment_id="r0",
        status=ExperimentStatus.INVALID,
        hypothesis="h3",
        changed_variables=["c"],
        failure_class="timeout",
        analysis_evidence="",
    )
    ledger6.append(
        experiment_id="f_complete",
        relation=Relation.CHILD,
        parent_experiment_id="r0",
        status=ExperimentStatus.FAILED,
        hypothesis="h4",
        changed_variables=["d"],
        failure_class="oom",
        analysis_evidence="Peak 30GB > 24GB",
    )
    w6 = audit_lineage(ledger6)
    fma_ids = {w.experiment_id for w in w6 if w.code == WarningCode.FAILED_BRANCH_MISSING_ANALYSIS}
    assert fma_ids == {"f_neither", "f_only_ev", "f_only_cls"}


def test_leak_redaction_paths_and_secrets(tmp_path: Path) -> None:
    mac_path = _synthetic_home_mac("alice", "work/secret_proj/run.py")
    linux_path = _synthetic_home_linux("bob", "ml/data.bin")
    tilde_path = _synthetic_tilde("models/ckpt.safetensors")
    real_home_path = str(Path.home() / "private_dir" / "file.txt")
    repo_dir = tmp_path / "repo"
    run_dir = tmp_path / "run_out"
    repo_dir.mkdir()
    run_dir.mkdir()

    tok_sk = "sk-" + "proj-AbCdEf1234567890"
    tok_ghp = "ghp_" + "1234567890AbCdEfGhIj"
    tok_hf = "hf_" + "XyZ9876543210AbCd"
    tok_bearer = "Bearer " + "eyJhbGciOiJIUzI1NiJ9.payload.sig123"
    kv_hf = "HF_TOKEN=" + tok_hf
    kv_api = "OPENAI_API_KEY=" + tok_sk
    kv_plain_api = "API_KEY=plain_secret_value_99"

    sample = (
        f"paths: {mac_path} | {linux_path} | {tilde_path} | {real_home_path} | "
        f"{repo_dir}/pkg/mod.py | {run_dir}/verdict.json | "
        f"creds: {kv_hf} {kv_api} {kv_plain_api} bare={tok_sk} {tok_ghp} {tok_hf} auth={tok_bearer}"
    )
    redacted = redact_leaks(sample, repo_dir=repo_dir, run_dir=run_dir)
    assert redact_leaks(redacted, repo_dir=repo_dir, run_dir=run_dir) == redacted

    for forbidden in (
        "alice",
        "bob",
        str(Path.home()),
        tok_sk,
        tok_ghp,
        tok_hf,
        "eyJhbGciOiJIUzI1NiJ9",
        "plain_secret_value_99",
    ):
        assert forbidden not in redacted, f"Leak survived redaction: {forbidden!r} in {redacted!r}"

    assert "$HOME/work/secret_proj/run.py" in redacted
    assert "$HOME/ml/data.bin" in redacted
    assert "$HOME/models/ckpt.safetensors" in redacted
    assert "$HOME/private_dir/file.txt" in redacted
    assert "pkg/mod.py" in redacted
    assert "<run_dir>/verdict.json" in redacted
    assert "HF_TOKEN=<REDACTED>" in redacted
    assert "OPENAI_API_KEY=<REDACTED>" in redacted
    assert "API_KEY=<REDACTED>" in redacted
    assert "Bearer <REDACTED>" in redacted

    ledger = LineageLedger(run_dir, repo_dir=repo_dir)
    ledger.append(
        experiment_id="root-leak-test",
        relation=Relation.ROOT,
        status=ExperimentStatus.COMPLETED,
        result=ExperimentResult.BASELINE,
        hypothesis=f"Loaded from {mac_path} with {kv_hf}",
        change_summary=f"Auth {tok_bearer} and {tok_ghp}",
        notes=f"Bare {tok_sk} at {real_home_path}",
        artifacts=[f"{linux_path}", f"{tilde_path}"],
        metadata={"API_KEY": "secret_in_dict_val", "HF_TOKEN": "hf_dict_secret_12345", "path": real_home_path},
    )
    md_path = run_dir / "lineage.md"
    json_path = run_dir / "lineage.json"
    ledger.render_markdown(output_path=md_path)
    ledger.render_json(output_path=json_path)

    for disk_file in (Path(ledger.ledger_path), md_path, json_path):
        raw = disk_file.read_text(encoding="utf-8")
        for forbidden in (
            "alice",
            "bob",
            str(Path.home()),
            tok_sk,
            tok_ghp,
            tok_hf,
            "secret_in_dict_val",
            "hf_dict_secret_12345",
            "eyJhbGciOiJIUzI1NiJ9",
        ):
            assert forbidden not in raw, f"Leak {forbidden!r} found in {disk_file.name}"


def test_render_markdown_json_atomic_and_corruption_guards(tmp_path: Path) -> None:
    ledger = LineageLedger(tmp_path)
    ledger.append(
        experiment_id="e0",
        relation=Relation.ROOT,
        status=ExperimentStatus.COMPLETED,
        result=ExperimentResult.BASELINE,
        hypothesis="Root baseline",
    )
    ledger.append(
        experiment_id="e1",
        relation=Relation.CHILD,
        parent_experiment_id="e0",
        status=ExperimentStatus.COMPLETED,
        result=ExperimentResult.IMPROVED,
        hypothesis="Try faster tiling",
        changed_variables=["tile_m", "tile_n"],
        parent_comparison_evidence="vs e0: +15% speedup",
    )

    md_path = tmp_path / "report" / "lineage.md"
    json_path = tmp_path / "report" / "lineage.json"
    md_text = render_lineage_markdown(ledger, output_path=md_path)
    json_text = render_lineage_json(ledger, output_path=json_path)

    assert md_path.read_text(encoding="utf-8") == md_text
    assert json_path.read_text(encoding="utf-8") == json_text
    assert not [p for p in (tmp_path / "report").iterdir() if ".tmp." in p.name]

    parsed = json.loads(json_text)
    assert parsed["schema_version"] == 1
    assert parsed["root_experiment_id"] == "e0"
    assert parsed["summary"]["total_experiments"] == 2
    assert parsed["summary"]["clean"] is False
    codes = {w["code"] for w in parsed["warnings"]}
    assert codes == {WarningCode.ATTRIBUTION_RISK, WarningCode.UNREPLICATED_IMPROVEMENT}
    assert "e0 [root]" in md_text
    assert "`-- e1 [child]" in md_text
    assert "attribution_risk" in md_text
    assert "unreplicated_improvement" in md_text

    with open(ledger.ledger_path, "a", encoding="utf-8") as fh:
        fh.write("{corrupted json line\n")
    with pytest.raises(LineageCorruptionError, match="Corrupted JSON"):
        ledger.read_events()

    seq_ledger = LineageLedger(tmp_path / "custom.jsonl")
    seq_ledger.append(experiment_id="r0", relation=Relation.ROOT, status=ExperimentStatus.COMPLETED)
    assert seq_ledger.ledger_path.endswith("custom.jsonl")
    assert seq_ledger.lock_path.endswith("custom.lock")
    bad_seq_event = seq_ledger.read_events()[0].to_dict()
    bad_seq_event["seq"] = 99
    bad_seq_event["event_type"] = "update"
    with open(seq_ledger.ledger_path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(bad_seq_event) + "\n")
    with pytest.raises(LineageCorruptionError, match="Non-monotonic sequence"):
        seq_ledger.read_events()

    dedup_ledger = LineageLedger(tmp_path / "dedup")
    dedup_ledger.append(experiment_id="r0", relation=Relation.ROOT, status=ExperimentStatus.COMPLETED)
    dedup_node = dedup_ledger.append(
        experiment_id="c0",
        relation=Relation.CHILD,
        parent_experiment_id="r0",
        status=ExperimentStatus.COMPLETED,
        hypothesis="Single var repeated",
        changed_variables=["lr", "lr"],
        parent_comparison_evidence="vs r0: neutral",
    )
    assert dedup_node.changed_variables == ("lr",)
    assert audit_lineage(dedup_ledger) == []

    sym_dir = tmp_path / "sym"
    sym_dir.mkdir()
    target = tmp_path / "real.jsonl"
    target.write_text("", encoding="utf-8")
    (sym_dir / "experiments.jsonl").symlink_to(target)
    sym_ledger = LineageLedger(sym_dir)
    with pytest.raises(LineageValidationError, match="symlink"):
        sym_ledger.append(experiment_id="r0", relation=Relation.ROOT)


def test_in_process_multithreaded_append_safety(tmp_path: Path) -> None:
    import threading

    ledger = LineageLedger(tmp_path / "threaded")
    ledger.append(experiment_id="r0", relation=Relation.ROOT, status=ExperimentStatus.COMPLETED)
    errors: list[Exception] = []

    def _worker(tid: int) -> None:
        try:
            local_ledger = LineageLedger(tmp_path / "threaded")
            for k in range(10):
                eid = f"t{tid}-e{k}"
                local_ledger.append(
                    experiment_id=eid,
                    relation=Relation.CHILD,
                    parent_experiment_id="r0",
                    status=ExperimentStatus.COMPLETED,
                    hypothesis=f"Thread {tid} step {k}",
                    changed_variables=[f"v_{tid}_{k}"],
                    parent_comparison_evidence="vs r0: ok",
                )
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []
    assert ledger.verify_integrity(strict=True)["event_count"] == 41
    assert audit_lineage(ledger) == []


def test_multiprocess_flock_concurrency_stress(tmp_path: Path) -> None:
    metrics = _run_concurrency_stress(tmp_path, num_workers=8, events_per_worker=20)
    assert metrics["worker_events_appended"] == 160
    assert metrics["total_lines"] == 161
    assert metrics["corrupted_lines"] == 0
    assert metrics["seq_strictly_contiguous"] is True
    assert metrics["integrity_ok"] is True
    assert metrics["event_count_verified"] == 161
    assert metrics["node_count"] == 1 + 8 * 10
    assert metrics["leftover_tmp_files"] == []


def test_multiprocess_duplicate_root_race(tmp_path: Path) -> None:
    race_dir = tmp_path / "root_race"
    ctx = multiprocessing.get_context("spawn")
    with ctx.Pool(processes=8) as pool:
        outcomes = pool.map(_mp_worker_root_race, [(str(race_dir), i) for i in range(8)])
    winners = [o for o in outcomes if o[1]]
    losers = [o for o in outcomes if not o[1]]
    assert len(winners) == 1, f"Expected exactly 1 root winner, got {outcomes}"
    assert len(losers) == 7
    ledger = LineageLedger(race_dir)
    assert len(ledger.read_events()) == 1
    assert len(ledger.nodes()) == 1


def test_bare_import_latency_and_stdlib_only() -> None:
    result = _measure_bare_import_latency(runs=10)
    assert result["non_stdlib_new"] == [], f"Non-stdlib newly loaded modules: {result['non_stdlib_new']}"
    assert result["non_stdlib_all_no_site"] == [], f"Non-stdlib modules under -S: {result['non_stdlib_all_no_site']}"
    assert result["forbidden_loaded"] == [], f"Forbidden third-party modules loaded: {result['forbidden_loaded']}"
    assert result["median_ms"] < 10.0, f"Bare import median >= 10 ms: {result}"


# ------------------------------------------------------------------ Blind-Review Regression Tests (P0-1..4, P1-1..7)


def test_p0_1_unreplicated_improvement_allowlist_and_clean_replication(tmp_path: Path) -> None:
    ledger = LineageLedger(tmp_path)
    ledger.append(experiment_id="r0", relation=Relation.ROOT, status=ExperimentStatus.COMPLETED)
    ledger.append(
        experiment_id="imp",
        relation=Relation.CHILD,
        parent_experiment_id="r0",
        status=ExperimentStatus.COMPLETED,
        result=ExperimentResult.IMPROVED,
        hypothesis="Improve kernel throughput",
        changed_variables=["tile_k"],
        parent_comparison_evidence="vs r0: +10% tok/s",
    )

    rep_omitted = ledger.append(
        experiment_id="rep-omitted",
        relation=Relation.REPLICATION,
        parent_experiment_id="imp",
        status=ExperimentStatus.COMPLETED,
        hypothesis="Replicate imp without explicit result",
        parent_comparison_evidence="vs imp: noisy run",
    )
    assert rep_omitted.result == ExperimentResult.INCONCLUSIVE
    assert any(w.code == WarningCode.UNREPLICATED_IMPROVEMENT and w.experiment_id == "imp" for w in audit_lineage(ledger))

    for idx, non_conf in enumerate(
        (ExperimentResult.NEUTRAL, ExperimentResult.INCONCLUSIVE, ExperimentResult.BASELINE, ExperimentResult.NOT_REPLICATED)
    ):
        ledger.append(
            experiment_id=f"rep-nonconf-{idx}",
            relation=Relation.REPLICATION,
            parent_experiment_id="imp",
            status=ExperimentStatus.COMPLETED,
            result=non_conf,
            hypothesis=f"Non-confirming replication {non_conf}",
            parent_comparison_evidence="vs imp: inconclusive",
        )
    assert any(w.code == WarningCode.UNREPLICATED_IMPROVEMENT and w.experiment_id == "imp" for w in audit_lineage(ledger))

    dirty_nodes = [
        ExperimentNode(experiment_id="r0", relation=Relation.ROOT, status=ExperimentStatus.COMPLETED, result=ExperimentResult.BASELINE),
        ExperimentNode(
            experiment_id="imp",
            relation=Relation.CHILD,
            parent_experiment_id="r0",
            status=ExperimentStatus.COMPLETED,
            result=ExperimentResult.IMPROVED,
            hypothesis="h",
            changed_variables=("tile_k",),
            parent_comparison_evidence="vs r0: +10%",
        ),
        ExperimentNode(
            experiment_id="rep-dirty",
            relation=Relation.REPLICATION,
            parent_experiment_id="imp",
            status=ExperimentStatus.COMPLETED,
            result=ExperimentResult.REPLICATED,
            hypothesis="Dirty replication that sneaks in a variable change",
            changed_variables=("extra_var",),
            parent_comparison_evidence="vs imp: +10%",
        ),
    ]
    dirty_warnings = audit_lineage(dirty_nodes)
    assert any(w.code == WarningCode.RELATION_MISUSE and w.experiment_id == "rep-dirty" for w in dirty_warnings)
    assert any(w.code == WarningCode.UNREPLICATED_IMPROVEMENT and w.experiment_id == "imp" for w in dirty_warnings)

    ledger.append(
        experiment_id="rep-clean-ok",
        relation=Relation.REPLICATION,
        parent_experiment_id="imp",
        status=ExperimentStatus.COMPLETED,
        result=ExperimentResult.REPLICATED,
        hypothesis="Clean confirming replication",
        parent_comparison_evidence="vs imp: +9.9% confirmed",
    )
    assert not any(w.code == WarningCode.UNREPLICATED_IMPROVEMENT for w in audit_lineage(ledger))


def test_p0_2_missing_newline_healing_and_partial_write_rollback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ledger = LineageLedger(tmp_path)
    ledger.append(experiment_id="r0", relation=Relation.ROOT, status=ExperimentStatus.COMPLETED)

    raw = Path(ledger.ledger_path).read_bytes()
    assert raw.endswith(b"\n")
    Path(ledger.ledger_path).write_bytes(raw.rstrip(b"\n"))

    ledger.append(
        experiment_id="c1",
        relation=Relation.CHILD,
        parent_experiment_id="r0",
        status=ExperimentStatus.COMPLETED,
        hypothesis="Append after missing trailing LF",
        changed_variables=["lr"],
        parent_comparison_evidence="vs r0: ok",
    )
    lines = Path(ledger.ledger_path).read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert ledger.verify_integrity(strict=True)["event_count"] == 2

    bytes_before = Path(ledger.ledger_path).read_bytes()
    real_write = os.write

    def _partial_fail_write(fd: int, data: Any) -> int:
        buf = bytes(data)
        if b'"c2-partial"' in buf:
            real_write(fd, buf[: max(1, len(buf) // 2)])
            raise OSError("Simulated ENOSPC mid-write")
        return real_write(fd, data)

    monkeypatch.setattr(os, "write", _partial_fail_write)
    with pytest.raises(OSError, match="ENOSPC"):
        ledger.append(
            experiment_id="c2-partial",
            relation=Relation.CHILD,
            parent_experiment_id="r0",
            status=ExperimentStatus.PLANNED,
            hypothesis="Should roll back cleanly",
            changed_variables=["wd"],
        )
    monkeypatch.undo()
    assert Path(ledger.ledger_path).read_bytes() == bytes_before
    assert ledger.verify_integrity(strict=True)["event_count"] == 2

    real_fsync = os.fsync
    fsync_calls = {"n": 0}

    def _fail_first_fsync(fd: int) -> None:
        fsync_calls["n"] += 1
        if fsync_calls["n"] == 1:
            raise OSError("Simulated EIO on fsync")
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", _fail_first_fsync)
    with pytest.raises(OSError, match="EIO"):
        ledger.append(
            experiment_id="c3-fsync-fail",
            relation=Relation.CHILD,
            parent_experiment_id="r0",
            status=ExperimentStatus.PLANNED,
            hypothesis="Should roll back on fsync error",
            changed_variables=["wd"],
        )
    monkeypatch.undo()
    assert Path(ledger.ledger_path).read_bytes() == bytes_before
    assert ledger.verify_integrity(strict=True)["event_count"] == 2


def test_p0_3_status_result_coupling_matrix(tmp_path: Path) -> None:
    ledger = LineageLedger(tmp_path)
    ledger.append(experiment_id="r0", relation=Relation.ROOT, status=ExperimentStatus.COMPLETED)

    for st, allowed in ALLOWED_RESULTS_BY_STATUS.items():
        for res in lineage.VALID_RESULTS:
            if res in allowed:
                continue
            with pytest.raises(LineageValidationError, match="Incompatible status/result"):
                ledger.append(
                    experiment_id=f"bad-{st}-{res}",
                    relation=Relation.CHILD,
                    parent_experiment_id="r0",
                    status=st,
                    result=res,
                    hypothesis="Invalid pair",
                    changed_variables=["v"],
                )

    ledger.append(
        experiment_id="to-fail",
        relation=Relation.CHILD,
        parent_experiment_id="r0",
        status=ExperimentStatus.RUNNING,
        hypothesis="Will fail",
        changed_variables=["v"],
    )
    failed_node = ledger.append(experiment_id="to-fail", status=ExperimentStatus.FAILED)
    assert failed_node.result == ExperimentResult.FAILED

    ledger.append(
        experiment_id="to-inv",
        relation=Relation.CHILD,
        parent_experiment_id="r0",
        status=ExperimentStatus.PLANNED,
        hypothesis="Will become invalid",
        changed_variables=["v"],
    )
    inv_node = ledger.append(experiment_id="to-inv", status=ExperimentStatus.INVALID)
    assert inv_node.result == ExperimentResult.INVALID

    with pytest.raises(LineageValidationError, match="Incompatible status/result"):
        validate_lineage(
            [
                ExperimentNode(experiment_id="r0", relation=Relation.ROOT, status=ExperimentStatus.COMPLETED, result=ExperimentResult.BASELINE),
                ExperimentNode(
                    experiment_id="bad",
                    relation=Relation.CHILD,
                    parent_experiment_id="r0",
                    status=ExperimentStatus.FAILED,
                    result=ExperimentResult.IMPROVED,
                    hypothesis="impossible",
                    changed_variables=("v",),
                ),
            ]
        )

    non_completed_improved = [
        ExperimentNode(experiment_id="r0", relation=Relation.ROOT, status=ExperimentStatus.COMPLETED, result=ExperimentResult.BASELINE),
        ExperimentNode(
            experiment_id="stale-imp",
            relation=Relation.CHILD,
            parent_experiment_id="r0",
            status=ExperimentStatus.FAILED,
            result=ExperimentResult.IMPROVED,
            hypothesis="failed node with bogus improved result",
            changed_variables=("v",),
            failure_class="oom",
            analysis_evidence="OOM",
        ),
    ]
    assert not any(w.code == WarningCode.UNREPLICATED_IMPROVEMENT for w in audit_lineage(non_completed_improved))


def test_p0_4_symlink_toctou_and_run_dir_leaf_guards(tmp_path: Path) -> None:
    real_dir = tmp_path / "real_run"
    real_dir.mkdir()
    link_run = tmp_path / "link_run"
    link_run.symlink_to(real_dir)
    sym_run_ledger = LineageLedger(link_run)
    with pytest.raises(LineageValidationError, match="symlinked run directory"):
        sym_run_ledger.append(experiment_id="r0", relation=Relation.ROOT)
    with pytest.raises(LineageValidationError, match="symlinked run directory"):
        sym_run_ledger.read_events()

    anc_real = tmp_path / "anc_real"
    anc_real.mkdir()
    anc_link = tmp_path / "anc_link"
    anc_link.symlink_to(anc_real)
    ok_ledger = LineageLedger(anc_link / "nested_run")
    ok_ledger.append(experiment_id="r0", relation=Relation.ROOT, status=ExperimentStatus.COMPLETED)
    assert len(ok_ledger.read_events()) == 1

    sym_f_dir = tmp_path / "sym_file_dir"
    sym_f_dir.mkdir()
    target_jsonl = tmp_path / "outside.jsonl"
    target_jsonl.write_text("", encoding="utf-8")
    (sym_f_dir / "experiments.jsonl").symlink_to(target_jsonl)
    sym_f_ledger = LineageLedger(sym_f_dir)
    with pytest.raises(LineageValidationError, match="symlinked ledger file"):
        sym_f_ledger.read_events()
    with pytest.raises(LineageValidationError, match="symlinked ledger file"):
        sym_f_ledger.append(experiment_id="r0", relation=Relation.ROOT)

    sym_l_dir = tmp_path / "sym_lock_dir"
    sym_l_dir.mkdir()
    target_lock = tmp_path / "outside.lock"
    target_lock.write_text("", encoding="utf-8")
    (sym_l_dir / "experiments.lock").symlink_to(target_lock)
    with pytest.raises(LineageValidationError, match="symlinked lock file"):
        LineageLedger(sym_l_dir).append(experiment_id="r0", relation=Relation.ROOT)

    dir_as_file = tmp_path / "dir_as_ledger"
    (dir_as_file / "experiments.jsonl").mkdir(parents=True)
    with pytest.raises(LineageValidationError, match="non-regular ledger file"):
        LineageLedger(dir_as_file).read_events()


def test_p1_1_broadened_leak_redaction_and_title(tmp_path: Path) -> None:
    win_u = "".join(("U", "sers"))
    win_fwd = f"C:/{win_u}/alice/project/run.py"
    win_bs = f"C:\\{win_u}\\bob\\project\\run.py"
    win_json_esc = f"C:\\\\{win_u}\\\\carol\\\\project\\\\run.py"

    stripe_tok = "sk_" + "live_51AbCdEfGhIjKlMnOp"
    sample = (
        'json={"api_key": "json_secret_1", "HF_TOKEN": "hf_jsonSecret999"} '
        "hdr1=X-API-Key: header_secret_2 "
        "hdr2=X-Auth-Token: header_tok_3 "
        "env1=GITHUB_TOKEN=gh_env_secret_4 "
        "env2=CLOUDFLARE_API_TOKEN=cf_env_secret_5 "
        "env3=DB_PASSWORD=db_pass_6 password=plain_pass_7 "
        "url1=https://api.example.com/v1?token=q_tok_8&page=2 "
        "url2=https://api.example.com/v1?a=1&token=q_tok_9 "
        "auth1=Authorization: Basic dXNlcjpwYXNzMTI= "
        "auth2=Authorization: Token tok_hdr_10 "
        "auth3=Authorization: Bearer eyJ_bearer_11 "
        "dsn=https://dbuser:dbsecret12@db.internal:5432/prod "
        f"stripe={stripe_tok} "
        f"paths={win_fwd} | {win_bs} | {win_json_esc} "
        "safe: max_tokens=4096 tok_s=91.4 token_count=128"
    )
    out = redact_leaks(sample)
    assert redact_leaks(out) == out

    for secret in (
        "json_secret_1",
        "hf_jsonSecret999",
        "header_secret_2",
        "header_tok_3",
        "gh_env_secret_4",
        "cf_env_secret_5",
        "db_pass_6",
        "plain_pass_7",
        "q_tok_8",
        "q_tok_9",
        "dXNlcjpwYXNzMTI=",
        "tok_hdr_10",
        "eyJ_bearer_11",
        "dbuser",
        "dbsecret12",
        stripe_tok,
        "alice",
        "bob",
        "carol",
    ):
        assert secret not in out, f"Secret/path survived redaction: {secret!r} in {out!r}"

    assert "max_tokens=4096" in out
    assert "tok_s=91.4" in out
    assert "token_count=128" in out
    assert "page=2" in out

    redacted_dict = redact_value(
        {
            "api_key": 12345678,
            "GITHUB_TOKEN": ["tok_a", "tok_b"],
            "X-API-Key": {"raw": "nested_secret"},
            "password": True,
            "max_tokens": 4096,
            "tok_s": 91.4,
        }
    )
    assert isinstance(redacted_dict, dict)
    assert redacted_dict["api_key"] == "<REDACTED>"
    assert redacted_dict["GITHUB_TOKEN"] == "<REDACTED>"
    assert redacted_dict["X-API-Key"] == "<REDACTED>"
    assert redacted_dict["password"] == "<REDACTED>"
    assert redacted_dict["max_tokens"] == 4096
    assert redacted_dict["tok_s"] == 91.4

    ledger = LineageLedger(tmp_path)
    ledger.append(experiment_id="r0", relation=Relation.ROOT, status=ExperimentStatus.COMPLETED)
    md = render_lineage_markdown(ledger, title=f"Run at {win_fwd} with {stripe_tok}\n## Injected")
    assert "alice" not in md
    assert stripe_tok not in md
    assert "\n## Injected" not in md
    assert md.splitlines()[0].startswith("# Run at $HOME/project/run.py")


def test_p1_2_audit_lineage_matches_ledger_audit_on_legacy_logs(tmp_path: Path) -> None:
    ledger = LineageLedger(tmp_path)
    ledger.append(experiment_id="r0", relation=Relation.ROOT, status=ExperimentStatus.COMPLETED)
    legacy_bad = {
        "schema_version": 1,
        "seq": 2,
        "ts": "2026-12-16T00:00:00Z",
        "event_type": "create",
        "experiment_id": "legacy-retry",
        "relation": "retry",
        "parent_experiment_id": "r0",
        "status": "completed",
        "result": "neutral",
        "changed_variables": ["lr"],
    }
    with open(ledger.ledger_path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(legacy_bad) + "\n")

    w_fn = audit_lineage(ledger)
    w_meth = ledger.audit()
    assert w_fn == w_meth
    assert any(w.code == WarningCode.RELATION_MISUSE and w.experiment_id == "legacy-retry" for w in w_fn)

    assert "legacy-retry" in render_lineage_markdown(ledger)
    assert "legacy-retry" in render_lineage_json(ledger)
    with pytest.raises(LineageValidationError):
        validate_lineage(ledger)


def test_p1_3_malformed_jsonl_types_raise_corruption_error(tmp_path: Path) -> None:
    base_event = {
        "schema_version": 1,
        "seq": 1,
        "ts": "2026-12-16T00:00:00Z",
        "event_type": "create",
        "experiment_id": "r0",
        "relation": "root",
        "parent_experiment_id": None,
        "status": "completed",
        "result": "baseline",
        "changed_variables": [],
        "artifacts": [],
        "tags": [],
        "metrics": {},
        "metadata": {},
    }
    bad_mutations: list[dict[str, Any]] = [
        {"seq": True},
        {"schema_version": True},
        {"schema_version": 99},
        {"event_type": "delete"},
        {"changed_variables": "lr"},
        {"changed_variables": [123]},
        {"artifacts": "verdict.json"},
        {"tags": {"a": 1}},
        {"metrics": ["not", "a", "dict"]},
        {"metadata": "not-a-dict"},
        {"experiment_id": 123},
        {"parent_experiment_id": 456},
    ]
    for idx, mut in enumerate(bad_mutations):
        d = tmp_path / f"bad_{idx}"
        d.mkdir()
        ev = {**base_event, **mut}
        (d / "experiments.jsonl").write_text(json.dumps(ev) + "\n", encoding="utf-8")
        with pytest.raises(LineageCorruptionError):
            LineageLedger(d).read_events()

    utf8_dir = tmp_path / "bad_utf8"
    utf8_dir.mkdir()
    (utf8_dir / "experiments.jsonl").write_bytes(b"\xff\xfe\xfd\n")
    with pytest.raises(LineageCorruptionError, match="UTF-8"):
        LineageLedger(utf8_dir).read_events()

    with pytest.raises(LineageValidationError):
        ExperimentNode.from_dict({"experiment_id": "e1", "relation": "child", "changed_variables": "lr"})


def test_p1_4_nan_and_infinity_rejected_before_disk_write(tmp_path: Path) -> None:
    ledger = LineageLedger(tmp_path)
    ledger.append(experiment_id="r0", relation=Relation.ROOT, status=ExperimentStatus.COMPLETED)
    bytes_before = Path(ledger.ledger_path).read_bytes()

    for bad_val in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(LineageValidationError, match="NaN|Infinity|JSON"):
            ledger.append(
                experiment_id="bad-num",
                relation=Relation.CHILD,
                parent_experiment_id="r0",
                status=ExperimentStatus.PLANNED,
                hypothesis="Bad float",
                changed_variables=["lr"],
                metrics={"loss": bad_val},
            )
    assert Path(ledger.ledger_path).read_bytes() == bytes_before

    out_json = tmp_path / "never_written.json"
    bad_node = ExperimentNode(
        experiment_id="r0",
        relation=Relation.ROOT,
        status=ExperimentStatus.COMPLETED,
        result=ExperimentResult.BASELINE,
        metrics={"loss": float("nan")},
    )
    with pytest.raises(LineageValidationError, match="NaN|Infinity|JSON"):
        render_lineage_json([bad_node], output_path=out_json)
    assert not out_json.exists()


def test_p1_5_audit_edge_cases_dedup_failure_class_empty_vars_dangling_parent() -> None:
    nodes = [
        ExperimentNode(experiment_id="r0", relation=Relation.ROOT, status=ExperimentStatus.COMPLETED, result=ExperimentResult.BASELINE),
        ExperimentNode(
            experiment_id="dup-var",
            relation=Relation.CHILD,
            parent_experiment_id="r0",
            status=ExperimentStatus.COMPLETED,
            result=ExperimentResult.NEUTRAL,
            hypothesis="Repeated var",
            changed_variables=("lr", "lr"),
            parent_comparison_evidence="vs r0: neutral",
        ),
        ExperimentNode(
            experiment_id="fail-upper-none",
            relation=Relation.CHILD,
            parent_experiment_id="r0",
            status=ExperimentStatus.FAILED,
            result=ExperimentResult.FAILED,
            hypothesis="Failed",
            changed_variables=("bs",),
            failure_class=" None ",
            analysis_evidence="Has text but failure_class is None",
        ),
        ExperimentNode(
            experiment_id="empty-child",
            relation=Relation.CHILD,
            parent_experiment_id="r0",
            status=ExperimentStatus.COMPLETED,
            result=ExperimentResult.NEUTRAL,
            hypothesis="Missing vars",
            changed_variables=(),
            parent_comparison_evidence="vs r0: neutral",
        ),
        ExperimentNode(
            experiment_id="empty-ctrl",
            relation=Relation.CONTROL,
            parent_experiment_id="r0",
            status=ExperimentStatus.COMPLETED,
            result=ExperimentResult.NEUTRAL,
            hypothesis="Missing vars ctrl",
            changed_variables=(),
            parent_comparison_evidence="vs r0: neutral",
        ),
        ExperimentNode(
            experiment_id="dangling-child",
            relation=Relation.CHILD,
            parent_experiment_id="ghost-parent",
            status=ExperimentStatus.COMPLETED,
            result=ExperimentResult.NEUTRAL,
            hypothesis="Dangling",
            changed_variables=("lr",),
            parent_comparison_evidence="vs ghost: N/A",
        ),
    ]
    warnings = audit_lineage(nodes)
    assert not any(w.code == WarningCode.ATTRIBUTION_RISK and w.experiment_id == "dup-var" for w in warnings)
    assert any(w.code == WarningCode.FAILED_BRANCH_MISSING_ANALYSIS and w.experiment_id == "fail-upper-none" for w in warnings)
    misuse_ids = {w.experiment_id for w in warnings if w.code == WarningCode.RELATION_MISUSE}
    assert {"empty-child", "empty-ctrl"} <= misuse_ids
    dangling_w = [w for w in warnings if w.code == WarningCode.WEAK_PARENT and w.experiment_id == "dangling-child"]
    assert len(dangling_w) == 1 and dangling_w[0].details.get("parent_status") == "missing"


def test_p1_6_atomic_write_preserves_existing_tmp_and_lock_reentrancy_weakref(tmp_path: Path) -> None:
    import gc
    import threading

    dst = tmp_path / "target.txt"
    next_nonce = lineage._TMP_COUNTER + 1
    colliding_tmp = tmp_path / f".{dst.name}.tmp.{os.getpid()}.{threading.get_ident()}.{next_nonce}"
    colliding_tmp.write_text("precious-existing-content", encoding="utf-8")
    with pytest.raises(FileExistsError):
        atomic_write_text(dst, "new-content")
    assert colliding_tmp.is_file()
    assert colliding_tmp.read_text(encoding="utf-8") == "precious-existing-content"
    assert not dst.exists()

    ledger = LineageLedger(tmp_path / "reentrant")
    ledger.append(experiment_id="r0", relation=Relation.ROOT, status=ExperimentStatus.COMPLETED)

    def _nested_ex() -> int:
        return ledger._with_lock(lambda: ledger._with_lock(lambda: len(ledger.read_events()), shared=True), shared=False)  # type: ignore[return-value]

    assert ledger._with_lock(_nested_ex, shared=False) == 1

    with pytest.raises(LineageError, match="Cannot upgrade shared lock"):
        ledger._with_lock(lambda: ledger._with_lock(lambda: None, shared=False), shared=True)

    ephemeral_dir = tmp_path / "ephemeral_lock_gc"
    ephemeral_ledger = LineageLedger(ephemeral_dir)
    ephemeral_ledger.append(experiment_id="r0", relation=Relation.ROOT, status=ExperimentStatus.COMPLETED)
    canonical_key = os.path.join(os.path.realpath(ephemeral_dir), "experiments.lock")
    del ephemeral_ledger
    gc.collect()
    assert lineage._PATH_LOCKS is not None
    assert canonical_key not in lineage._PATH_LOCKS  # type: ignore[operator]


def test_p1_7_reserved_control_ids_markdown_hygiene_and_blank_run_id(tmp_path: Path) -> None:
    for bad_exp in ("beacons", "status.md", "experiments.jsonl", "experiments.lock", "lineage.md", "lineage.json", "e1.review", "e1.override"):
        with pytest.raises(LineageValidationError, match="Reserved control name"):
            validate_safe_id(bad_exp, "experiment")
    for bad_lane in ("all", "detach", "immediate_L0", "L0.beacon", "L0.beacon.json"):
        with pytest.raises(LineageValidationError, match="Reserved pause control name"):
            validate_safe_id(bad_lane, "lane")

    ledger = LineageLedger(tmp_path)
    ledger.append(experiment_id="r0", relation=Relation.ROOT, status=ExperimentStatus.COMPLETED, run_id="run-abc-123")

    with pytest.raises(LineageValidationError, match="newlines"):
        ledger.append(
            experiment_id="nl-var",
            relation=Relation.CHILD,
            parent_experiment_id="r0",
            hypothesis="h",
            changed_variables=["lr\nbad"],
        )
    with pytest.raises(LineageValidationError, match="newlines"):
        ledger.append(
            experiment_id="nl-tag",
            relation=Relation.CHILD,
            parent_experiment_id="r0",
            hypothesis="h",
            changed_variables=["lr"],
            tags=["ok", "bad\r\ntag"],
        )
    with pytest.raises(LineageValidationError, match="newlines"):
        ledger.append(
            experiment_id="nl-art",
            relation=Relation.CHILD,
            parent_experiment_id="r0",
            hypothesis="h",
            changed_variables=["lr"],
            artifacts=["a\nb.json"],
        )

    updated_r0 = ledger.append(experiment_id="r0", status=ExperimentStatus.COMPLETED, run_id="   ", notes="note")
    assert updated_r0.run_id == "run-abc-123"

    dirty_md_nodes = [
        ExperimentNode(experiment_id="r0", relation=Relation.ROOT, status=ExperimentStatus.COMPLETED, result=ExperimentResult.BASELINE),
        ExperimentNode(
            experiment_id="c1",
            relation=Relation.CHILD,
            parent_experiment_id="r0",
            status=ExperimentStatus.COMPLETED,
            result=ExperimentResult.NEUTRAL,
            hypothesis="Pipe test",
            changed_variables=("a|b\nc",),
            parent_comparison_evidence="vs r0: ok",
        ),
    ]
    md = render_lineage_markdown(dirty_md_nodes)
    table_rows = [ln for ln in md.splitlines() if ln.startswith("| `c1` |")]
    assert len(table_rows) == 1
    assert "a\\|b c" in table_rows[0]
    assert "vars=[a|b c]" in md


# ------------------------------------------------------------------ Promotion Recheck Regressions (P1-A, P1-B, P1-C)


def test_p1_a_non_regular_ledger_closes_fd_exactly_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """P1-A: `_read_events_unlocked` must close the non-regular ledger fd exactly once (no double os.close)."""
    dir_as_file = tmp_path / "non_regular_ledger"
    (dir_as_file / "experiments.jsonl").mkdir(parents=True)
    ledger = LineageLedger(dir_as_file)

    opened_ledger_fds: list[int] = []
    closed_fds: list[int] = []
    real_open = os.open
    real_close = os.close

    def _spy_open(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
        fd = real_open(path, flags, *args, **kwargs)
        if os.fspath(path) == ledger.ledger_path:
            opened_ledger_fds.append(fd)
        return fd

    def _spy_close(fd: int) -> None:
        closed_fds.append(fd)
        real_close(fd)

    monkeypatch.setattr(os, "open", _spy_open)
    monkeypatch.setattr(os, "close", _spy_close)
    with pytest.raises(LineageValidationError, match="non-regular ledger file"):
        ledger.read_events()

    assert len(opened_ledger_fds) == 1
    ledger_fd = opened_ledger_fds[0]
    assert closed_fds.count(ledger_fd) == 1, f"Expected fd {ledger_fd} closed once, got {closed_fds}"

    # Non-blocking FIFO check: a named pipe at experiments.jsonl MUST fail fast without blocking.
    monkeypatch.undo()
    if hasattr(os, "mkfifo"):
        fifo_dir = tmp_path / "fifo_ledger"
        fifo_dir.mkdir()
        os.mkfifo(fifo_dir / "experiments.jsonl")
        with pytest.raises(LineageValidationError, match="non-regular ledger file"):
            LineageLedger(fifo_dir).read_events()


def test_p1_b_ml_token_hyperparams_preserved_while_credential_tokens_redacted() -> None:
    """P1-B: ML tokenizer/decoding `*_token` keys are NOT over-redacted, while real credential tokens ARE."""
    ml_prefixes = (
        "eos",
        "pad",
        "bos",
        "unk",
        "cls",
        "sep",
        "mask",
        "stop",
        "start",
        "end",
        "special",
        "draft",
        "target",
        "prompt",
        "decode",
        "input",
        "output",
        "max",
        "min",
        "avg",
        "num",
        "first",
        "last",
        "next",
        "prev",
        "total",
    )
    ml_text_pairs = [f"{p}_token=val_{p}" for p in ml_prefixes]
    ml_text_pairs.extend(
        [
            '{"eos_token": "</s>", "pad_token": "<pad>", "bos_token": "<s>"}',
            "model_eos_token=2",
            "eos_token_id=2",
            "pad_token_ids=[0,1]",
            "stop_tokens=['<|eot|>']",
            "max_tokens=4096",
            "pad-token: <pad>",
        ]
    )
    safe_blob = " ".join(ml_text_pairs)
    out_safe = redact_leaks(safe_blob)
    assert out_safe == safe_blob
    assert "<REDACTED>" not in out_safe

    # Dict-level `redact_value` preserves ML token keys and plural/id variants untouched.
    ml_dict: dict[str, Any] = {f"{p}_token": f"tok_{p}" for p in ml_prefixes}
    ml_dict.update(
        {
            "eos_token_id": 2,
            "pad_token_id": 0,
            "bos_token_id": 1,
            "stop_tokens": ["</s>", "<|eot|>"],
            "model_eos_token": "</s>",
        }
    )
    redacted_ml = redact_value(ml_dict)
    assert redacted_ml == ml_dict

    # Real credential tokens (including compound prefixes containing ML substrings) ARE redacted.
    cred_pairs = (
        ("HF_TOKEN", "hf_credVal_01"),
        ("GITHUB_TOKEN", "gh_credVal_02"),
        ("CLOUDFLARE_API_TOKEN", "cf_credVal_03"),
        ("API_TOKEN", "api_credVal_04"),
        ("AUTH_TOKEN", "auth_credVal_05"),
        ("ACCESS_TOKEN", "acc_credVal_06"),
        ("REFRESH_TOKEN", "ref_credVal_07"),
        ("X-Auth-Token", "xauth_credVal_08"),
        ("BACKEND_TOKEN", "be_credVal_09"),
        ("TARGET_API_TOKEN", "tapi_credVal_10"),
    )
    cred_text = " ".join(f"{k}={v}" for k, v in cred_pairs) + " eos_token=2 pad_token=0"
    redacted_cred = redact_leaks(cred_text)
    assert redact_leaks(redacted_cred) == redacted_cred
    for k, v in cred_pairs:
        assert v not in redacted_cred, f"Credential {k} leaked in {redacted_cred!r}"
        assert f"{k}=<REDACTED>" in redacted_cred
    assert "eos_token=2" in redacted_cred
    assert "pad_token=0" in redacted_cred

    cred_dict = {k: v for k, v in cred_pairs}
    cred_dict["eos_token"] = "</s>"
    cred_dict["pad_token"] = "<pad>"
    redacted_cred_dict = redact_value(cred_dict)
    assert isinstance(redacted_cred_dict, dict)
    for k, _ in cred_pairs:
        assert redacted_cred_dict[k] == "<REDACTED>"
    assert redacted_cred_dict["eos_token"] == "</s>"
    assert redacted_cred_dict["pad_token"] == "<pad>"


def test_p1_c_json_quoted_authorization_and_plain_header_redaction() -> None:
    """P1-C: JSON-quoted Authorization (Basic/Token/Bearer) redacts cleanly without breaking plain headers."""
    json_basic = '{"Authorization": "Basic dXNlcjpwYXNzMTI="}'
    json_token = '{"Authorization": "Token tok_hdr_10"}'
    json_bearer = '{"Authorization": "Bearer eyJ_json_bearer_99"}'
    single_q = "{'Authorization': 'Basic dXNlcjpwYXNzMTI='}"
    proxy_json = '{"Proxy-Authorization": "Basic cHJveHk6c2VjcmV0"}'

    for raw, secret in (
        (json_basic, "dXNlcjpwYXNzMTI="),
        (json_token, "tok_hdr_10"),
        (json_bearer, "eyJ_json_bearer_99"),
        (single_q, "dXNlcjpwYXNzMTI="),
        (proxy_json, "cHJveHk6c2VjcmV0"),
    ):
        red = redact_leaks(raw)
        assert secret not in red, f"Secret survived JSON Authorization redaction: {red!r}"
        assert "<REDACTED>" in red
        assert redact_leaks(red) == red

    assert redact_leaks(json_basic) == '{"Authorization": "<REDACTED>"}'
    assert redact_leaks(json_token) == '{"Authorization": "<REDACTED>"}'
    assert redact_leaks(json_bearer) == '{"Authorization": "<REDACTED>"}'

    # Plain unquoted headers (including custom schemes like ApiKey) remain cleanly redacted and idempotent.
    plain_basic = redact_leaks("Authorization: Basic dXNlcjpwYXNzMTI=")
    plain_token = redact_leaks("Authorization: Token tok_hdr_10")
    plain_bearer = redact_leaks("Authorization: Bearer eyJ_plain_bearer_11")
    plain_apikey = redact_leaks("Authorization: ApiKey my_custom_secret")
    proxy_apikey = redact_leaks("Proxy-Authorization: ApiKey my_proxy_secret")
    api_key_adjacent = redact_leaks("API_KEY=mysecret <REDACTED>")
    assert plain_basic == "Authorization: Basic <REDACTED>"
    assert plain_token == "Authorization: Token <REDACTED>"
    assert plain_bearer == "Authorization: Bearer <REDACTED>"
    assert plain_apikey == "Authorization: ApiKey <REDACTED>"
    assert proxy_apikey == "Proxy-Authorization: ApiKey <REDACTED>"
    assert api_key_adjacent == "API_KEY=<REDACTED> <REDACTED>"
    for s in (plain_basic, plain_token, plain_bearer, plain_apikey, proxy_apikey, api_key_adjacent):
        assert redact_leaks(s) == s


def test_models_validate_safe_id_reserves_lineage_control_names() -> None:
    """Verify `fast_agent.models.validate_safe_id` reserves all 4 lineage filenames for node IDs."""
    for reserved in ("experiments.jsonl", "experiments.lock", "lineage.md", "lineage.json"):
        with pytest.raises(DagValidationError, match="Reserved control name"):
            models_validate_safe_id(reserved, "node")
