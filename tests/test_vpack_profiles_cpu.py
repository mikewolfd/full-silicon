"""Workload selection and validation without any external benchmark fixtures."""

import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import bench_vpack_peers as cli  # noqa: E402
import bench_vpack_profiles as profiles  # noqa: E402


def row(profile, **values):
    return dict(dict(profiles=[profile], recall=1.0, p50_ms=0.4, p95_ms=0.5, bytes=100, device="cpu"), **values)


def test_gate_before_ranking():
    exact_floor = row("interactive", recall=0.98)
    failed = [
        row("interactive", p50_ms=0.1, recall=0.9799),
        row("interactive", p50_ms=0.1, p95_ms=1.0),
        row("interactive", p50_ms=0.1, checks=False),
        row("local_rag", p50_ms=0.05),
    ]
    assert profiles.select(failed, "interactive") is None
    assert profiles.select(failed + [exact_floor], "interactive") == exact_floor


@pytest.mark.parametrize(
    "name,a,b",
    [
        ("bulk", dict(qps=8000), dict(qps=5000)),
        ("high_precision", dict(recall=1.0), dict(recall=0.999)),
        ("offline", dict(bytes=8), dict(bytes=16)),
        ("hybrid", dict(dev_ndcg=0.6, ndcg=0.4), dict(dev_ndcg=0.5, ndcg=0.7)),
        ("agent_memory", dict(append_ms=8.0), dict(append_ms=11.0)),
        ("vocabulary", dict(correct_first=980), dict(correct_first=910)),
    ],
)
def test_profile_objective_precedes_latency(name, a, b):
    winner = row(name, **a)
    assert profiles.select([row(name, p50_ms=0.1, **b), winner], name) == winner


def test_filtered_sizes_and_recall_floors_are_separate():
    large = row("large", recall=0.958)
    rows = [large, row("filtered", allowed=128), row("filtered", allowed=10000, p95_ms=7.0)]
    result = profiles.select_all(rows)
    assert result == dict(large=large, large_99=None, filtered_128=rows[1], filtered_10000=None)


@pytest.mark.parametrize(
    "ids, scores, message",
    [
        ([1, 1], [1.0, 0.9], "Duplicate"),
        ([0, 1], [1.0, 0.9], "forbidden"),
        ([1, 2], [0.9, 1.0], "unsorted"),
        ([1, 2], [1.0, np.nan], "Nonfinite"),
    ],
)
def test_bad_search_output_fails_closed(ids, scores, message):
    with pytest.raises(ValueError, match=message):
        profiles.assess(np.array([ids]), np.array([scores]), np.array([[1, 2]]), np.array([False, True, True]))


def test_tail_checked_but_timed_calls_are_full_batches():
    truth = np.arange(5).reshape(-1, 1)

    def search(q):
        return q, np.ones(q.shape)

    result = profiles.measure(search, truth, truth, np.ones(5, bool), 2, 3)
    assert result["calls"] == 6 and result["slots"] == result["hits"] == 5
    assert profiles.timing([2, 2], 4)["qps"] == 2000


def test_report_combines_devices_per_chip(tmp_path):
    inputs = []
    for i, (chip, device, qps) in enumerate(
        [("M4 Pro", "cpu", 5000), ("M5", "cpu", 5000), ("M5", "metal", 8000)]
    ):
        path = tmp_path / f"{i}.json"
        path.write_text(
            json.dumps(dict(host=dict(chip=chip), threads=4, rows=[row("bulk", device=device, qps=qps)]))
        )
        inputs.append(str(path))
    out = tmp_path / "report.json"
    args = cli.build_parser().parse_args(
        ["profiles", "--group", "report", "--inputs", *inputs, "--output", str(out)]
    )
    assert args.func(args) == 0
    result = json.loads(out.read_text())["chips"]
    assert result["M5"]["selected"]["bulk"]["device"] == "metal"
    assert result["M4 Pro"]["selected"]["bulk"]["device"] == "cpu"
    assert "large" in result["M4 Pro"]["missing"]
    path.write_text(json.dumps(dict(threads=4, worker=dict(quiesce_mode="strict"))))
    with pytest.raises(ValueError, match="headroom"):
        args.func(args)


def test_pinned_judgments_are_disjoint():
    args = cli.build_parser().parse_args(["profiles", "--group", "hybrid"])
    labels = json.loads(args.labels.read_text())
    for name in ("eg2", "pplx"):
        splits = labels["models"][name]["splits"]
        assert not set(splits["dev"]).intersection(splits["test"])
        assert [sum(bool(q) for q in splits[s].values()) for s in ("dev", "test")] == [35, 52]
