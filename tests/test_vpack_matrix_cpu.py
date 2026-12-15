"""Regression tests for the standalone permutation benchmark and its independent oracle."""

import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "packages/fast-shared/src"))
import bench_vpack_matrix as matrix  # noqa: E402
import bench_vpack_peers as cli  # noqa: E402


def parsed(grid, *args):
    options = cli.build_parser().parse_args(["matrix", "--grid", json.dumps(grid), *args])
    axes, overrides = matrix.domains(options, cli.vp)
    return options, axes, overrides


def test_default_grid_is_exhaustive_unique_and_shardable():
    _, grid, overrides = parsed({})
    jobs, counts = matrix.plan(grid, overrides, False, 48, "1/1")
    assert sum(counts.values()) == 1156
    assert set(counts) == set(matrix.FAMILIES)
    assert set(b["codec"] for b, _ in jobs) == set(grid["codec"])
    assert (
        len(
            {
                (b["l5_encoder"], b["l5_alpha_mode"], b["l5_compand_mode"])
                for b, _ in jobs
                if b["codec"] == matrix.L5
            }
        )
        == 12
    )
    all_rows = set()
    for number in range(1, 4):
        shard, _ = matrix.plan(grid, overrides, False, 48, f"{number}/3")
        for build, count in shard:
            cells = list(matrix.cases(grid, build, False, 48))
            assert len(cells) == count
            for cell in cells:
                key = json.dumps({**build, **cell}, sort_keys=True)
                assert key not in all_rows
                all_rows.add(key)
                if build["family"] == "maxsim":
                    assert build["codec"] != "e8q_c4" and build["precision"] != "packed10"
                if build.get("precision") in ("grouped9", "packed10"):
                    assert build["codec"] == matrix.PQ
    assert len(all_rows) == sum(counts.values())


def test_conditional_axes_and_metal_split():
    _, grid, overrides = parsed(dict(family=["dense"], codec=["l5_r4"], split=[True, False]), "--metal")
    jobs, _ = matrix.plan(grid, overrides, True, 640, "1/1")
    eligible = [(b, c) for b, _ in jobs for c in matrix.cases(grid, b, True, 640) if c.get("split")]
    assert len(eligible) == 12
    assert all(b["l5_compand_mode"] == "none" and c["filter"] == "all" and c["batch"] == 1 for b, c in eligible)
    with pytest.raises(ValueError, match="no eligible"):
        matrix.plan(grid, overrides, True, 512, "1/1")


@pytest.mark.parametrize(
    "grid",
    [
        {"typo": [1]},
        {"k": [True]},
        {"batch": [0]},
        {"depth": []},
        {"k": [2, 2]},
        {"query_bits": [True]},
        {"filter": ["unknown"]},
        {"floor": [float("nan")]},
        {"codec": ["bad"]},
        {"family": ["maxsim"], "codec": ["e8q_c4"]},
        {"family": ["dense"], "precision": ["packed10"], "codec": ["e8_2b"]},
    ],
)
def test_bad_grids_fail_before_build(grid):
    with pytest.raises(ValueError):
        _, axes, overrides = parsed(grid)
        matrix.plan(axes, overrides, False, 48, "1/1")


@pytest.mark.parametrize(
    "row",
    [
        [(0, 1), (0, 0.9)],
        [(1, 0.9)],
        [(4, 0.8)],
        [(0, np.nan)],
        [(2, np.inf)],
        [(2, 0.5), (0, 0.8)],
        [(0, 0.1)],
        [(-1, 0.6)],
    ],
)
def test_malformed_or_forbidden_results_fail(row):
    with pytest.raises(ValueError):
        matrix.check_row(row, 2, [True, False, True], 0.5)


def test_oracle_normalizes_and_preserves_cutoff_ties_across_chunks():
    args, _, _ = parsed({}, "--n-docs", "2050", "--n-queries", "1")
    data = matrix.Fixture(cli.vp, args, False, 2)
    data.docs = np.tile([0.0, 2.0], (2050, 1))
    data.docs[[1, 2, 2048]] = [3.0, 0.0]
    data.q = np.array([[5.0, 0.0]])
    ids, values = data.truth("all", "none", 0)
    assert ids.tolist() == [[1, 2]]
    np.testing.assert_allclose(values, 1)
    assert data.truth("subset", "none", 0)[0].tolist() == [[2, 2048]]
    assert data.truth("empty", "none", 0)[0].shape == (1, 0)


def test_maxsim_negative_reference():
    args, _, _ = parsed({}, "--n-docs", "2", "--n-queries", "1")
    data = matrix.Fixture(cli.vp, args, True, 2)
    data.docs = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
    data.q = np.array([[[1.0, 0.0], [1.0, 0.0]]])
    data.neg = np.array([[[1.0, 0.0], [0.0, 1.0]]])
    ids, scores = data.truth("all", "mean", 0.5)
    assert ids.tolist() == [[0, 1]]
    np.testing.assert_allclose(scores, [[1.75, -0.25]])


def test_real_fixture_miss_gate_and_inactive_controls(tmp_path, monkeypatch):
    # The first query loses one hit. An aggregate target alone would accept it.
    docs = np.eye(128, dtype=np.float32)
    np.save(tmp_path / "corpus.npy", docs)
    np.save(tmp_path / "queries.npy", docs[:4])
    grid = dict(
        family=["dense"],
        codec=["pq4d_c16"],
        precision=["fp16"],
        filter=["all", "empty"],
        batch=[4],
        depth=[16],
        k=[1],
    )

    def fake(data, index, b, c, metal, mask):
        def search(s):
            ids = [1, 1, 2, 3] if mask.any() else [-1] * 4
            return np.array(ids)[:, None], np.ones((4, 1))

        return search

    monkeypatch.setattr(matrix, "prepare", fake)
    output = tmp_path / "result.jsonl"
    args = [
        "matrix",
        "--data-dir",
        str(tmp_path),
        "--grid",
        json.dumps(grid),
        "--min-recall",
        ".75",
        "--repeats",
        "0",
    ]
    assert cli.main(args) == 0
    assert cli.main(args + ["--max-misses-per-query", "0", "--jsonl-out", str(output)]) == 1
    plan, cell, control, summary = map(json.loads, output.read_text().splitlines())
    assert plan["cases"] == 2 and len(plan["inputs"]) == 2
    assert cell["recall"] == 0.75 and cell["first_misses"] == [[0, 1]] and "qps" not in cell
    assert control["recall"] is None
    assert summary["counts"] == {"below_target": 1, "empty_control": 1}


def test_roundtrip_and_mixed_families(tmp_path):
    output = tmp_path / "matrix.jsonl"
    grid = dict(
        codec=["pq4d_c16"],
        precision=["grouped9", "fp16"],
        depth=[16],
        batch=[4],
        filter=["all", "ids", "mask", "bitset", "empty"],
        nprobe=[8],
        sidecar=[True, False],
        rid_layout=["identity", "explicit"],
        negative=["none", "max"],
        prune=["none", "siftmax"],
    )
    assert cli.main(["matrix", "--grid", json.dumps(grid), "--jsonl-out", str(output)]) == 0
    plan, *rows, summary = map(json.loads, output.read_text().splitlines())
    assert plan["cases"] == len(rows) == sum(summary["counts"].values())
    assert set(summary["counts"]) == {"measured", "empty_control"}
    assert {r["family"] for r in rows} == set(matrix.FAMILIES)
    assert all(r["qps"] > 0 and r["p99_call_us"] is None for r in rows)
    assert (
        len(
            {
                r["ordered_ids_sha256"]
                for r in rows
                if r["family"] == "rid" and r["filter"] in ("ids", "mask") and r["precision"] == "fp16"
            }
        )
        == 1
    )


def test_batch_order_gate_catches_equal_recall_change(tmp_path, monkeypatch):
    def fake(data, index, b, c, metal, mask):
        def search(s):
            ids = [0, 1] if c["batch"] == 1 else [1, 0]
            return np.tile(ids, (s.stop - s.start, 1)), np.ones((s.stop - s.start, 2))

        return search

    monkeypatch.setattr(matrix, "prepare", fake)
    output = tmp_path / "order.jsonl"
    grid = dict(
        family=["dense"],
        codec=["pq4d_c16"],
        precision=["fp16"],
        depth=[16],
        k=[2],
        batch=[4, 1],
        filter=["all"],
    )
    assert (
        cli.main(
            [
                "matrix",
                "--grid",
                json.dumps(grid),
                "--jsonl-out",
                str(output),
                "--require-batch-parity",
                "--repeats",
                "0",
            ]
        )
        == 1
    )
    _, a, b, summary = map(json.loads, output.read_text().splitlines())
    assert a["recall"] == b["recall"] and not b["same_as_scalar"]
    assert summary["counts"]["batch_mismatch"] == summary["batch_comparisons"] == 1


def test_unavailable_backend_is_never_counted_as_measured(monkeypatch, tmp_path):
    from fast_search.backends import cpu as cpu_kernels

    monkeypatch.setattr(cpu_kernels, "get_cpu_retrieval_lib", lambda **kw: ("numpy", None))
    grid = dict(
        family=["dense"],
        codec=["gw1b_fwht"],
        precision=["none"],
        filter=["all"],
        query_bits=[1],
        batch=[1],
        backend=["avx2"],
    )
    output = tmp_path / "backend.jsonl"
    assert cli.main(["matrix", "--grid", json.dumps(grid), "--jsonl-out", str(output)]) == 1
    _, cell, summary = map(json.loads, output.read_text().splitlines())
    assert summary["counts"] == {"unavailable": 1}
    assert cell["resolved_backend"] == "numpy" and "qps" not in cell


def test_wave1_matrix_axes_osq_soar_adaptive_and_metal_ivf_plan(tmp_path):
    # 1. OSQ-2b / OSQ-4b + SOAR + collinear mu_c + adaptive z*sigma execute cleanly on pure CPU
    out = tmp_path / "wave1_matrix.jsonl"
    grid = dict(
        family=["dense", "ivf"],
        codec=["osq_2b", "osq_4b", "pq4d_c16"],
        precision=["none", "fp16", "packed10"],
        depth=[16],
        batch=[1, 4],
        filter=["all", "mask"],
        nprobe=[8],
        soar_lambda=[0.0, 1.0],
        residual_mu_c=[False, True],
        rescore_width_z=[None, 2.5],
    )
    assert cli.main(["matrix", "--grid", json.dumps(grid), "--repeats", "0", "--jsonl-out", str(out)]) == 0
    _, *rows, summary = map(json.loads, out.read_text().splitlines())
    assert summary["counts"].get("error", 0) == 0 and summary["counts"]["measured"] == len(rows)
    assert {"osq_2b", "osq_4b", "pq4d_c16"} <= {r["codec"] for r in rows}
    assert any(r["family"] == "ivf" and r.get("soar_lambda") == 1.0 and r.get("residual_mu_c") is True for r in rows)
    assert any(r["family"] == "dense" and r.get("rescore_width_z") == 2.5 for r in rows)

    # 2. Metal matrix unlocks IVF + rerank_on_cpu (Chimera-UMA)
    _, m_grid, m_ov = parsed(dict(family=["ivf"], codec=["pq4d_c16"], precision=["fp16"], rerank_on_cpu=["auto", True, False]), "--metal")
    m_jobs, m_counts = matrix.plan(m_grid, m_ov, True, 48, "1/1")
    assert m_counts["ivf"] > 0 and len(m_jobs) == 1
