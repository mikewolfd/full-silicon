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
            json.dumps(
                dict(host=dict(chip=chip, commit="abc"), threads=4, rows=[row("bulk", device=device, qps=qps)])
            )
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


def test_public_presets_and_cli(capsys):
    import fast_shared as fs

    args = cli.build_parser().parse_args(["profiles", "--group", "list"])
    assert args.func(args) == 0
    presets = json.loads(capsys.readouterr().out)["presets"]
    assert set(profiles.TARGETS) <= set(fs.VPACK_PROFILES)
    assert presets["M5"]["interactive"]["codec"] == "binary_i8"
    assert presets["M4 Pro"]["interactive"]["depth"] == 40
    assert presets["M4 Pro"]["bulk_metal"]["depth"] == 192
    assert presets["M5"]["bulk_metal"]["codec"] == "pq4d_c16"
    assert presets["M5"]["bulk_metal"]["depth"] == 64
    assert presets["M5"]["bulk_metal"]["batch"] == 256
    assert presets["M5"]["filtered_10000"]["codec"] == "osq_4b"
    assert presets["M4 Pro"]["filtered_10000"]["precision"] == "grouped9"
    for chip in ("M4 Pro", "M5"):
        assert presets[chip]["sparse"]["codec"] == "sparse_fssp"
        assert presets[chip]["sparse"]["sparseup_profile"] == "e8_3b"
        hs = presets[chip]["hybrid_sparseup"]
        assert hs["hybrid"] and hs["sparse"] and hs["sparse_weight"] == 0.5 and hs["depth"] == 384
        assert presets[chip]["hybrid_sparseup_cpu"] == {**hs, "use_metal": False}
        assert presets[chip]["hybrid_sparseup_metal"] == {**hs, "use_metal": True}
        assert presets[chip]["offline"]["codec"] == "osq_4b" and presets[chip]["offline"]["precision"] == "none"
        assert presets[chip]["high_precision_maxsim"]["rescore_width_z"] == 2.5
        assert presets[chip]["large_99_metal"]["codec"] == "metal_ivf_gw1b"
        assert presets[chip]["large_99_metal"]["nprobe"] == 64
        web = presets[chip]["web_search"]
        assert web["hybrid"] and web["use_metal"] == "auto"
        assert presets[chip]["web_search_cpu"] == {**web, "use_metal": False}
        assert (web["codec"], web["precision"], web["depth"]) == ("pq4d_c16", "packed10", 384)
        assert presets[chip]["web_search_metal"] == {**web, "use_metal": True}
    with pytest.raises(ValueError):
        fs.vpack_profile("typo")


def test_web_search_round_trip_and_hybrid_ranking(tmp_path, monkeypatch):
    import fast_shared as fs

    p = fs.vpack_profile("web_search")
    docs = np.random.default_rng(17).normal(size=(512, 384)).astype("f")
    docs /= np.linalg.norm(docs, axis=1, keepdims=True)
    texts = [f"record item{i}" for i in range(len(docs))]
    lexical = fs.BM25Index(texts)
    path = tmp_path / "records.vpack"
    fs.write_vpack(path, docs, rerank_sidecar=True, **p.write_kwargs)
    with fs.open_vpack_v3(path) as handle:
        index = handle.index
        assert index.packed_refinement.precision == "packed10"
        assert index.default_rerank_top_r == 384
        with pytest.raises(ValueError, match="pipeline"):
            p.search(index, docs[0])
        pipe = fs.vpack_profile("web_search", metal=False).pipeline(index, lexical)
        assert pipe.dense_use_metal is False
        assert pipe.dense_rerank_top_r == 384
        assert pipe.dense_top_k == pipe.bm25_top_k == 100
        assert (pipe.fusion_mode, pipe.dense_weight, pipe.bm25_weight) == ("tmm_cc", 1.0, 0.25)
        ids, scores = pipe.search(texts[:2], docs[:2], k=3)
        np.testing.assert_array_equal(ids[:, 0], [0, 1])
        assert np.all(np.diff(scores, axis=1) <= 0)
        gpu = fs.vpack_profile("web_search", metal=True)
        assert gpu.write_kwargs == p.write_kwargs
        gpu_pipe = gpu.pipeline(index, lexical)
        assert gpu_pipe.dense_use_metal is True
        monkeypatch.setenv("FAST_SILICON_CPU_ONLY", "1")
        fallback_ids, _ = p.pipeline(index, lexical).search(texts[:2], docs[:2], k=3)
        np.testing.assert_array_equal(ids, fallback_ids)
        with pytest.raises(RuntimeError, match="disables Metal"):
            gpu_pipe.search(texts[0], docs[0])
        with pytest.raises(ValueError, match="Metal"):
            fs.vpack_profile("hybrid", metal=True)


def test_web_search_auto_selects_by_actual_batch_and_retries_on_cpu(monkeypatch):
    import fast_shared as fs

    calls = []
    docs = np.eye(16, dtype="f")
    texts = [f"item{i}" for i in range(len(docs))]

    class Dense:
        num_docs = len(docs)

        def search_dense(self, queries, k, *, use_metal, allow_mask=None):
            calls.append((len(queries), use_metal))
            if use_metal:
                raise RuntimeError("device disconnected")
            return np.argsort(-queries, axis=1)[:, :k], np.sort(queries, axis=1)[:, ::-1][:, :k]

    pipe = fs.vpack_profile("web_search").pipeline(Dense(), fs.BM25Index(texts))
    monkeypatch.setattr("fast_shared._vpack_common.metal_available", lambda: False)
    pipe.search(texts, docs, k=2)
    monkeypatch.setattr("fast_shared._vpack_common.metal_available", lambda: True)
    pipe.search(texts[:7], docs[:7], k=2)
    with pytest.warns(RuntimeWarning, match="device disconnected"):
        ids, _ = pipe.search(texts[:8], docs[:8], k=2)
    np.testing.assert_array_equal(ids[:, 0], np.arange(8))
    pipe.search(texts, docs, k=2)
    assert calls == [(16, False), (7, False), (8, True), (8, False), (16, False)]


def test_v3_defaults_and_reopen(tmp_path):
    import fast_shared as fs

    docs = np.random.default_rng(1).normal(size=(192, 384)).astype("f")
    index = fs.build_compressed_index(docs, use_metal=False)
    assert index.codec == "pq4d_c16" and index.rerank_fp16 is not None
    assert index.default_rerank_top_r == 64
    expected = index.search_dense(docs[:2], rerank_top_r=64, use_metal=False)
    actual = fs.search_compressed_dense(index, docs[:2], use_metal=False)
    np.testing.assert_array_equal(actual[0], expected[0])
    path = tmp_path / "test.vpack"
    fs.write_vpack_v3(path, index)
    with fs.open_vpack_v3(path) as handle:
        assert handle.header["defaultRerankTopR"] == 64
    raw = path.read_bytes()
    import re

    revised, count = re.subn(rb'("defaultRerankTopR"\s*:\s*)64', rb"\g<1>96", raw, count=1)
    assert count == 1
    path.write_bytes(revised)
    with fs.open_vpack_v3(path) as handle:
        assert handle.index.default_rerank_top_r == 96
    with fs.CompactRetrievalSemanticIndex.from_vpack(path, use_metal=False) as lookup:
        assert lookup._rerank_top_r == 96


@pytest.mark.parametrize(
    "name",
    ["general", "agent_memory", "offline", "filtered", "large_low_memory", "large_99", "high_precision_maxsim"],
)
def test_profile_executes_real_search(name):
    import fast_shared as fs

    docs = np.random.default_rng(2).normal(size=(256, 384)).astype("f")
    p = fs.vpack_profile(name)
    index = p.build(docs, **({"doc_offsets": np.arange(0, 257, 2)} if p.maxsim else {}))
    if p.maxsim:
        assert index.default_rerank_top_r == 128
    opts = {}
    if p.filtered:
        with pytest.raises(ValueError, match="requires"):
            p.search(index, docs[0])
        opts["allow_ids"] = np.arange(0, 256, 2)
    ids, scores = p.search(index, docs[:2] if p.maxsim else docs[0], k=3, **opts)
    assert ids.shape == scores.shape == (3,)
    assert ids[0] == 0 and np.all(np.diff(scores) <= 0)
    if p.filtered:
        assert all(i % 2 == 0 for i in ids)


def test_dispatch_precedes_timing_and_restores_hook():
    old = sys.getprofile()
    calls = []

    def search(block):
        calls.append(sys.getprofile() is old)
        return block, np.ones_like(block)

    truth = np.arange(2).reshape(-1, 1)
    mask = np.ones(2, bool)
    with pytest.raises(RuntimeError, match="Expected native IVF"):
        profiles.measure(search, truth, truth, mask, 1, 2, require_native_ivf=True)
    assert calls == [False]
    calls.clear()
    result = profiles.measure(search, truth, truth, mask, 1, 2)
    assert calls == [False, True, True, True, True, True]
    assert result["scores_sha256"] == profiles.fingerprint(np.ones_like(truth, dtype="<f8"))
    assert sys.getprofile() is old
    with pytest.raises(ZeroDivisionError):
        profiles.trace_dispatch(lambda _: 1 / 0, truth)
    assert sys.getprofile() is old


def test_declines_and_fallback_are_not_native_dispatch():
    def pq4d_c16_ivf_batch_topk_fastscan():
        return None

    def rerank_dense_fp16_candidates_fast():
        return 1

    _, trace = profiles.trace_dispatch(
        lambda _: (pq4d_c16_ivf_batch_topk_fastscan(), rerank_dense_fp16_candidates_fast()), None
    )
    assert trace == {
        "pq4d_c16_ivf_batch_topk_fastscan:declined": 1,
        "rerank_dense_fp16_candidates_fast:fallback": 1,
    }


def test_report_refuses_different_sources(tmp_path):
    paths = [tmp_path / f"run{i}.json" for i in range(2)]
    for i, path in enumerate(paths):
        path.write_text(
            json.dumps(
                dict(
                    host=dict(chip="M5", commit="unknown"), threads=4, source_sha256=str(i), rows=[row("large")]
                )
            )
        )
    with pytest.raises(ValueError, match="different vpack source"):
        profiles.compare(paths)


def test_tradeoffs_retain_useful_near_misses_but_never_failed_checks():
    speed = row("local_rag", recall=0.989, p50_ms=0.1, p95_ms=0.2)
    quality = row("local_rag", recall=1.0)
    slower = row("local_rag", recall=0.99, p95_ms=0.6)
    broken = row("local_rag", p50_ms=0.01, checks=False)
    choices = [speed, quality, slower, broken]
    assert profiles.tradeoffs(choices) == {"local_rag": [speed, quality]}
    assert profiles.select(choices, "local_rag") == quality


def test_unknown_sources_cannot_be_pooled(tmp_path):
    path = tmp_path / "run.json"
    path.write_text(json.dumps(dict(host=dict(chip="M5"), threads=4, rows=[row("large")])))
    with pytest.raises(ValueError, match="unversioned"):
        profiles.compare([path, path])


def test_legacy_mode_switch_and_explicit_profile_depth(tmp_path):
    import fast_shared as fs

    docs = np.random.default_rng(42).normal(size=(256, 384)).astype("f")
    legacy = fs.build_compressed_index(docs, codec="gw1b_fwht", use_metal=False)
    assert legacy._default_depth(maxsim=True) == 32 and legacy._default_depth(maxsim=False) == 100
    p = fs.vpack_profile("high_precision")
    idx = p.build(docs, use_metal=False)
    assert idx.default_rerank_top_r == 384 and idx._default_depth(maxsim=True) == 128
    path = tmp_path / "saved.vpack"
    fs.write_vpack_v3(path, idx)
    with fs.open_vpack_v3(path) as opened:
        assert opened.index.default_rerank_top_r == 384


def test_masked_profile_explicit_eligibility_and_fallback():
    import fast_shared as fs

    p = fs.vpack_profile("filtered_fast")
    docs = np.random.default_rng(21).normal(size=(640, 384)).astype("f")
    idx = p.build(docs)
    with pytest.raises(ValueError, match="requires"):
        p.search(idx, docs[0])
    with pytest.raises(ValueError, match="hybrid"):
        p.pipeline(idx, None)
    allowed = np.arange(0, 640, 2)
    for backend in ("auto", "numpy"):
        ids, _ = p.search(idx, docs[:4], allow_ids=allowed, cpu_backend=backend)
        assert np.isin(ids, allowed).all()
    ids, _ = p.search(idx, docs[0], allow_ids=allowed[:2])
    assert set(ids) == {-1, 0, 2}
    ids, _ = p.search(idx, docs[0], allow_ids=allowed[:0])
    assert (ids == -1).all()


def test_vocabulary_depth_round_trips_and_v2_rejects_unsupported_option(tmp_path):
    import fast_shared as fs

    docs = np.random.default_rng(76).normal(size=(128, 384)).astype("f")
    path = tmp_path / "terms.vpack"
    p = fs.vpack_profile("vocabulary")
    fs.write_vpack(path, docs, **p.write_kwargs)
    with fs.CompactRetrievalSemanticIndex.from_vpack(path, use_metal=False) as idx:
        assert idx._rerank_top_r == 32
    with fs.CompactRetrievalSemanticIndex.from_vpack(path, use_metal=False, rerank_top_r=80) as idx:
        assert idx._rerank_top_r == 80
    with pytest.raises(ValueError, match="requires a v3"):
        fs.write_vpack(path, docs, default_rerank_top_r=32)
    with pytest.raises(ValueError, match="positive integer"):
        fs.write_vpack_v3(path, docs, default_rerank_top_r=True)


def test_local_rag_uses_quality_choice_even_when_r48_qualifies():
    import fast_shared as fs

    for chip in ("M4 Pro", "M5"):
        assert fs.vpack_profile("local_rag", chip=chip).depth == 128
        assert fs.vpack_profile("bulk", chip=chip).depth == 48


def test_filter_sweep_exercises_the_public_masked_profile_separately(monkeypatch):
    class Index:
        def search_dense(self, q, **kw):
            return kw

    def measure(fn, *args):
        call = fn(None)
        if call.get("prefer_masked_scan"):
            assert call["rerank_top_r"] == 256
            assert ("allow_mask" in call) != ("allow_ids" in call)
            return {"native_requested": True}
        return {"native_requested": False}

    monkeypatch.setattr(profiles, "measure", measure)
    q = np.ones((128, 1))
    truth = {(n, profiles.fingerprint(q)): None for n in (128, 10000, 50000)}
    args = cli.build_parser().parse_args(["profiles", "--group", "filtered"])
    rows = []
    profiles.filtered(args, rows.append, Index(), {"precision": "grouped9"}, range(100000), q, truth)
    fast = [r for r in rows if r["profiles"] == ["filtered_fast"]]
    fast_any = [r for r in rows if r["depth"] == 256]
    assert {r["filter"] for r in fast} == {"mask", "ids"}
    assert len(fast) == 4 and all(r["allowed"] == 10000 for r in fast)
    assert len(fast_any) == 6  # mask/ids x (None B=1, z=2.5 B=1, z=2.5 B=16)
    assert all(r["native_requested"] == (r in fast_any) for r in rows)


def test_wave1_memory_buckets_and_dual_speed_memory_selection():
    fit_8 = profiles.memory_bucket_fits(6_400_000_000, 80)
    assert fit_8["smallest_fit_gb"] == 8 and fit_8["fitting_buckets_gb"] == [8, 16, 24, 36, 48]
    fit_over_8 = profiles.memory_bucket_fits(6_400_000_001, 80)
    assert fit_over_8["smallest_fit_gb"] == 16 and fit_over_8["fitting_buckets_gb"] == [16, 24, 36, 48]
    fit_78 = profiles.memory_bucket_fits(6_300_000_000, 78)
    assert fit_78["smallest_fit_gb"] == 16

    fast_big = row("large", recall=0.992, p50_ms=0.35, p95_ms=0.45, bytes=2_200_000_000)
    small_ok = row("large", recall=0.991, p50_ms=0.80, p95_ms=1.10, bytes=300_000_000)
    assert profiles.select([fast_big, small_ok], "large", 0.99) == fast_big
    assert profiles.select_memory([fast_big, small_ok], "large", 0.99) == small_ok
    mem_sel = profiles.select_all_memory([fast_big, small_ok])
    assert mem_sel["large"] == small_ok and mem_sel["large_99"] == small_ok


def test_wave1_soar_native_dispatch_satisfies_require_native_ivf():
    def ivf_soar_batch_topk_fast():
        lib = object()
        return lib

    def rerank_dense_fp16_candidates_fast():
        lib = object()
        return lib

    truth = np.arange(2).reshape(-1, 1)
    mask = np.ones(2, bool)

    def search(block):
        ivf_soar_batch_topk_fast()
        rerank_dense_fp16_candidates_fast()
        return block, np.ones_like(block)

    res = profiles.measure(search, truth, truth, mask, 1, 1, require_native_ivf=True)
    assert res["dispatch"]["ivf_soar_batch_topk_fast:native"] == 1
    assert res["dispatch"]["rerank_dense_fp16_candidates_fast:native"] == 1
    assert res["requested_batch"] == res["admitted_batch"] == res["observed_active_batch"] == 1
    assert "large_disk" in profiles.GROUPS
    assert "web_search" in profiles.TARGETS


def test_wave1_osq_and_metal_ivf_profiles_behavior(tmp_path: Path):
    import fast_shared as fs
    from fast_search.vpack import open_vpack_v3, write_vpack_v3

    docs = np.random.default_rng(91).normal(size=(256, 256)).astype("f")

    off = fs.vpack_profile("offline")
    assert off.codec == "osq_4b" and off.precision == "none"
    off_kw = off.write_kwargs
    assert off_kw["mode"] == "osq_4b" and off_kw["include_rerank_fp16"] is False
    off_path = tmp_path / "offline.vpack"
    write_vpack_v3(off_path, docs, **off_kw)
    with open_vpack_v3(off_path) as h:
        ids_off, scores_off = off.search(h.index, docs[0], k=5, max_threads=2)
        assert ids_off[0] == 0 and np.all(np.diff(scores_off) <= 0)

    # Verify refspec_bridge write_vpack forwards offline & web_search_v2 write_kwargs cleanly too
    off_bridge_path = tmp_path / "offline_bridge.vpack"
    fs.write_vpack(off_bridge_path, docs, **off_kw)
    with open_vpack_v3(off_bridge_path) as h_b:
        assert h_b.index.codec == "osq_4b"

    w2 = fs.vpack_profile("web_search_v2")
    docs384 = np.random.default_rng(92).normal(size=(128, 384)).astype("f")
    w2_path = tmp_path / "web_search_v2.vpack"
    fs.write_vpack(w2_path, docs384, **w2.write_kwargs)
    with open_vpack_v3(w2_path) as h_w2:
        assert h_w2.index.codec == "osq_4b" and h_w2.index.dim == 192 and h_w2.index.has_pca

    m_large = fs.vpack_profile("large_99", metal=True)
    assert m_large.codec == "metal_ivf_gw1b" and m_large.nprobe == 64 and m_large.depth == 256
    with pytest.raises(ValueError, match="MetalIVFIndex"):
        _ = m_large.write_kwargs

    f10k_m5 = fs.vpack_profile("filtered", chip="M5", documents=100_000, eligible=10_000)
    assert f10k_m5.codec == "osq_4b" and f10k_m5.precision == "fp16" and f10k_m5.depth == 64
    idx = f10k_m5.build(docs, max_threads=2)
    allowed = np.arange(0, 256, 2)
    ids, scores = f10k_m5.search(idx, docs[0], k=5, allow_ids=allowed, max_threads=2)
    assert ids[0] == 0 and np.isin(ids, allowed).all() and np.all(np.diff(scores) <= 0)


def test_sparse_group_e2e_cpu_and_hybrid_fusion(tmp_path: Path, monkeypatch):
    """End-to-end pure-CPU check of `--group sparse` using synthetic FiQA + tiny SPARSEUP fixture."""
    import hashlib
    import pyarrow as pa
    import pyarrow.parquet as pq

    sys.path.insert(0, str(ROOT / "packages/fast-shared/tests"))
    from test_sparseup_cpu import _build_tiny_modernbert_fixture  # noqa: E402

    assert "sparse" in profiles.GROUPS
    model_dir, _, _ = _build_tiny_modernbert_fixture(tmp_path, seed=77)

    # Synthetic FiQA layout under tmp_path / "vpack_fiqa"
    n_docs, n_q, dim = 64, 16, 128
    rng = np.random.default_rng(77)
    fiqa_dir = tmp_path / "vpack_fiqa"
    vocab_words = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta", "iota", "kappa"]
    passages = [
        f"{vocab_words[i % len(vocab_words)]} {vocab_words[(i * 3 + 1) % len(vocab_words)]} passage {i}"
        for i in range(n_docs)
    ]
    questions = [
        f"{vocab_words[i % len(vocab_words)]} {vocab_words[(i * 2 + 1) % len(vocab_words)]}"
        for i in range(n_q)
    ]
    fiqa_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"_id": [str(i) for i in range(n_docs)], "text": passages}), fiqa_dir / "corpus.parquet")
    pq.write_table(pa.table({"_id": [str(i) for i in range(n_q)], "text": questions}), fiqa_dir / "queries.parquet")

    docs_sha_ids = hashlib.sha256("\n".join(str(i) for i in range(n_docs)).encode()).hexdigest()
    q_sha_ids = hashlib.sha256("\n".join(str(i) for i in range(n_q)).encode()).hexdigest()
    labels_models = {}
    for m_name in ("eg2", "pplx"):
        mdir = fiqa_dir / m_name
        mdir.mkdir(parents=True, exist_ok=True)
        dvec = rng.standard_normal((n_docs, dim)).astype(np.float32)
        dvec /= np.linalg.norm(dvec, axis=1, keepdims=True)
        qvec = dvec[:n_q].copy()
        np.save(mdir / "corpus.npy", dvec)
        np.save(mdir / "queries.npy", qvec)
        with (mdir / "corpus.npy").open("rb") as f:
            c_sha = hashlib.file_digest(f, "sha256").hexdigest()
        with (mdir / "queries.npy").open("rb") as f:
            q_sha = hashlib.file_digest(f, "sha256").hexdigest()
        labels_models[m_name] = dict(
            dataset=dict(
                model=m_name,
                seed=64,
                max_tokens=32,
                splits=dict(
                    corpus=dict(count=n_docs, sha256=c_sha, ids_sha256=docs_sha_ids),
                    queries=dict(count=n_q, sha256=q_sha, ids_sha256=q_sha_ids),
                ),
            ),
            splits=dict(
                dev={str(i): {str(i): 2, str((i + 1) % n_docs): 1} for i in range(4)},
                test={str(i): {str(i): 2, str((i + 1) % n_docs): 1} for i in range(4, 12)},
            ),
        )
    labels_path = tmp_path / "fiqa_labels.json"
    labels_path.write_text(json.dumps(dict(models=labels_models)))

    for env_k in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"):
        monkeypatch.setenv(env_k, "4")
    out_json = tmp_path / "sparse_out.json"
    args = cli.build_parser().parse_args(
        [
            "profiles",
            "--group",
            "sparse",
            "--root",
            str(tmp_path),
            "--labels",
            str(labels_path),
            "--sparseup-model",
            str(model_dir),
            "--sparseup-profiles",
            "e8_3b",
            "--repeats",
            "1",
            "--output",
            str(out_json),
        ]
    )
    assert args.func(args) == 0
    report = json.loads(out_json.read_text())
    rows = report["rows"]
    codecs = {r["codec"] for r in rows}
    assert "sparseup_index" in codecs
    assert "sparseup_e8_3b" in codecs
    assert "sparseup_e8_3b_concurrent" in codecs
    assert "pq4d_c16+sparseup_e8_3b_rerank" in codecs
    assert "pq4d_c16+sparseup_e8_3b" in codecs
    assert "pq4d_c16+bm25+sparseup_e8_3b" in codecs
    assert all(r.get("checks", True) for r in rows)
    # Verify native sparse C++ kernel fired and hybrid/web_search selection works
    idx_b1 = [r for r in rows if r["codec"] == "sparseup_index" and r["batch"] == 1 and "filter" not in r][0]
    assert idx_b1["dispatch"].get("_score_native:native", 0) >= 1
    assert report["selected"]["hybrid"] is not None
    assert report["selected"]["web_search"] is not None
    assert "mlx" not in sys.modules or sys.modules["mlx"] is None
