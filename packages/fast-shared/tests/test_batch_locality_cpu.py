"""Pure-CPU tests for `fast_shared.batch_locality` (`fs-frex`)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import FrozenInstanceError
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import types
from typing import Any

import numpy as np
import pytest

import fast_shared.batch_locality as bl

_FAST_SHARED_SRC = str(Path(__file__).resolve().parents[1] / "src")


def _make_cone_embeddings(
    *,
    n_domains: int,
    docs_per_domain: int,
    dim: int = 384,
    cone_cosine: float = 0.55,
    intra_noise: float = 0.25,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize BGE-like narrow-cone embeddings (`raw_cos ~ cone_cosine`) in random input order."""
    rng = np.random.default_rng(seed)
    axis = rng.standard_normal(dim)
    axis /= np.linalg.norm(axis)

    # Generate orthogonal-ish domain directions perpendicular to the cone axis.
    dom_dirs = rng.standard_normal((n_domains, dim))
    dom_dirs -= (dom_dirs @ axis)[:, None] * axis[None, :]
    dom_dirs /= np.linalg.norm(dom_dirs, axis=1, keepdims=True)

    alpha = float(np.sqrt(cone_cosine))
    beta = float(np.sqrt(1.0 - cone_cosine))

    rows: list[np.ndarray] = []
    domains: list[int] = []
    for d in range(n_domains):
        noise = rng.standard_normal((docs_per_domain, dim))
        noise -= (noise @ axis)[:, None] * axis[None, :]
        noise /= np.linalg.norm(noise, axis=1, keepdims=True)
        local = dom_dirs[d][None, :] + intra_noise * noise
        local /= np.linalg.norm(local, axis=1, keepdims=True)
        vecs = alpha * axis[None, :] + beta * local
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
        rows.append(vecs.astype(np.float32))
        domains.extend([d] * docs_per_domain)

    embs = np.vstack(rows)
    dom_arr = np.asarray(domains, dtype=np.int64)
    perm = rng.permutation(embs.shape[0])
    return embs[perm], dom_arr[perm]


def _count_switches(labels: np.ndarray | list[Any]) -> int:
    return sum(1 for a, b in zip(labels[:-1], labels[1:]) if a != b)


def _direct_pad_waste_ratio(lengths: np.ndarray, order: tuple[int, ...], batch_size: int) -> float:
    ordered = lengths[np.asarray(order, dtype=np.intp)]
    total_real = 0.0
    total_padded = 0.0
    for start in range(0, ordered.size, batch_size):
        chunk = ordered[start : start + batch_size]
        total_real += float(chunk.sum())
        total_padded += float(chunk.size) * float(chunk.max())
    return 0.0 if total_padded <= 0.0 else float((total_padded - total_real) / total_padded)


# ---------------------------------------------------------------------------
# 1. Zero-Eager-Import Isolation Test (No MLX / fast_bge_small / torch / scipy)
# ---------------------------------------------------------------------------


def test_zero_eager_mlx_or_bge_imports_subprocess() -> None:
    code = """
import sys
import numpy as np

_BLOCKED = ("mlx", "fast_bge_small", "torch", "scipy", "sklearn")

class _BlockHeavy:
    def find_spec(self, fullname, path, target=None):
        root = fullname.split(".", 1)[0]
        if root in _BLOCKED:
            raise ImportError(f"Blocked forbidden eager import: {fullname}")
        return None

sys.meta_path.insert(0, _BlockHeavy())

import fast_shared
import fast_shared.batch_locality as bl

# Verify lazy top-level exports in fast_shared.__init__ resolve without importing MLX/sklearn/scipy.
assert fast_shared.embed_token_sequences_tfidf_svd is bl.embed_token_sequences_tfidf_svd
assert fast_shared.apply_rolling_lpt_envelope is bl.apply_rolling_lpt_envelope
assert fast_shared.schedule_token_batch_locality is bl.schedule_token_batch_locality

rng = np.random.default_rng(7)
embs = rng.standard_normal((40, 32)).astype(np.float32)
lens = rng.integers(32, 1024, size=40)
doc_ids = [f"doc_{i // 2}" for i in range(40)]

uids, cents, pages = bl.pool_document_centroids(embs, doc_ids=doc_ids, center=True)
assert len(uids) == 20 and cents.shape == (20, 32) and len(pages) == 20

s1 = bl.centered_spherical_kmeans_tsp_order(embs, doc_ids=doc_ids, seed=3)
s2 = bl.schedule_offline_batch_locality(embs, doc_ids=doc_ids, lengths=lens, mode="auto", batch_size=8, seed=3)
s3 = bl.schedule_offline_batch_locality(embs, doc_ids=doc_ids, lengths=lens, mode="cluster_length", batch_size=8, seed=3)
s4 = bl.schedule_offline_batch_locality(embs, doc_ids=doc_ids, lengths=lens, mode="rolling_envelope_tsp", batch_size=8, seed=3)
assert s1.mode == "bge_tsp"
assert s2.mode == "length_quartile_bge_tsp"
assert s3.mode == "cluster_length"
assert s4.mode == "rolling_envelope_tsp"

tok_seqs = [rng.integers(10, 200, size=int(l % 96 + 8)).tolist() for l in lens]
tok_emb = bl.embed_token_sequences_tfidf_svd(tok_seqs, max_tokens=64, n_components=16, seed=3)
assert tok_emb.shape == (40, 16) and tok_emb.dtype == np.float32
env_ord = bl.apply_rolling_lpt_envelope(s1.order, lens, batch_size=8, alpha=0.90)
assert env_ord.shape == (40,) and sorted(env_ord.tolist()) == list(range(40))
s5 = bl.schedule_token_batch_locality(tok_seqs, doc_ids=doc_ids, batch_size=8, seed=3)
assert s5.mode == "rolling_envelope_tsp" and s5.num_items == 40

items = list(range(40))
assert bl.restore_batch_order(bl.apply_batch_order(items, s2), s2) == items

# Empty texts must not import fast_bge_small.
empty_emb = bl.embed_texts_for_batch_locality([])
assert empty_emb.shape == (0, 384) and empty_emb.dtype == np.float32

# Injected engine must not import fast_bge_small.
class _DummyEng:
    dim = 16
    def encode_documents(self, texts, *, mode=None):
        return np.ones((len(texts), 16), dtype=np.float32)

out = bl.embed_texts_for_batch_locality(["a", "b"], engine=_DummyEng(), mode="ane")
assert out.shape == (2, 16)

for mod in _BLOCKED:
    assert mod not in sys.modules, f"Forbidden module loaded: {mod}"
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = _FAST_SHARED_SRC
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


# ---------------------------------------------------------------------------
# 2. Determinism, Immutability & Exact Round-Trip Across All Modes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "mode,expected_mode",
    [
        ("bge_tsp", "bge_tsp"),
        ("length_quartile_bge_tsp", "length_quartile_bge_tsp"),
        ("cluster_length", "cluster_length"),
        ("rolling_envelope_tsp", "rolling_envelope_tsp"),
        ("auto", "length_quartile_bge_tsp"),
    ],
)
def test_determinism_and_exact_round_trip_all_modes(mode: str, expected_mode: str) -> None:
    embs, _ = _make_cone_embeddings(n_domains=8, docs_per_domain=10, dim=64, seed=11)
    rng = np.random.default_rng(12)
    lengths = rng.integers(50, 2000, size=embs.shape[0])
    doc_ids = [f"pdf_{i // 2}" for i in range(embs.shape[0])]

    s1 = bl.schedule_offline_batch_locality(
        embs,
        doc_ids=doc_ids,
        lengths=lengths,
        mode=mode,  # type: ignore[arg-type]
        batch_size=16,
        seed=123,
    )
    s2 = bl.schedule_offline_batch_locality(
        embs,
        doc_ids=doc_ids,
        lengths=lengths,
        mode=mode,  # type: ignore[arg-type]
        batch_size=16,
        seed=123,
    )

    assert s1 == s2
    assert s1.mode == expected_mode
    assert s1.num_items == embs.shape[0]
    assert s1.num_docs == embs.shape[0] // 2
    assert len(s1.order) == embs.shape[0]
    assert len(s1.inverse_order) == embs.shape[0]
    assert sorted(s1.order) == list(range(embs.shape[0]))
    assert sorted(s1.inverse_order) == list(range(embs.shape[0]))

    # Exact inverse permutation identity.
    for i, inv_pos in enumerate(s1.inverse_order):
        assert s1.order[inv_pos] == i

    # Round-trip restoration for list, tuple, and 2D ndarray.
    orig_list = [{"id": i, "tag": f"x{i}"} for i in range(embs.shape[0])]
    scheduled_list = bl.apply_batch_order(orig_list, s1)
    assert bl.restore_batch_order(scheduled_list, s1) == orig_list

    orig_tuple = tuple(f"item-{i}" for i in range(embs.shape[0]))
    scheduled_tuple = bl.apply_batch_order(orig_tuple, s1)
    assert isinstance(scheduled_tuple, tuple)
    restored_tuple = bl.restore_batch_order(scheduled_tuple, s1)
    assert isinstance(restored_tuple, tuple) and restored_tuple == orig_tuple

    scheduled_arr = bl.apply_batch_order(embs, s1)
    assert isinstance(scheduled_arr, np.ndarray)
    restored_arr = bl.restore_batch_order(scheduled_arr, s1)
    assert isinstance(restored_arr, np.ndarray)
    assert np.array_equal(restored_arr, embs)

    # Exact padding waste formula match.
    assert s1.estimated_pad_waste_ratio == pytest.approx(
        _direct_pad_waste_ratio(lengths.astype(np.float64), s1.order, 16),
        abs=1e-12,
    )

    # Immutable dataclass check.
    with pytest.raises(FrozenInstanceError):
        s1.mode = "other"  # type: ignore[misc]


def test_auto_mode_selection_thresholds() -> None:
    embs, _ = _make_cone_embeddings(n_domains=4, docs_per_domain=7, dim=32, seed=99)
    # N = 28 < 2 * 16 = 32 -> auto picks bge_tsp even when lengths are provided.
    lengths = np.arange(1, 29, dtype=np.int64) * 10
    s_small = bl.schedule_offline_batch_locality(embs, lengths=lengths, mode="auto", batch_size=16)
    assert s_small.mode == "bge_tsp"
    assert s_small.estimated_pad_waste_ratio is not None

    # N = 28 >= 2 * 14 = 28 -> auto picks length_quartile_bge_tsp.
    s_thresh = bl.schedule_offline_batch_locality(embs, lengths=lengths, mode="auto", batch_size=14)
    assert s_thresh.mode == "length_quartile_bge_tsp"

    # lengths=None -> auto always picks bge_tsp and estimated_pad_waste_ratio is None.
    s_nolens = bl.schedule_offline_batch_locality(embs, lengths=None, mode="auto", batch_size=4)
    assert s_nolens.mode == "bge_tsp"
    assert s_nolens.estimated_pad_waste_ratio is None

    # P2-1: 4 multi-page PDFs (8 pages each = 32 items >= 2*16) have n_docs=4 < 32 -> auto picks bge_tsp!
    embs_32, _ = _make_cone_embeddings(n_domains=4, docs_per_domain=8, dim=16, seed=101)
    pdf_doc_ids = [f"pdf_{i // 8}" for i in range(32)]
    lens_32 = np.arange(1, 33, dtype=np.int64) * 10
    s_pdfs = bl.schedule_offline_batch_locality(
        embs_32, doc_ids=pdf_doc_ids, lengths=lens_32, mode="auto", batch_size=16
    )
    assert s_pdfs.num_docs == 4
    assert s_pdfs.mode == "bge_tsp"

    # P2-3: Mixed int/float doc_ids (1 vs 1.0) remain distinct documents!
    typed_doc_ids = [1, 1.0, 1, 1.0]
    s_typed = bl.schedule_offline_batch_locality(
        embs_32[:4], doc_ids=typed_doc_ids, mode="bge_tsp", batch_size=2
    )
    assert s_typed.num_docs == 2
    ordered_typed = [(type(typed_doc_ids[i]), typed_doc_ids[i]) for i in s_typed.order]
    assert ordered_typed[0] == ordered_typed[1]
    assert ordered_typed[2] == ordered_typed[3]
    assert ordered_typed[0] != ordered_typed[2]


# ---------------------------------------------------------------------------
# 3. 0% Multi-Page PDF Fragmentation Test (50 Multi-Page PDFs w/ Boilerplate)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "mode",
    ["bge_tsp", "length_quartile_bge_tsp", "cluster_length", "rolling_envelope_tsp"],
)
def test_zero_multipage_pdf_fragmentation_with_noisy_boilerplate_pages(mode: str) -> None:
    rng = np.random.default_rng(2026)
    dim = 128
    n_pdfs = 50
    n_topics = 10

    axis = rng.standard_normal(dim)
    axis /= np.linalg.norm(axis)
    topics = rng.standard_normal((n_topics, dim))
    topics -= (topics @ axis)[:, None] * axis[None, :]
    topics /= np.linalg.norm(topics, axis=1, keepdims=True)
    boilerplate_dir = rng.standard_normal(dim)
    boilerplate_dir /= np.linalg.norm(boilerplate_dir)

    page_vecs: list[np.ndarray] = []
    page_doc_ids: list[str] = []
    page_lengths: list[int] = []
    expected_pages_per_pdf: dict[str, list[int]] = {}

    for pdf_idx in range(n_pdfs):
        pdf_id = f"pdf_{pdf_idx:03d}"
        topic = topics[pdf_idx % n_topics]
        n_pages = int(rng.integers(3, 8))
        base_len = int(rng.integers(120, 1800))
        for p in range(n_pages):
            if p == 0:
                # Noisy cover/boilerplate page completely orthogonal to topic!
                vec = 0.7 * boilerplate_dir + 0.3 * rng.standard_normal(dim)
            elif p == n_pages - 1 and pdf_idx % 5 == 0:
                # Blank zero-norm OCR trailer page!
                vec = np.zeros(dim, dtype=np.float64)
            else:
                vec = 0.75 * axis + 0.60 * topic + 0.15 * rng.standard_normal(dim)
            page_vecs.append(vec)
            page_doc_ids.append(pdf_id)
            page_lengths.append(max(10, base_len + int(rng.integers(-50, 200))))

    # Randomly interleave all pages so multi-page PDFs are maximally scattered on input,
    # while recording each PDF's original relative page index order in the input array.
    total_pages = len(page_vecs)
    shuffle = rng.permutation(total_pages)
    embs = np.asarray([page_vecs[i] for i in shuffle], dtype=np.float32)
    doc_ids = [page_doc_ids[i] for i in shuffle]
    lengths = np.asarray([page_lengths[i] for i in shuffle], dtype=np.int64)

    for input_idx, did in enumerate(doc_ids):
        expected_pages_per_pdf.setdefault(did, []).append(input_idx)

    sched = bl.schedule_offline_batch_locality(
        embs,
        doc_ids=doc_ids,
        lengths=lengths,
        mode=mode,  # type: ignore[arg-type]
        batch_size=16,
        seed=17,
    )

    assert sched.num_docs == n_pdfs
    assert sched.num_items == total_pages
    assert len(sched.doc_order) == n_pdfs
    assert len(set(sched.doc_order)) == n_pdfs
    assert len(sched.adjacent_jumps) == n_pdfs - 1
    assert all(math.isfinite(j) and 0.0 <= j <= 2.0 for j in sched.adjacent_jumps)

    # Check 0% PDF fragmentation (every PDF appears as exactly 1 contiguous run)
    # and 100% exact relative page order preservation inside every PDF.
    seen_runs: list[str] = []
    pos = 0
    while pos < total_pages:
        cur_doc = doc_ids[sched.order[pos]]
        cur_cluster = sched.cluster_ids[pos]
        run_indices: list[int] = []
        while pos < total_pages and doc_ids[sched.order[pos]] == cur_doc:
            assert sched.cluster_ids[pos] == cur_cluster
            run_indices.append(sched.order[pos])
            pos += 1
        seen_runs.append(cur_doc)
        # Exact original relative page order preserved!
        assert run_indices == expected_pages_per_pdf[cur_doc]

    assert len(seen_runs) == n_pdfs, f"PDF fragmentation detected: {len(seen_runs)} runs for {n_pdfs} PDFs"
    assert tuple(seen_runs) == sched.doc_order


# ---------------------------------------------------------------------------
# 4. Cone-Centering & Clustering Quality Test (16 Domains in +0.55 BGE Cone)
# ---------------------------------------------------------------------------


def test_cone_centering_and_clustering_quality_16_domains() -> None:
    embs, domains = _make_cone_embeddings(
        n_domains=16,
        docs_per_domain=20,
        dim=384,
        cone_cosine=0.55,
        intra_noise=0.25,
        seed=2025,
    )
    n = embs.shape[0]

    # Verify global mean centering strips the +0.55 cone and doubles domain separation.
    _, raw_cents, _ = bl.pool_document_centroids(embs, center=False)
    _, cen_cents, _ = bl.pool_document_centroids(embs, center=True)

    same_mask = (domains[:, None] == domains[None, :]) & (~np.eye(n, dtype=bool))
    diff_mask = domains[:, None] != domains[None, :]
    sim_raw = raw_cents @ raw_cents.T
    sim_cen = cen_cents @ cen_cents.T

    raw_all_mean = float(sim_raw[~np.eye(n, dtype=bool)].mean())
    cen_all_mean = float(sim_cen[~np.eye(n, dtype=bool)].mean())
    raw_gap = float(sim_raw[same_mask].mean() - sim_raw[diff_mask].mean())
    cen_gap = float(sim_cen[same_mask].mean() - sim_cen[diff_mask].mean())

    assert 0.50 <= raw_all_mean <= 0.65
    assert abs(cen_all_mean) < 0.02
    assert cen_gap > 1.8 * raw_gap

    # Run Centered SKMeans + 2-Opt TSP + Bridge Sort (default auto C=round(sqrt(320))=18 and C=16).
    sched = bl.centered_spherical_kmeans_tsp_order(embs, seed=0, batch_size=16)
    sched_16 = bl.centered_spherical_kmeans_tsp_order(embs, n_clusters=16, seed=0, batch_size=16)
    sched_nobridge = bl.centered_spherical_kmeans_tsp_order(
        embs, n_clusters=16, seed=0, use_bridge_sort=False, batch_size=16
    )

    rng = np.random.default_rng(77)
    rand_switches: list[int] = []
    rand_cos: list[float] = []
    for _ in range(10):
        perm = rng.permutation(n)
        rand_switches.append(_count_switches(domains[perm]))
        # Compute centered B=16 intra-batch cosine for random order.
        ordered = cen_cents[perm]
        batch_vals = []
        for start in range(0, n, 16):
            chunk = ordered[start : start + 16]
            s = chunk @ chunk.T
            iu = np.triu_indices(chunk.shape[0], k=1)
            batch_vals.append(float(s[iu].mean()))
        rand_cos.append(float(np.mean(batch_vals)))

    mean_rand_switches = float(np.mean(rand_switches))
    mean_rand_cos = float(np.mean(rand_cos))

    bge_switches = _count_switches(domains[np.asarray(sched.order)])
    bge16_switches = _count_switches(domains[np.asarray(sched_16.order)])

    # > 80% domain-switch reduction and sharp intra-batch cosine lift vs random.
    assert bge_switches < 0.20 * mean_rand_switches, (
        f"Expected >80% domain-switch cut: bge={bge_switches}, rand={mean_rand_switches:.1f}"
    )
    assert bge16_switches < 0.20 * mean_rand_switches
    assert sched.mean_intra_batch_cos > mean_rand_cos + 0.45
    assert sched_16.mean_intra_batch_cos > mean_rand_cos + 0.45
    assert len(sched_nobridge.order) == n and sorted(sched_nobridge.order) == list(range(n))


# ---------------------------------------------------------------------------
# 5. (Length-Quartile, BGE-TSP) Straggler Control & Cluster-Length Tests
# ---------------------------------------------------------------------------


def test_length_quartile_bge_tsp_cuts_straggler_padding_waste() -> None:
    embs, domains = _make_cone_embeddings(
        n_domains=8,
        docs_per_domain=32,
        dim=128,
        cone_cosine=0.55,
        intra_noise=0.25,
        seed=303,
    )
    n = embs.shape[0]
    rng = np.random.default_rng(404)
    # Realistic log-normal page token lengths (sigma=0.55 -> ~60% random B=16 waste,
    # matching empirical OCR corpora where random B=16 waste is ~60.5%).
    lengths = np.clip(np.round(np.exp(rng.normal(6.0, 0.55, size=n))), 32, 4096).astype(np.int64)

    rand_wastes = [
        _direct_pad_waste_ratio(lengths.astype(np.float64), tuple(rng.permutation(n).tolist()), 16)
        for _ in range(25)
    ]
    mean_rand_waste = float(np.mean(rand_wastes))

    sched_auto = bl.schedule_offline_batch_locality(
        embs, lengths=lengths, mode="auto", batch_size=16, seed=0
    )
    sched_bge = bl.schedule_offline_batch_locality(
        embs, lengths=lengths, mode="bge_tsp", batch_size=16, seed=0
    )
    sched_cl = bl.schedule_offline_batch_locality(
        embs, lengths=lengths, mode="cluster_length", batch_size=16, seed=0
    )

    assert sched_auto.mode == "length_quartile_bge_tsp"
    assert sched_auto.estimated_pad_waste_ratio is not None
    assert sched_bge.estimated_pad_waste_ratio is not None
    assert sched_cl.estimated_pad_waste_ratio is not None

    # >= 35% relative padding waste cut vs random (even with domain-independent lengths)
    # while retaining strong intra-batch cosine.
    rel_cut = (mean_rand_waste - sched_auto.estimated_pad_waste_ratio) / mean_rand_waste
    assert rel_cut >= 0.35, (
        f"Expected >=35% relative pad-waste cut: rand={mean_rand_waste:.4f}, "
        f"lenq_bge={sched_auto.estimated_pad_waste_ratio:.4f}, rel_cut={rel_cut:.3f}"
    )
    assert sched_auto.estimated_pad_waste_ratio < sched_bge.estimated_pad_waste_ratio
    assert sched_auto.mean_intra_batch_cos > 0.30
    assert sched_bge.mean_intra_batch_cos >= sched_auto.mean_intra_batch_cos

    # Also check realistic domain-correlated log-normal lengths (e.g. short receipts vs long legal).
    dom_mu = np.linspace(4.8, 7.2, 8)
    corr_lengths = np.clip(
        np.round(np.exp(dom_mu[domains] + rng.normal(0.0, 0.35, size=n))), 32, 4096
    ).astype(np.int64)
    rand_corr_waste = float(
        np.mean(
            [
                _direct_pad_waste_ratio(
                    corr_lengths.astype(np.float64), tuple(rng.permutation(n).tolist()), 16
                )
                for _ in range(25)
            ]
        )
    )
    sched_corr = bl.schedule_offline_batch_locality(
        embs, lengths=corr_lengths, mode="length_quartile_bge_tsp", batch_size=16, seed=0
    )
    assert sched_corr.estimated_pad_waste_ratio is not None
    corr_rel_cut = (rand_corr_waste - sched_corr.estimated_pad_waste_ratio) / rand_corr_waste
    assert corr_rel_cut >= 0.45, (
        f"Expected >=45% relative pad-waste cut on domain-correlated lengths: "
        f"rand={rand_corr_waste:.4f}, lenq_bge={sched_corr.estimated_pad_waste_ratio:.4f}"
    )
    assert sched_corr.mean_intra_batch_cos > 0.45

    # Verify strict quartile monotonicity across the 4 buckets of 64 docs each.
    ord_lens = lengths[np.asarray(sched_auto.order)]
    q_bounds = [ord_lens[q * 64 : (q + 1) * 64] for q in range(4)]
    for q in range(3):
        assert int(q_bounds[q].max()) <= int(q_bounds[q + 1].min())

    # Verify cluster_length orders documents monotonically by length inside each cluster.
    cl_lens = lengths[np.asarray(sched_cl.order)]
    for cid in range(sched_cl.num_clusters):
        pos = [i for i, c in enumerate(sched_cl.cluster_ids) if c == cid]
        assert pos == list(range(pos[0], pos[-1] + 1))  # Contiguous cluster run.
        vals = cl_lens[pos]
        assert np.all(vals[:-1] <= vals[1:])


# ---------------------------------------------------------------------------
# 6. Calibration Safety Guardrail (`fs-7wh6`) Tests
# ---------------------------------------------------------------------------


def test_calibration_safety_docstring_and_guard() -> None:
    assert "D_design" in (bl.__doc__ or "")
    assert "D_cal" in (bl.__doc__ or "")
    assert "fs-7wh6" in (bl.__doc__ or "")
    assert "rho -> 1" in (bl.__doc__ or "")

    embs, _ = _make_cone_embeddings(n_domains=8, docs_per_domain=16, dim=64, seed=55)
    sched = bl.schedule_offline_batch_locality(embs, mode="bge_tsp", n_clusters=8, seed=0)
    assert sched.num_clusters == 8

    # Naive sequential half-split MUST be rejected (either straddling cluster or contiguous tour halves).
    mid = sched.num_items // 2
    with pytest.raises(ValueError, match="Calibration split leakage|contiguous TSP-tour"):
        bl.assert_calibration_split_safe(sched, range(0, mid), range(mid, sched.num_items))

    # Even a clean cluster-boundary split separating clusters 0..3 vs 4..7 is rejected by default
    # because opposite halves of the TSP tour are not exchangeable without cluster-level shuffling!
    low_pos = [i for i, c in enumerate(sched.cluster_ids) if c < 4]
    high_pos = [i for i, c in enumerate(sched.cluster_ids) if c >= 4]
    with pytest.raises(ValueError, match="contiguous TSP-tour"):
        bl.assert_calibration_split_safe(sched, low_pos, high_pos)

    # Cluster-level shuffled/interleaved disjoint split (even vs odd clusters) passes cleanly!
    even_pos = [i for i, c in enumerate(sched.cluster_ids) if c % 2 == 0]
    odd_pos = [i for i, c in enumerate(sched.cluster_ids) if c % 2 == 1]
    bl.assert_calibration_split_safe(sched, even_pos, odd_pos)

    # Overlapping item positions & intra-split duplicates always fail closed.
    with pytest.raises(ValueError, match="overlap"):
        bl.assert_calibration_split_safe(sched, even_pos + [odd_pos[0]], odd_pos)
    with pytest.raises(ValueError, match="duplicate"):
        bl.assert_calibration_split_safe(sched, [even_pos[0], even_pos[0]], odd_pos)
    with pytest.raises(ValueError, match="duplicate"):
        bl.assert_calibration_split_safe(sched, even_pos, [odd_pos[0], odd_pos[0]])
    with pytest.raises(ValueError, match="non-empty"):
        bl.assert_calibration_split_safe(sched, [], odd_pos)
    with pytest.raises(ValueError, match="out of range"):
        bl.assert_calibration_split_safe(sched, [sched.num_items], odd_pos)
    with pytest.raises(ValueError, match="integer"):
        bl.assert_calibration_split_safe(sched, [True], odd_pos)  # type: ignore[list-item]
    with pytest.raises(ValueError, match="BatchLocalitySchedule"):
        bl.assert_calibration_split_safe("not_a_sched", [0], [1])  # type: ignore[arg-type]

    # At K=8, a small 2-vs-6 cluster split (<3 clusters on one side) must not trigger
    # contiguous-tour false positives, while 3+-vs-3+ contiguous halves still fail closed.
    two_clusters = [i for i, c in enumerate(sched.cluster_ids) if c < 2]
    six_clusters = [i for i, c in enumerate(sched.cluster_ids) if c >= 2]
    bl.assert_calibration_split_safe(sched, two_clusters, six_clusters)

    # Low-K (K=4, 5, 6) uniform random cluster-shuffled splits: 1,000 trials -> 0 false rejections!
    rng = np.random.default_rng(2026)
    for k in (4, 5, 6):
        embs_k, _ = _make_cone_embeddings(n_domains=k, docs_per_domain=8, dim=32, seed=100 + k)
        sched_k = bl.schedule_offline_batch_locality(embs_k, mode="bge_tsp", n_clusters=k, seed=0)
        assert sched_k.num_clusters == k
        pos_by_c = {
            cid: [i for i, c in enumerate(sched_k.cluster_ids) if c == cid]
            for cid in range(k)
        }
        split_k = k // 2
        for _ in range(1000):
            perm_c = rng.permutation(k).tolist()
            d_pos_k = [p for c in perm_c[:split_k] for p in pos_by_c[c]]
            c_pos_k = [p for c in perm_c[split_k:] for p in pos_by_c[c]]
            bl.assert_calibration_split_safe(sched_k, d_pos_k, c_pos_k)


def test_bridge_sort_smooths_cluster_boundary_transitions() -> None:
    embs, _ = _make_cone_embeddings(
        n_domains=6,
        docs_per_domain=24,
        dim=64,
        cone_cosine=0.55,
        intra_noise=0.45,
        seed=88,
    )
    _, cen, _ = bl.pool_document_centroids(embs, center=True)
    sched = bl.centered_spherical_kmeans_tsp_order(
        embs, n_clusters=6, seed=0, use_bridge_sort=True
    )

    # Compare boundary angular jumps with bridge-sorted cluster orientation vs anti-bridge (reversed inside each cluster).
    boundary_pos = [
        i for i in range(1, sched.num_items) if sched.cluster_ids[i] != sched.cluster_ids[i - 1]
    ]
    assert len(boundary_pos) == sched.num_clusters - 1
    bridge_boundary_jump = float(np.mean([sched.adjacent_jumps[i - 1] for i in boundary_pos]))

    # Reverse members inside each cluster while keeping the exact same cluster tour.
    anti_order: list[int] = []
    start = 0
    for b in boundary_pos + [sched.num_items]:
        anti_order.extend(reversed(sched.order[start:b]))
        start = b
    anti_jumps = bl._compute_adjacent_jumps(cen, anti_order)
    anti_boundary_jump = float(np.mean([anti_jumps[i - 1] for i in boundary_pos]))
    assert bridge_boundary_jump < anti_boundary_jump


# ---------------------------------------------------------------------------
# 7. Lazy ANE Embedding Helper Tests
# ---------------------------------------------------------------------------


def test_embed_texts_for_batch_locality_lazy_and_injected(monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. Empty sequence -> (0, 384) float32 without calling backend.
    empty = bl.embed_texts_for_batch_locality([])
    assert empty.shape == (0, 384) and empty.dtype == np.float32

    # 2. Caller-injected engine: default mode=None preserves engine.default_mode (never forces "ane"!),
    # explicit mode="cpu" forwards override, truncates to max_chars, and never closes engine.
    calls: list[tuple[list[str], str | None]] = []

    class _MockCpuOnlyEngine:
        dim = 8
        default_mode = "cpu"
        closed = False

        def encode_documents(self, texts: list[str], *, mode: str | None = None) -> np.ndarray:
            if mode == "ane":
                raise RuntimeError("ANE requested on CPU-only FastBgeSmall instance")
            calls.append((list(texts), mode))
            return np.ones((len(texts), 8), dtype=np.float32)

        def close(self) -> None:
            self.closed = True

    eng = _MockCpuOnlyEngine()
    res_default = bl.embed_texts_for_batch_locality(
        ["abcdef", "0123456789"], engine=eng, max_chars=4
    )
    assert res_default.shape == (2, 8) and res_default.dtype == np.float32
    assert calls[-1] == (["abcd", "0123"], None)
    assert eng.closed is False

    res_cpu = bl.embed_texts_for_batch_locality(
        ["abcdef", "0123456789"], engine=eng, mode="cpu", max_chars=4
    )
    assert res_cpu.shape == (2, 8) and res_cpu.dtype == np.float32
    assert calls[-1] == (["abcd", "0123"], "cpu")
    assert eng.closed is False

    # 3. Lazy import path with monkeypatched stub module (default mode=None -> "ane", explicit mode="cpu").
    init_kwargs: list[dict[str, Any]] = []
    stub_encode_modes: list[str | None] = []
    exited = {"count": 0}

    class _StubFastBgeSmall:
        def __init__(self, **kwargs: Any) -> None:
            init_kwargs.append(kwargs)

        def __enter__(self) -> "_StubFastBgeSmall":
            return self

        def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
            exited["count"] += 1

        def encode_documents(self, texts: list[str], *, mode: str | None = None) -> np.ndarray:
            stub_encode_modes.append(mode)
            return np.full((len(texts), 12), 0.5, dtype=np.float32)

    stub_mod = types.ModuleType("fast_bge_small")
    stub_mod.FastBgeSmall = _StubFastBgeSmall  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "fast_bge_small", stub_mod)

    out_default = bl.embed_texts_for_batch_locality(["hello world"], max_chars=5)
    assert out_default.shape == (1, 12) and out_default.dtype == np.float32
    assert init_kwargs[-1] == {"default_mode": "ane", "warmup": False, "set_wired_limit": False}
    assert stub_encode_modes[-1] == "ane"

    out_cpu = bl.embed_texts_for_batch_locality(["hello world"], mode="cpu", max_chars=5)
    assert out_cpu.shape == (1, 12) and out_cpu.dtype == np.float32
    assert init_kwargs[-1] == {"default_mode": "cpu", "warmup": False, "set_wired_limit": False}
    assert stub_encode_modes[-1] == "cpu"
    assert exited["count"] == 2

    # 4. Validation errors on embed helper (including bad/zero-column backend outputs & max_chars=None).
    res_unclipped = bl.embed_texts_for_batch_locality(
        ["abcdef", "0123456789"], engine=eng, mode=None, max_chars=None
    )
    assert res_unclipped.shape == (2, 8)
    assert calls[-1] == (["abcdef", "0123456789"], None)

    class _NanEngine:
        def encode_documents(self, texts: list[str], *, mode: str | None = None) -> np.ndarray:
            arr = np.ones((len(texts), 4), dtype=np.float32)
            arr[0, 0] = np.nan
            return arr

    class _BadShapeEngine:
        def encode_documents(self, texts: list[str], *, mode: str | None = None) -> np.ndarray:
            return np.ones((len(texts) + 1, 4), dtype=np.float32)

    class _ZeroColEngine:
        def encode_documents(self, texts: list[str], *, mode: str | None = None) -> np.ndarray:
            return np.empty((len(texts), 0), dtype=np.float32)

    with pytest.raises(ValueError, match="NaN|Inf"):
        bl.embed_texts_for_batch_locality(["ok"], engine=_NanEngine())
    with pytest.raises(ValueError, match="2D embeddings"):
        bl.embed_texts_for_batch_locality(["ok"], engine=_BadShapeEngine())
    with pytest.raises(ValueError, match="2D embeddings"):
        bl.embed_texts_for_batch_locality(["ok"], engine=_ZeroColEngine())
    with pytest.raises(ValueError):
        bl.embed_texts_for_batch_locality("bare string")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        bl.embed_texts_for_batch_locality(["ok", 123])  # type: ignore[list-item]
    with pytest.raises(ValueError):
        bl.embed_texts_for_batch_locality(["ok"], max_chars=0)
    with pytest.raises(ValueError):
        bl.embed_texts_for_batch_locality(["ok"], max_chars=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        bl.embed_texts_for_batch_locality(["ok"], mode="")


# ---------------------------------------------------------------------------
# 8. Edge Cases & Fail-Closed Validation Tests
# ---------------------------------------------------------------------------


def test_edge_cases_empty_small_identical_zero_norm_and_degenerate() -> None:
    # N = 0
    empty = np.empty((0, 384), dtype=np.float32)
    uids, cents, pages = bl.pool_document_centroids(empty)
    assert uids == [] and cents.shape == (0, 384) and pages == []

    for mode, lens in [
        ("bge_tsp", None),
        ("auto", None),
        ("length_quartile_bge_tsp", []),
        ("cluster_length", []),
    ]:
        s0 = bl.schedule_offline_batch_locality(empty, lengths=lens, mode=mode)  # type: ignore[arg-type]
        assert s0.order == ()
        assert s0.inverse_order == ()
        assert s0.doc_order == ()
        assert s0.cluster_ids == ()
        assert s0.adjacent_jumps == ()
        assert s0.num_clusters == 0
        assert s0.num_docs == 0
        assert s0.num_items == 0
        assert s0.mean_intra_batch_cos == 0.0
        assert bl.restore_batch_order([], s0) == []

    # N = 1
    one = np.array([[3.0, 4.0, 0.0]], dtype=np.float32)
    s1 = bl.schedule_offline_batch_locality(one, doc_ids=["only"], lengths=[100], mode="length_quartile_bge_tsp")
    assert s1.order == (0,)
    assert s1.inverse_order == (0,)
    assert s1.doc_order == ("only",)
    assert s1.cluster_ids == (0,)
    assert s1.adjacent_jumps == ()
    assert s1.num_clusters == 1 and s1.num_docs == 1 and s1.num_items == 1
    assert s1.mean_intra_batch_cos == 0.0
    assert s1.estimated_pad_waste_ratio == 0.0

    # N = 2 distinct vectors (antipodal after global centering -> jump == 2.0)
    two = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    s2 = bl.centered_spherical_kmeans_tsp_order(two)
    assert s2.order == (0, 1) and s2.inverse_order == (0, 1)
    assert s2.num_clusters == 2
    assert len(s2.adjacent_jumps) == 1 and s2.adjacent_jumps[0] == pytest.approx(2.0, abs=1e-12)

    # N = 2 length_quartile_bge_tsp puts shorter doc first.
    s2_len = bl.schedule_offline_batch_locality(two, lengths=[500, 100], mode="length_quartile_bge_tsp")
    assert s2_len.order == (1, 0) and s2_len.inverse_order == (1, 0)

    # Multi-page single document (5 items, 1 doc).
    five = np.eye(5, dtype=np.float32)
    s_single_doc = bl.centered_spherical_kmeans_tsp_order(five, doc_ids=["same"] * 5)
    assert s_single_doc.order == (0, 1, 2, 3, 4)
    assert s_single_doc.doc_order == ("same",)
    assert s_single_doc.num_docs == 1 and s_single_doc.num_clusters == 1
    assert s_single_doc.adjacent_jumps == ()

    # Identical embeddings (all centered vectors become exact 0.0 -> zero NaNs).
    ident = np.tile(np.array([[1.0, 2.0, -3.0, 4.0]], dtype=np.float32), (24, 1))
    _, ident_cen, _ = bl.pool_document_centroids(ident, center=True)
    assert np.all(ident_cen == 0.0)
    for mode in ("bge_tsp", "length_quartile_bge_tsp", "cluster_length"):
        s_id = bl.schedule_offline_batch_locality(
            ident,
            lengths=np.arange(1, 25),
            mode=mode,  # type: ignore[arg-type]
            batch_size=8,
        )
        assert s_id.num_items == 24
        assert all(j == 0.0 for j in s_id.adjacent_jumps)
        assert math.isfinite(s_id.mean_intra_batch_cos)

    # Zero-norm rows (all zero and mixed zero + non-zero).
    all_zero = np.zeros((10, 16), dtype=np.float32)
    s_z = bl.centered_spherical_kmeans_tsp_order(all_zero)
    assert s_z.order == tuple(range(10))
    assert all(j == 0.0 for j in s_z.adjacent_jumps)

    mixed_zero = np.vstack([np.zeros((4, 16)), np.eye(16)[:12]])
    s_mz = bl.centered_spherical_kmeans_tsp_order(mixed_zero, seed=0)
    assert sorted(s_mz.order) == list(range(16))
    assert all(math.isfinite(j) for j in s_mz.adjacent_jumps)

    # Degenerate discrete embeddings: only 3 unique directions with n_clusters=16 -> compacts to 3.
    base3 = np.eye(3, 16, dtype=np.float64)
    dup_embs = np.repeat(base3, 10, axis=0)
    s_dup = bl.centered_spherical_kmeans_tsp_order(dup_embs, n_clusters=16, seed=0)
    assert s_dup.num_clusters == 3
    assert set(s_dup.cluster_ids) == {0, 1, 2}

    # n_clusters=1 (single-cluster leading-axis sort), batch_size=1, max_two_opt_passes=0.
    s_c1 = bl.centered_spherical_kmeans_tsp_order(
        mixed_zero, n_clusters=1, batch_size=1, max_two_opt_passes=0
    )
    assert s_c1.num_clusters == 1
    assert s_c1.mean_intra_batch_cos == 0.0
    assert sorted(s_c1.order) == list(range(16))

    # Exercise C > 32 open-path 2-opt multi-start branch, float16/list inputs, tuple doc_ids,
    # zero lengths, and large-matrix reduceat centroid aggregation parity.
    rng_big = np.random.default_rng(1234)
    embs_80 = rng_big.standard_normal((80, 24)).astype(np.float16)
    s_c40 = bl.centered_spherical_kmeans_tsp_order(embs_80, n_clusters=40, seed=5)
    assert sorted(s_c40.order) == list(range(80))
    assert 1 <= s_c40.num_clusters <= 40

    list_embs = [[1.0, 0.0, 0.0], [0.9, 0.1, 0.0], [0.0, 1.0, 0.0], [0.0, 0.9, 0.1]]
    s_list = bl.schedule_offline_batch_locality(
        list_embs,
        doc_ids=[("a", 1), ("a", 1), ("b", 2), ("b", 2)],
        lengths=[0.0, 0.0, 0.0, 0.0],
        mode="length_quartile_bge_tsp",
        batch_size=2,
    )
    assert s_list.num_docs == 2
    assert s_list.estimated_pad_waste_ratio == 0.0

    # Verify _compute_cluster_sums reduceat path matches BLAS one-hot path bit-close.
    x_test = bl._safe_l2_normalize(rng_big.standard_normal((30, 12)))
    lbl_test = rng_big.integers(0, 6, size=30, dtype=np.int64)
    sums_blas, cnt_blas = bl._compute_cluster_sums(x_test, lbl_test, 6)
    old_lim = bl._ONEHOT_MATMUL_ELEM_LIMIT
    try:
        bl._ONEHOT_MATMUL_ELEM_LIMIT = 0
        sums_red, cnt_red = bl._compute_cluster_sums(x_test, lbl_test, 6)
    finally:
        bl._ONEHOT_MATMUL_ELEM_LIMIT = old_lim
    assert np.array_equal(cnt_blas, cnt_red)
    assert np.allclose(sums_blas, sums_red, atol=1e-12)


def test_blank_zero_norm_pdfs_no_phantom_vectors_and_no_oscillation() -> None:
    # Case 1: Mixed valid + all-blank PDFs: A=[blank, e0], B=[blank, blank], C=[e1].
    e0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    e1 = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float64)
    blank = np.zeros(4, dtype=np.float64)
    embs = np.vstack([blank, e0, blank, blank, e1])
    doc_ids = ["A", "A", "B", "B", "C"]

    uids, cen, pages = bl.pool_document_centroids(embs, doc_ids=doc_ids, center=True)
    assert uids == ["A", "B", "C"]
    assert pages == [[0, 1], [2, 3], [4]]
    # Blank PDF B stays exact 0.0 (never turned into phantom -mean/||mean||)!
    assert np.array_equal(cen[1], blank)
    # Valid PDFs A and C are centered strictly using valid rows {e0, e1} -> exact antipodes!
    expected_a = (e0 - e1) / np.sqrt(2.0)
    assert np.allclose(cen[0], expected_a, atol=1e-12)
    assert np.allclose(cen[2], -expected_a, atol=1e-12)

    sched_abc = bl.centered_spherical_kmeans_tsp_order(embs, doc_ids=doc_ids, seed=0)
    assert sched_abc.num_docs == 3 and sched_abc.num_items == 5
    # Blank PDF B is placed cleanly in the trailing dedicated cluster without breaking PDF contiguity.
    assert sched_abc.doc_order[-1] == "B"
    assert set(sched_abc.doc_order[:2]) == {"A", "C"}
    assert sched_abc.num_clusters == 3
    assert sched_abc.cluster_ids[-2:] == (2, 2)

    # Case 2: [+e0, -e0, 0, 0, 0, 0] -> zero phantom vectors, zero k-means oscillation.
    antipodes_plus_blanks = np.vstack([e0, -e0, blank, blank, blank, blank])
    _, cen2, _ = bl.pool_document_centroids(antipodes_plus_blanks, center=True)
    assert np.allclose(cen2[0], e0, atol=1e-12)
    assert np.allclose(cen2[1], -e0, atol=1e-12)
    assert np.all(cen2[2:] == 0.0)

    # Direct _spherical_kmeans and full scheduler place +e0, -e0 in valid clusters and blanks last.
    lbls, ctrs = bl._spherical_kmeans(cen2, n_clusters=3, seed=0, n_iter=15)
    assert lbls[0] != lbls[1]
    assert np.all(lbls[2:] == 2)
    assert np.all(ctrs[2] == 0.0)

    for seed in range(5):
        s_ab = bl.centered_spherical_kmeans_tsp_order(antipodes_plus_blanks, seed=seed)
        assert set(s_ab.order[:2]) == {0, 1}
        assert s_ab.order[2:] == (2, 3, 4, 5)
        assert s_ab.num_clusters == 3
        assert s_ab.cluster_ids == (0, 1, 2, 2, 2, 2)

    # Case 3 (Minor): 2-doc bucket with 2 identical non-zero vectors compacts cleanly into 1 cluster.
    u = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    v = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float64)
    doc_ord_2, doc_cl_2, k_2 = bl._order_docs_with_skmeans_tsp(
        np.vstack([u, u]),
        n_clusters=None,
        seed=0,
        n_iter=15,
        use_bridge_sort=True,
        max_two_opt_passes=10,
    )
    assert doc_ord_2 == [0, 1] and doc_cl_2 == [0, 0] and k_2 == 1

    # End-to-end 2-doc quartile buckets of identical vectors compact to 1 cluster per bucket (total 2).
    four_identical_pairs = np.vstack([u, u, v, v])
    s_pairs = bl.schedule_offline_batch_locality(
        four_identical_pairs,
        lengths=[10, 20, 100, 200],
        mode="length_quartile_bge_tsp",
        n_length_buckets=2,
        batch_size=2,
        seed=0,
    )
    assert s_pairs.num_clusters == 2
    assert s_pairs.cluster_ids == (0, 0, 1, 1)


def test_fail_closed_validation_errors() -> None:
    good = np.eye(4, 8, dtype=np.float32)
    lens = [10, 20, 30, 40]

    # Invalid embeddings: NaN, Inf, non-2D, zero-dim, bool, string.
    bad_nan = good.copy()
    bad_nan[1, 2] = np.nan
    with pytest.raises(ValueError, match="NaN|Inf"):
        bl.pool_document_centroids(bad_nan)

    bad_inf = good.copy()
    bad_inf[0, 0] = np.inf
    with pytest.raises(ValueError, match="NaN|Inf"):
        bl.centered_spherical_kmeans_tsp_order(bad_inf)

    with pytest.raises(ValueError, match="2D"):
        bl.pool_document_centroids(np.ones(8, dtype=np.float32))
    with pytest.raises(ValueError, match="2D"):
        bl.pool_document_centroids(np.ones((2, 2, 2), dtype=np.float32))
    with pytest.raises(ValueError, match="dimension"):
        bl.pool_document_centroids(np.empty((4, 0), dtype=np.float32))
    with pytest.raises(ValueError, match="dtype"):
        bl.pool_document_centroids(np.ones((4, 4), dtype=bool))
    with pytest.raises(ValueError):
        bl.pool_document_centroids("not_an_array")  # type: ignore[arg-type]

    # Invalid doc_ids.
    with pytest.raises(ValueError, match="length"):
        bl.pool_document_centroids(good, doc_ids=["a", "b"])
    with pytest.raises(ValueError, match="str/bytes"):
        bl.pool_document_centroids(good, doc_ids="abcd")
    with pytest.raises(ValueError, match="None|bool"):
        bl.pool_document_centroids(good, doc_ids=["a", None, "c", "d"])
    with pytest.raises(ValueError, match="None|bool"):
        bl.pool_document_centroids(good, doc_ids=[True, False, True, False])
    with pytest.raises(ValueError, match="None|bool"):
        bl.pool_document_centroids(good, doc_ids=[np.bool_(True), 1, 2, 3])
    with pytest.raises(ValueError, match="NaN"):
        bl.pool_document_centroids(good, doc_ids=[1.0, float("nan"), 2.0, 3.0])
    with pytest.raises(ValueError, match="hashable"):
        bl.pool_document_centroids(good, doc_ids=[[1], [2], [3], [4]])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="1D"):
        bl.pool_document_centroids(good, doc_ids=np.zeros((4, 1), dtype=np.int64))

    # Invalid lengths.
    with pytest.raises(ValueError, match="length"):
        bl.schedule_offline_batch_locality(good, lengths=[1, 2])
    with pytest.raises(ValueError, match="non-negative"):
        bl.schedule_offline_batch_locality(good, lengths=[10, -1, 20, 30])
    with pytest.raises(ValueError, match="NaN|Inf"):
        bl.schedule_offline_batch_locality(good, lengths=[10.0, float("nan"), 20.0, 30.0])
    with pytest.raises(ValueError, match="NaN|Inf"):
        bl.schedule_offline_batch_locality(good, lengths=[10.0, float("inf"), 20.0, 30.0])
    with pytest.raises(ValueError, match="bool"):
        bl.schedule_offline_batch_locality(good, lengths=[True, 10, 20, 30])
    with pytest.raises(ValueError, match="dtype"):
        bl.schedule_offline_batch_locality(good, lengths=np.array([True, False, True, False]))
    with pytest.raises(ValueError, match="lengths must be provided"):
        bl.schedule_offline_batch_locality(good, lengths=None, mode="length_quartile_bge_tsp")
    with pytest.raises(ValueError, match="lengths must be provided"):
        bl.schedule_offline_batch_locality(good, lengths=None, mode="cluster_length")

    # Invalid mode & scalar integer/bool parameters.
    with pytest.raises(ValueError, match="mode"):
        bl.schedule_offline_batch_locality(good, mode="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="batch_size"):
        bl.schedule_offline_batch_locality(good, batch_size=0)
    with pytest.raises(ValueError, match="batch_size"):
        bl.schedule_offline_batch_locality(good, batch_size=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="n_clusters"):
        bl.schedule_offline_batch_locality(good, n_clusters=0)
    with pytest.raises(ValueError, match="n_clusters"):
        bl.schedule_offline_batch_locality(good, n_clusters=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="n_length_buckets"):
        bl.schedule_offline_batch_locality(good, lengths=lens, n_length_buckets=0)
    with pytest.raises(ValueError, match="n_length_buckets"):
        bl.schedule_offline_batch_locality(good, lengths=lens, n_length_buckets=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="seed"):
        bl.schedule_offline_batch_locality(good, seed=True)  # type: ignore[arg-type]
    # Negative seeds fail closed regardless of N (including N=0, 1, 2, 4).
    for arr_n in (np.empty((0, 8), dtype=np.float32), good[:1], good[:2], good):
        with pytest.raises(ValueError, match="seed"):
            bl.centered_spherical_kmeans_tsp_order(arr_n, seed=-1)
        with pytest.raises(ValueError, match="seed"):
            bl.schedule_offline_batch_locality(arr_n, seed=-1)
    with pytest.raises(ValueError, match="n_iter"):
        bl.centered_spherical_kmeans_tsp_order(good, n_iter=0)
    with pytest.raises(ValueError, match="max_two_opt_passes"):
        bl.centered_spherical_kmeans_tsp_order(good, max_two_opt_passes=-1)

    # restore_batch_order / apply_batch_order validation.
    sched = bl.centered_spherical_kmeans_tsp_order(good)
    with pytest.raises(ValueError, match="length"):
        bl.restore_batch_order([1, 2], sched)
    with pytest.raises(ValueError, match="str/bytes"):
        bl.apply_batch_order("abcd", sched)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="BatchLocalitySchedule"):
        bl.restore_batch_order([1, 2, 3, 4], sched.inverse_order)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 9. CPU Runtime Benchmark (2,000 docs x 384-D < 100 ms)
# ---------------------------------------------------------------------------


def test_runtime_benchmark_2000x384_under_100ms() -> None:
    embs, _ = _make_cone_embeddings(
        n_domains=20,
        docs_per_domain=100,
        dim=384,
        cone_cosine=0.55,
        intra_noise=0.25,
        seed=9001,
    )
    assert embs.shape == (2000, 384)
    rng = np.random.default_rng(9002)
    lengths = np.clip(np.round(np.exp(rng.normal(5.5, 1.0, size=2000))), 20, 4096).astype(np.int64)

    # Warm up NumPy/BLAS once on a tiny slice so one-time library init isn't counted.
    _ = bl.schedule_offline_batch_locality(embs[:32], mode="bge_tsp", seed=0)

    t0 = time.perf_counter()
    sched_bge = bl.schedule_offline_batch_locality(
        embs, lengths=lengths, mode="bge_tsp", batch_size=16, seed=0
    )
    elapsed_bge_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    sched_lenq = bl.schedule_offline_batch_locality(
        embs, lengths=lengths, mode="length_quartile_bge_tsp", batch_size=16, seed=0
    )
    elapsed_lenq_ms = (time.perf_counter() - t1) * 1000.0

    assert sched_bge.num_items == 2000 and sched_bge.num_clusters <= 32
    assert sched_lenq.num_items == 2000
    assert elapsed_bge_ms < 100.0, f"2000x384 bge_tsp took {elapsed_bge_ms:.2f} ms (limit 100 ms)"
    assert elapsed_lenq_ms < 100.0, (
        f"2000x384 length_quartile_bge_tsp took {elapsed_lenq_ms:.2f} ms (limit 100 ms)"
    )


# ---------------------------------------------------------------------------
# 10. fs-3kic Part A: Graham-Envelope LPT, descending_buckets, & tok64_svd32
# ---------------------------------------------------------------------------


def _simulate_rolling_makespan(
    order: Sequence[int] | np.ndarray,
    lengths: np.ndarray,
    batch_size: int,
) -> tuple[float, float, float]:
    """Simulate exact Graham list scheduling on `batch_size` parallel slots.

    Returns `(c_max, tail_drain_ratio, l_tail)` where `l_tail` is the duration of the
    job achieving makespan `c_max`.
    """
    import heapq

    heap = [0.0] * batch_size
    c_max = 0.0
    l_tail = 0.0
    for idx in order:
        start = heapq.heappop(heap)
        dur = float(lengths[int(idx)])
        finish = start + dur
        if finish > c_max:
            c_max = finish
            l_tail = dur
        heapq.heappush(heap, finish)
    avg = float(lengths.sum()) / float(batch_size)
    tail_drain = 0.0 if avg <= 0.0 else (c_max - avg) / avg
    return c_max, tail_drain, l_tail


def _make_multidomain_token_sequences(
    *,
    n_domains: int,
    docs_per_domain: int,
    min_len: int = 48,
    max_len: int = 128,
    stopword_prob: float = 0.25,
    seed: int = 2026,
) -> tuple[list[list[int]], np.ndarray]:
    rng = np.random.default_rng(seed)
    seqs: list[list[int]] = []
    domains: list[int] = []
    for dom in range(n_domains):
        for _ in range(docs_per_domain):
            n_tok = int(rng.integers(min_len, max_len + 1))
            z = np.minimum(rng.zipf(1.3, size=n_tok) - 1, 799)
            common = rng.integers(1, 41, size=n_tok)
            dom_toks = 100 + dom * 1000 + z
            mask = rng.random(n_tok) < stopword_prob
            seqs.append(np.where(mask, common, dom_toks).astype(int).tolist())
            domains.append(dom)
    dom_arr = np.asarray(domains, dtype=np.int64)
    perm = rng.permutation(len(seqs))
    return [seqs[int(i)] for i in perm], dom_arr[perm]


def test_apply_rolling_lpt_envelope_graham_makespan_bound_and_properties() -> None:
    rng = np.random.default_rng(314159)
    cases = [
        (
            "heavy_lognormal_128",
            np.clip(np.round(np.exp(rng.normal(6.0, 0.95, 128))), 16, 4096).astype(np.float64),
            rng.permutation(128),
        ),
        (
            "proportional_pareto_192",
            np.clip(np.round(40.0 * (rng.pareto(1.7, 192) + 1.0)), 40, 8192).astype(np.float64),
            rng.permutation(192),
        ),
        (
            "adversarial_ascending_128",
            np.sort(np.clip(np.round(np.exp(rng.normal(5.8, 1.0, 128))), 16, 4096)).astype(
                np.float64
            ),
            np.arange(128, dtype=np.int64),
        ),
        (
            "single_giant_at_end_64",
            np.array([100.0] * 63 + [5000.0], dtype=np.float64),
            np.arange(64, dtype=np.int64),
        ),
    ]

    for name, lens, base_order in cases:
        n = int(lens.size)
        for batch_size in (2, 4, 8, 16):
            env_order = bl.apply_rolling_lpt_envelope(
                base_order, lens, batch_size=batch_size, alpha=0.90
            )
            assert isinstance(env_order, np.ndarray)
            assert env_order.dtype == np.int64 and env_order.shape == (n,)
            assert sorted(env_order.tolist()) == list(range(n))

            c_base, td_base, _ = _simulate_rolling_makespan(base_order, lens, batch_size)
            c_env, td_env, l_tail = _simulate_rolling_makespan(env_order, lens, batch_size)

            # Exact inductive Graham list-scheduling makespan bound:
            # C_max <= (1/B) * sum(L) + max(delta, ((B-1)/B) * L_tail)
            avg = float(lens.sum()) / float(batch_size)
            delta = max(0.0, float(lens.max()) - avg)
            graham_bound = avg + max(delta, ((batch_size - 1) / float(batch_size)) * l_tail)
            assert c_env <= graham_bound + 1e-9, (
                f"{name} B={batch_size}: c_env={c_env:.2f} > bound={graham_bound:.2f}"
            )
            if name == "adversarial_ascending_128" and batch_size == 16:
                assert td_env < 0.25 * td_base, (
                    f"Expected dramatic tail-drain cut on adversarial ascending: "
                    f"base={td_base:.4f}, env={td_env:.4f}"
                )
            if name == "single_giant_at_end_64" and batch_size == 16:
                assert int(env_order[0]) == 63
                assert c_env == pytest.approx(5000.0, abs=1e-9)

    # Equal-length ties strictly preserve base_order verbatim (0% locality disruption).
    base_perm = np.array([4, 1, 7, 0, 5, 2, 6, 3], dtype=np.int64)
    eq_lens = np.full(8, 256.0, dtype=np.float64)
    assert np.array_equal(
        bl.apply_rolling_lpt_envelope(base_perm, eq_lens, batch_size=4, alpha=0.90), base_perm
    )

    # Zero lengths, B=1, N=0, N=1 preserve base_order cleanly.
    assert np.array_equal(
        bl.apply_rolling_lpt_envelope(base_perm, np.zeros(8), batch_size=4), base_perm
    )
    assert np.array_equal(
        bl.apply_rolling_lpt_envelope(base_perm, np.arange(1, 9), batch_size=1), base_perm
    )
    assert bl.apply_rolling_lpt_envelope([], [], batch_size=4).tolist() == []
    assert bl.apply_rolling_lpt_envelope([0], [42], batch_size=4).tolist() == [0]


def test_apply_rolling_lpt_envelope_fail_closed_validation() -> None:
    good_ord = [0, 1, 2, 3]
    good_lens = [10, 20, 30, 40]

    with pytest.raises(ValueError, match="str/bytes"):
        bl.apply_rolling_lpt_envelope("0123", good_lens, batch_size=2)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="1D"):
        bl.apply_rolling_lpt_envelope(np.zeros((2, 2), dtype=np.int64), good_lens, batch_size=2)
    with pytest.raises(ValueError, match="dtype|integer"):
        bl.apply_rolling_lpt_envelope(np.array([True, False, True, False]), good_lens, batch_size=2)
    with pytest.raises(ValueError, match="integer"):
        bl.apply_rolling_lpt_envelope([0, True, 2, 3], good_lens, batch_size=2)  # type: ignore[list-item]
    with pytest.raises(ValueError, match="integer"):
        bl.apply_rolling_lpt_envelope([0, 1.0, 2, 3], good_lens, batch_size=2)  # type: ignore[list-item]
    with pytest.raises(ValueError, match="permutation"):
        bl.apply_rolling_lpt_envelope([0, 1, 1, 3], good_lens, batch_size=2)
    with pytest.raises(ValueError, match="permutation"):
        bl.apply_rolling_lpt_envelope([0, 1, 2, 4], good_lens, batch_size=2)
    with pytest.raises(ValueError, match="permutation"):
        bl.apply_rolling_lpt_envelope([0, 1 << 100], [10, 20], batch_size=2)
    with pytest.raises(ValueError, match="permutation"):
        bl.apply_rolling_lpt_envelope(np.array([0, 1 << 63], dtype=np.uint64), [10, 20], batch_size=2)
    with pytest.raises(ValueError, match="lengths"):
        bl.apply_rolling_lpt_envelope(good_ord, None, batch_size=2)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="length"):
        bl.apply_rolling_lpt_envelope(good_ord, [10, 20], batch_size=2)
    with pytest.raises(ValueError, match="non-negative"):
        bl.apply_rolling_lpt_envelope(good_ord, [10, -5, 20, 30], batch_size=2)
    with pytest.raises(ValueError, match="NaN|Inf"):
        bl.apply_rolling_lpt_envelope(good_ord, [10.0, float("nan"), 20.0, 30.0], batch_size=2)
    with pytest.raises(ValueError, match="bool"):
        bl.apply_rolling_lpt_envelope(good_ord, [True, 20, 30, 40], batch_size=2)
    with pytest.raises(ValueError, match="batch_size"):
        bl.apply_rolling_lpt_envelope(good_ord, good_lens, batch_size=0)
    with pytest.raises(ValueError, match="batch_size"):
        bl.apply_rolling_lpt_envelope(good_ord, good_lens, batch_size=True)  # type: ignore[arg-type]
    for bad_alpha in (0.0, -0.5, float("nan"), float("inf"), True, "0.9", None):
        with pytest.raises(ValueError, match="alpha"):
            bl.apply_rolling_lpt_envelope(
                good_ord, good_lens, batch_size=2, alpha=bad_alpha  # type: ignore[arg-type]
            )


def test_descending_buckets_and_rolling_envelope_schedule_options() -> None:
    embs, _ = _make_cone_embeddings(n_domains=8, docs_per_domain=16, dim=64, seed=515)
    rng = np.random.default_rng(516)
    lengths = np.clip(np.round(np.exp(rng.normal(6.0, 0.7, size=embs.shape[0]))), 24, 4096).astype(
        np.int64
    )

    sched_desc = bl.schedule_offline_batch_locality(
        embs,
        lengths=lengths,
        mode="length_quartile_bge_tsp",
        n_length_buckets=4,
        descending_buckets=True,
        batch_size=16,
        seed=0,
    )
    assert sched_desc.mode == "length_quartile_bge_tsp"
    assert sorted(sched_desc.order) == list(range(embs.shape[0]))
    ord_lens = lengths[np.asarray(sched_desc.order)]
    q_bounds = [ord_lens[q * 32 : (q + 1) * 32] for q in range(4)]
    for q in range(3):
        assert int(q_bounds[q].min()) >= int(q_bounds[q + 1].max())

    # N = 2 descending puts longer doc first.
    two = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    s2_desc = bl.schedule_offline_batch_locality(
        two,
        lengths=[100, 500],
        mode="length_quartile_bge_tsp",
        descending_buckets=True,
    )
    assert s2_desc.order == (1, 0)

    # Validation for rolling_envelope_tsp, envelope_alpha, descending_buckets.
    with pytest.raises(ValueError, match="lengths must be provided"):
        bl.schedule_offline_batch_locality(two, lengths=None, mode="rolling_envelope_tsp")
    with pytest.raises(ValueError, match="envelope_alpha"):
        bl.schedule_offline_batch_locality(
            two, lengths=[10, 20], mode="rolling_envelope_tsp", envelope_alpha=0.0
        )
    with pytest.raises(ValueError, match="envelope_alpha"):
        bl.schedule_offline_batch_locality(
            two, lengths=[10, 20], mode="rolling_envelope_tsp", envelope_alpha=True  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="descending_buckets"):
        bl.schedule_offline_batch_locality(
            two, lengths=[10, 20], mode="length_quartile_bge_tsp", descending_buckets=1  # type: ignore[arg-type]
        )


def test_embed_token_sequences_tfidf_svd_quality_both_paths_and_determinism() -> None:
    # 1. Exact Gram eigh path (N = 240 <= 400).
    seqs_small, doms_small = _make_multidomain_token_sequences(
        n_domains=12, docs_per_domain=20, seed=701
    )
    emb_s1 = bl.embed_token_sequences_tfidf_svd(seqs_small, max_tokens=64, n_components=32, seed=7)
    emb_s2 = bl.embed_token_sequences_tfidf_svd(seqs_small, max_tokens=64, n_components=32, seed=7)
    assert emb_s1.shape == (240, 32) and emb_s1.dtype == np.float32
    assert np.array_equal(emb_s1, emb_s2)
    assert np.all(np.isfinite(emb_s1))
    norms_s = np.linalg.norm(emb_s1, axis=1)
    assert np.allclose(norms_s[norms_s > 0], 1.0, atol=1e-5)

    sim_s = emb_s1.astype(np.float64) @ emb_s1.astype(np.float64).T
    same_s = (doms_small[:, None] == doms_small[None, :]) & (~np.eye(240, dtype=bool))
    diff_s = doms_small[:, None] != doms_small[None, :]
    assert float(sim_s[same_s].mean() - sim_s[diff_s].mean()) > 0.65

    # 2. Randomized subspace SVD path (N = 640 > 400).
    seqs_big, doms_big = _make_multidomain_token_sequences(
        n_domains=16, docs_per_domain=40, seed=702
    )
    emb_b1 = bl.embed_token_sequences_tfidf_svd(seqs_big, max_tokens=64, n_components=32, seed=11)
    emb_b2 = bl.embed_token_sequences_tfidf_svd(seqs_big, max_tokens=64, n_components=32, seed=11)
    assert emb_b1.shape == (640, 32) and emb_b1.dtype == np.float32
    assert np.array_equal(emb_b1, emb_b2)
    assert np.all(np.isfinite(emb_b1))

    sched_tok = bl.schedule_token_batch_locality(
        seqs_big, mode="rolling_envelope_tsp", batch_size=16, seed=0
    )
    assert sched_tok.mode == "rolling_envelope_tsp" and sched_tok.num_items == 640
    rand_sw = _count_switches(doms_big)
    tok_sw = _count_switches(doms_big[np.asarray(sched_tok.order)])
    assert tok_sw < 0.25 * rand_sw, (
        f"Expected >75% domain-switch reduction via tok64_svd32: tok={tok_sw}, rand={rand_sw}"
    )

    # 3. Strict max_tokens truncation: mutating tokens beyond index max_tokens has 0 effect.
    seqs_mut = [list(s[:16]) + [999999 + i] * 10 for i, s in enumerate(seqs_small[:40])]
    e_a = bl.embed_token_sequences_tfidf_svd(seqs_small[:40], max_tokens=16, n_components=16, seed=0)
    e_b = bl.embed_token_sequences_tfidf_svd(seqs_mut, max_tokens=16, n_components=16, seed=0)
    assert np.array_equal(e_a, e_b)


def test_embed_token_sequences_tfidf_svd_edge_cases_and_fail_closed() -> None:
    # N = 0
    e0 = bl.embed_token_sequences_tfidf_svd([], n_components=16)
    assert e0.shape == (0, 16) and e0.dtype == np.float32

    # N = 1 and N = 2 with min_df=2, max_df_ratio=0.85 -> min_df > max_df -> clean zeros (no crash/NaN).
    e1 = bl.embed_token_sequences_tfidf_svd([[10, 20, 30]], n_components=8)
    assert e1.shape == (1, 8) and np.all(e1 == 0.0)
    e2 = bl.embed_token_sequences_tfidf_svd([[10, 20], [10, 30]], n_components=8)
    assert e2.shape == (2, 8) and np.all(e2 == 0.0)

    # All empty sequences and constant-token sequences (df == N > max_df).
    e_empty = bl.embed_token_sequences_tfidf_svd([[], [], [], []], n_components=8)
    assert e_empty.shape == (4, 8) and np.all(e_empty == 0.0)
    e_const = bl.embed_token_sequences_tfidf_svd([[7, 7, 7]] * 10, n_components=8)
    assert e_const.shape == (10, 8) and np.all(e_const == 0.0)

    # Mixed empty + non-empty sequences: empty rows remain exact 0.0 without NaN.
    mixed_seqs = [[], [1, 2, 3], [1, 2, 4], [5, 6, 7], [5, 6, 8], []]
    e_mix = bl.embed_token_sequences_tfidf_svd(mixed_seqs, n_components=8, seed=0)
    assert e_mix.shape == (6, 8) and np.all(np.isfinite(e_mix))
    assert np.all(e_mix[0] == 0.0) and np.all(e_mix[-1] == 0.0)
    assert float(np.linalg.norm(e_mix[1])) == pytest.approx(1.0, abs=1e-5)

    # General fallback path: negative token IDs, >21-bit IDs, and arbitrary-precision >int64 IDs.
    neg_seqs = [[-10, -20, -30], [-10, -20, -40], [-50, -60, -70], [-50, -60, -80]]
    e_neg = bl.embed_token_sequences_tfidf_svd(neg_seqs, n_components=4, seed=0)
    assert e_neg.shape == (4, 4) and np.all(np.isfinite(e_neg))
    assert float(e_neg[0] @ e_neg[1]) > float(e_neg[0] @ e_neg[2])

    huge = 1 << 70
    huge_seqs = [
        [huge + 1, huge + 2],
        [huge + 1, huge + 3],
        [huge + 10, huge + 20],
        [huge + 10, huge + 30],
    ]
    e_huge = bl.embed_token_sequences_tfidf_svd(huge_seqs, n_components=4, seed=0)
    assert e_huge.shape == (4, 4) and np.all(np.isfinite(e_huge))
    assert float(e_huge[0] @ e_huge[1]) > float(e_huge[0] @ e_huge[2])

    # 2D integer ndarray, 1D integer ndarray elements, include_bigrams=False, n_power_iter=0.
    arr2d = np.array(
        [[1, 2, 3, 4], [1, 2, 5, 6], [10, 20, 30, 40], [10, 20, 50, 60]], dtype=np.int32
    )
    e_2d = bl.embed_token_sequences_tfidf_svd(arr2d, include_bigrams=False, n_components=4)
    assert e_2d.shape == (4, 4) and float(e_2d[0] @ e_2d[1]) > float(e_2d[0] @ e_2d[2])

    seqs_420, _ = _make_multidomain_token_sequences(n_domains=6, docs_per_domain=70, seed=703)
    e_p0 = bl.embed_token_sequences_tfidf_svd(seqs_420, n_components=16, n_power_iter=0, seed=0)
    assert e_p0.shape == (420, 16) and np.all(np.isfinite(e_p0))

    # schedule_token_batch_locality with mode="bge_tsp" and lengths=None -> estimated_pad_waste_ratio is None.
    s_bge = bl.schedule_token_batch_locality(arr2d, lengths=None, mode="bge_tsp")
    assert s_bge.mode == "bge_tsp" and s_bge.estimated_pad_waste_ratio is None

    # schedule_token_batch_locality with doc_ids preserves 0% PDF fragmentation.
    s_pdf = bl.schedule_token_batch_locality(
        seqs_420[:60],
        doc_ids=[f"pdf_{i % 15}" for i in range(60)],
        mode="rolling_envelope_tsp",
        batch_size=8,
    )
    assert s_pdf.num_docs == 15 and s_pdf.num_items == 60
    seen_docs: list[Any] = []
    for idx in s_pdf.order:
        did = f"pdf_{idx % 15}"
        if not seen_docs or seen_docs[-1] != did:
            seen_docs.append(did)
    assert len(seen_docs) == 15

    # Fail-closed validation on bad token inputs & parameters.
    with pytest.raises(ValueError):
        bl.embed_token_sequences_tfidf_svd("not a list")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        bl.embed_token_sequences_tfidf_svd(["abc", "def"])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="bool|integer"):
        bl.embed_token_sequences_tfidf_svd([[1, True], [1, 2]])
    with pytest.raises(ValueError, match="bool|integer"):
        bl.embed_token_sequences_tfidf_svd([[1, np.bool_(False)], [1, 2]])
    with pytest.raises(ValueError, match="integer"):
        bl.embed_token_sequences_tfidf_svd([[1, 2.5], [1, 2]])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="dtype|integer"):
        bl.embed_token_sequences_tfidf_svd(np.ones((4, 4), dtype=bool))
    with pytest.raises(ValueError, match="1D"):
        bl.embed_token_sequences_tfidf_svd([np.zeros((2, 2), dtype=np.int32)])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="max_tokens"):
        bl.embed_token_sequences_tfidf_svd([[1, 2]], max_tokens=0)
    with pytest.raises(ValueError, match="n_components"):
        bl.embed_token_sequences_tfidf_svd([[1, 2]], n_components=0)
    with pytest.raises(ValueError, match="include_bigrams"):
        bl.embed_token_sequences_tfidf_svd([[1, 2]], include_bigrams=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="min_df"):
        bl.embed_token_sequences_tfidf_svd([[1, 2]], min_df=0)
    with pytest.raises(ValueError, match="max_df_ratio"):
        bl.embed_token_sequences_tfidf_svd([[1, 2]], max_df_ratio=0.0)
    with pytest.raises(ValueError, match="max_df_ratio"):
        bl.embed_token_sequences_tfidf_svd([[1, 2]], max_df_ratio=1.5)
    with pytest.raises(ValueError, match="max_df_ratio"):
        bl.embed_token_sequences_tfidf_svd([[1, 2]], max_df_ratio=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="n_power_iter"):
        bl.embed_token_sequences_tfidf_svd([[1, 2]], n_power_iter=-1)
    with pytest.raises(ValueError, match="seed"):
        bl.embed_token_sequences_tfidf_svd([[1, 2]], seed=-1)
    with pytest.raises(ValueError, match="mode"):
        bl.schedule_token_batch_locality([[1, 2], [1, 2]], mode="bogus")  # type: ignore[arg-type]


def test_embed_token_sequences_tfidf_svd_speed_under_20ms_at_n2000() -> None:
    seqs_2000, _ = _make_multidomain_token_sequences(
        n_domains=20, docs_per_domain=100, min_len=48, max_len=128, seed=9090
    )
    assert len(seqs_2000) == 2000

    # Warm up BLAS/NumPy once on a tiny slice.
    _ = bl.embed_token_sequences_tfidf_svd(seqs_2000[:64], max_tokens=64, n_components=32, seed=0)

    t0 = time.perf_counter()
    emb_500 = bl.embed_token_sequences_tfidf_svd(
        seqs_2000[:500], max_tokens=64, n_components=32, seed=0
    )
    ms_500 = (time.perf_counter() - t0) * 1000.0

    # Measure best of 5 runs at N=2,000 so transient OS preemption jitter under
    # concurrent host load does not flake, while enforcing strict < 20 ms capability.
    best_ms_2000 = float("inf")
    emb_2000 = np.empty((0, 32), dtype=np.float32)
    for _ in range(5):
        t1 = time.perf_counter()
        emb_2000 = bl.embed_token_sequences_tfidf_svd(
            seqs_2000, max_tokens=64, n_components=32, seed=0
        )
        best_ms_2000 = min(best_ms_2000, (time.perf_counter() - t1) * 1000.0)

    assert emb_500.shape == (500, 32) and emb_500.dtype == np.float32
    assert emb_2000.shape == (2000, 32) and emb_2000.dtype == np.float32
    assert ms_500 < 20.0, f"N=500 tok64_svd32 took {ms_500:.2f} ms (limit 20 ms)"
    assert best_ms_2000 < 20.0, f"N=2000 tok64_svd32 best-of-5 took {best_ms_2000:.2f} ms (limit 20 ms)"


def test_fast_orthonormalize_f32_rank_recovery_and_orthogonality() -> None:
    rng = np.random.default_rng(202612)
    # 1. Rank-5 1024x36 matrix rounded to float32 (float32 Gram would hallucinate ~22 noisy cols).
    a_mat = rng.standard_normal((1024, 5))
    b_mat = rng.standard_normal((5, 36))
    y_rank5 = (a_mat @ b_mat).astype(np.float32)

    q_mat = bl._fast_orthonormalize_f32(y_rank5)
    assert q_mat.dtype == np.float32
    assert q_mat.shape == (1024, 5), f"Expected exact rank 5, got shape {q_mat.shape}"
    q64 = q_mat.astype(np.float64)
    orth_err = float(np.max(np.abs(q64.T @ q64 - np.eye(5))))
    assert orth_err < 1e-5, f"Expected max|Q^T Q - I| < 1e-5, got {orth_err:.2e}"

    # 2. Ill-conditioned rank-5 1024x36 float32 matrix (singular values spanning 1..1e-4).
    scales = np.array([1.0, 1e-1, 1e-2, 1e-3, 1e-4], dtype=np.float64)
    a_ill = (a_mat * scales[None, :]).astype(np.float32)
    y_ill = np.hstack(
        [a_ill] + [a_ill[:, i % 5 : i % 5 + 1] * np.float32(0.5 * ((i % 3) + 1)) for i in range(31)]
    )
    q_ill = bl._fast_orthonormalize_f32(y_ill)
    assert q_ill.dtype == np.float32
    assert q_ill.shape == (1024, 5), f"Expected exact rank 5 on ill-conditioned input, got {q_ill.shape}"
    q_ill64 = q_ill.astype(np.float64)
    orth_err_ill = float(np.max(np.abs(q_ill64.T @ q_ill64 - np.eye(5))))
    assert orth_err_ill < 1e-5, f"Expected max|Q^T Q - I| < 1e-5, got {orth_err_ill:.2e}"


def test_embed_token_sequences_mixed_overflow_still_validates_trailing_rows() -> None:
    """Overflowing uint64/bigint rows on the mixed ndarray/list path must NOT skip trailing type validation."""
    for bad_seqs in (
        [np.array([1 << 63], dtype=np.uint64), [True, False]],
        [np.array([1 << 63], dtype=np.uint64), [1.5, 2.5]],
        [np.array([1 << 63], dtype=np.uint64), ["123", "456"]],
        [np.array([1], dtype=np.int32), [1 << 100], [True]],
    ):
        with pytest.raises(ValueError, match="integer"):
            bl.embed_token_sequences_tfidf_svd(bad_seqs)  # type: ignore[arg-type]

    # Valid mixed uint64 >= 2^63 + Python int sequences still embed cleanly without error.
    valid_mixed = [
        np.array([(1 << 63) + 1, 7], dtype=np.uint64),
        [(1 << 63) + 1, 7],
        [(1 << 63) + 2, 9],
        [(1 << 63) + 2, 9],
    ]
    embs = bl.embed_token_sequences_tfidf_svd(valid_mixed, min_df=2, max_df_ratio=0.9)
    assert embs.shape == (4, 32) and embs.dtype == np.float32
    assert np.all(np.isfinite(embs))
