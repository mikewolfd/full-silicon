"""Pure-CPU unit tests for `fast_shared.hessian_calibrator` (`fs-u0nb`)."""

from __future__ import annotations

import inspect
import os
from pathlib import Path
import subprocess
import sys
import types
import warnings

import numpy as np
import pytest

import fast_shared.hessian_calibrator as hc
from fast_shared.decontaminate import iter_word_ngrams, normalize_text, word_tokens
from fast_shared.hessian_calibrator import (
    DEFAULT_CAL_SCORE_MIN_SEQS,
    DEFAULT_CAL_SCORE_SEQ_LEN,
    DEFAULT_GPTQ_DAMP_RATIO,
    DEFAULT_HMIX_DOMAINS,
    DEFAULT_MIN_GENERAL_ANCHOR_WEIGHT,
    StreamingDomainHessianAccumulator,
    build_balanced_4domain_corpus,
    compute_qwer_token_weights,
    leave_one_domain_out_folds,
    mix_trace_normalized_hessians,
    split_half_hessian_folds,
)


def _unique_doc(prefix: str, idx: int, n_words: int = 30) -> str:
    """Build a deterministic document with zero accidental 13-gram collisions."""
    return " ".join(f"{prefix}tok{idx}w{j}" for j in range(n_words))


def test_hessian_calibrator_import_and_execution_mlx_free_and_zero_cvar_cpu() -> None:
    """Fresh subprocess import/execution stays 100% MLX-free and contains zero CVaR LP code."""
    src_text = Path(hc.__file__).read_text(encoding="utf-8")
    # Ensure zero CVaR solver/LP dependencies or definitions in hessian_calibrator.py.
    for forbidden in ("def solve_cvar", "def cvar_", "import scipy", "import cvxpy", "linprog"):
        assert forbidden not in src_text

    code = (
        "import sys, numpy as np\n"
        "sys.modules['mlx'] = None\n"
        "sys.modules['mlx.core'] = None\n"
        "sys.modules['mlx.nn'] = None\n"
        "import fast_shared.hessian_calibrator as hc\n"
        "rng = np.random.default_rng(0)\n"
        "acc = hc.StreamingDomainHessianAccumulator(4, ('web', 'code'), chunk_size=3)\n"
        "acc.update('web', rng.standard_normal((10, 4)))\n"
        "acc.update('code', rng.standard_normal((10, 4)))\n"
        "hm, meta = hc.mix_trace_normalized_hessians({'web': acc.hessian('web'), 'code': acc.hessian('code')})\n"
        "assert hm.shape == (4, 4) and np.all(np.isfinite(hm))\n"
        "w, wmeta = hc.compute_qwer_token_weights(np.linspace(0.1, 1.0, 20), k_dim=4)\n"
        "assert w.shape == (20,) and not wmeta['fallback_to_uniform']\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}"


def test_streaming_accumulator_exact_f64_f32_and_weighted_cpu() -> None:
    rng = np.random.default_rng(7)
    k = 12
    n = 95  # non-multiple of chunk_size=17
    x = rng.standard_normal((n, k))
    w = rng.uniform(0.25, 4.0, size=(n,))

    # Unweighted FP64 across multiple uneven updates
    acc64 = StreamingDomainHessianAccumulator(k, ("web", "code"), accum_dtype="float64", chunk_size=17)
    assert acc64.update("web", x[:31]) == 31
    assert acc64.update("web", x[31:70]) == 39
    assert acc64.update("web", x[70:]) == 25
    h_got = acc64.hessian("web", normalized=False)
    h_ref = x.T @ x
    assert h_got.dtype == np.float64
    np.testing.assert_allclose(h_got, h_ref, rtol=1e-12, atol=1e-11)
    np.testing.assert_allclose(h_got, h_got.T, atol=0.0)

    # Normalized: mean(diag) == 1.0
    h_norm = acc64.hessian("web", normalized=True)
    assert np.isclose(float(np.mean(np.diag(h_norm))), 1.0, rtol=1e-12, atol=1e-12)

    # Weighted FP64
    acc_w = StreamingDomainHessianAccumulator(k, ("web",), accum_dtype="float64", chunk_size=13)
    assert acc_w.update("web", x, token_weights=w) == n
    hw_ref = (x * w[:, None]).T @ x
    np.testing.assert_allclose(acc_w.hessian("web"), hw_ref, rtol=1e-12, atol=1e-11)

    # Unweighted FP32
    x32 = x.astype(np.float32)
    acc32 = StreamingDomainHessianAccumulator(k, ("web",), accum_dtype="float32", chunk_size=19)
    acc32.update("web", x32)
    h32 = acc32.hessian("web")
    assert h32.dtype == np.float32
    np.testing.assert_allclose(h32, x32.T @ x32, rtol=1e-4, atol=1e-4)

    # Strict O(K^2) buffer accounting independent of N
    summ = acc64.summary()
    assert summ["buffer_bytes"] == 2 * k * k * 8
    assert summ["rss_bytes"] > 0
    assert summ["within_rss_guard"] is True
    assert summ["domains"]["web"]["meets_2k"] is True
    assert summ["domains"]["code"]["meets_2k"] is False

    # RSS guard flags False when max_rss_bytes is tiny
    acc_tiny_guard = StreamingDomainHessianAccumulator(4, ("web",), max_rss_bytes=1)
    assert acc_tiny_guard.summary()["within_rss_guard"] is False


def test_streaming_accumulator_shared_prefix_and_keep_mask_cpu() -> None:
    rng = np.random.default_rng(11)
    k = 6
    # 3D (B=4, T=16, K=6) with shared prefix 5: b=0 keeps all 16, b=1..3 keep 11 each -> 49 tokens.
    x3 = rng.standard_normal((4, 16, k))
    mask3 = np.ones((4, 16), dtype=np.bool_)
    mask3[0, 14:] = False  # drop 2 trailing pad tokens on b=0 -> 47 tokens
    mask3[2, :8] = False   # drop 3 extra tokens past prefix on b=2 -> 44 tokens

    acc = StreamingDomainHessianAccumulator(k, ("web",), chunk_size=5)
    added = acc.update("web", x3, keep_mask=mask3, shared_prefix_len=5)
    assert added == 44

    # Reference explicit filtering
    ref_rows = [x3[0, :14]]
    ref_rows.append(x3[1, 5:])
    ref_rows.append(x3[2, 8:])
    ref_rows.append(x3[3, 5:])
    x_ref = np.concatenate(ref_rows, axis=0)
    np.testing.assert_allclose(acc.hessian("web"), x_ref.T @ x_ref, rtol=1e-12, atol=1e-11)

    # 2D (N=20, K=6) with shared_prefix_len=7 slices off leading 7 rows -> 13 rows.
    x2 = rng.standard_normal((20, k))
    acc2 = StreamingDomainHessianAccumulator(k, ("code",), chunk_size=4)
    assert acc2.update("code", x2, shared_prefix_len=7) == 13
    np.testing.assert_allclose(acc2.hessian("code"), x2[7:].T @ x2[7:], rtol=1e-12, atol=1e-11)

    # All-false keep_mask skips without error and returns 0
    assert acc2.update("code", x2, keep_mask=np.zeros(20, dtype=np.bool_)) == 0


def test_streaming_accumulator_chunked_mlx_protocol_and_errors_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify lazy `mlx.*` arrays are evaluated and cache-cleared strictly chunk-by-chunk."""
    eval_shapes: list[tuple[int, ...]] = []
    clear_count = 0

    class _FakeMlxArray:
        __module__ = "mlx.core"
        dtype = "bfloat16"

        def __init__(self, data: np.ndarray) -> None:
            self._data = data
            self.shape = data.shape
            self.ndim = data.ndim

        def __getitem__(self, item: object) -> _FakeMlxArray:
            return _FakeMlxArray(self._data[item])  # type: ignore[index]

        def astype(self, _dt: object) -> _FakeMlxArray:
            return _FakeMlxArray(self._data.astype(np.float32))

        def __array__(self, dtype: object = None, copy: object = None) -> np.ndarray:
            arr = np.asarray(self._data, dtype=dtype)
            return arr.copy() if copy else arr

    fake_mx = types.ModuleType("mlx.core")
    fake_mx.bfloat16 = "bfloat16"  # type: ignore[attr-defined]
    fake_mx.float32 = "float32"  # type: ignore[attr-defined]

    def _fake_eval(*args: _FakeMlxArray) -> None:
        for a in args:
            eval_shapes.append(a.shape)

    def _fake_clear_cache() -> None:
        nonlocal clear_count
        clear_count += 1

    fake_mx.eval = _fake_eval  # type: ignore[attr-defined]
    fake_mx.clear_cache = _fake_clear_cache  # type: ignore[attr-defined]
    fake_pkg = types.ModuleType("mlx")
    fake_pkg.core = fake_mx  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mlx", fake_pkg)
    monkeypatch.setitem(sys.modules, "mlx.core", fake_mx)

    rng = np.random.default_rng(3)
    raw = rng.standard_normal((25, 4)).astype(np.float32)
    acc = StreamingDomainHessianAccumulator(4, ("web",), chunk_size=8)
    assert acc.update("web", _FakeMlxArray(raw)) == 25
    assert eval_shapes == [(8, 4), (8, 4), (8, 4), (1, 4)]
    assert clear_count == 4
    np.testing.assert_allclose(acc.hessian("web"), raw.astype(np.float64).T @ raw.astype(np.float64), rtol=1e-6)

    # Error & warning checks
    with pytest.raises(TypeError, match="bare str"):
        StreamingDomainHessianAccumulator(4, "web")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="accum_dtype"):
        StreamingDomainHessianAccumulator(4, ("web",), accum_dtype="float16")
    with pytest.raises(ValueError, match="Unknown domain"):
        acc.update("missing", np.zeros((4, 4)))
    with pytest.raises(ValueError, match="trailing dim"):
        acc.update("web", np.zeros((4, 5)))
    with pytest.raises(ValueError, match="Non-finite"):
        acc.update("web", np.array([[1.0, np.nan, 0.0, 0.0]]))
    with pytest.raises(ValueError, match="non-negative"):
        acc.update("web", np.ones((2, 4)), token_weights=np.array([1.0, -0.5]))

    empty_acc = StreamingDomainHessianAccumulator(8, ("web",))
    with pytest.raises(ValueError, match="zero accumulated tokens"):
        empty_acc.hessian("web")

    # Zero trace raises on normalized=True
    empty_acc.update("web", np.zeros((20, 8)))
    with pytest.raises(ValueError, match="non-positive/dead trace"):
        empty_acc.hessian("web", normalized=True)

    # N_cal < 2K warns
    small_acc = StreamingDomainHessianAccumulator(8, ("web",))
    small_acc.update("web", np.ones((6, 8)))
    with pytest.warns(UserWarning, match="under-sampled"):
        small_acc.hessian("web")
    with pytest.warns(UserWarning, match="under-sampled"):
        chk = small_acc.check_sample_size(warn=True, per_domain=True)
    assert not chk["ok"]

    # N_cal >= 2K but skewed N_eff < 2K warns
    skew_acc = StreamingDomainHessianAccumulator(8, ("web",))
    skew_w = np.full(32, 1e-4)
    skew_w[0] = 100.0
    skew_acc.update("web", np.ones((32, 8)), token_weights=skew_w)
    with pytest.warns(UserWarning, match="N_eff"):
        skew_acc.hessian("web")


def test_qwer_token_weights_formula_fallback_and_validation_cpu() -> None:
    kl = np.array([0.0, 0.1, 0.5, 1.0, 2.0, 10.0, 50.0, 100.0] * 10, dtype=np.float64)
    med = float(np.median(kl))
    for w_max in (4.0, 8.0):
        w, meta = compute_qwer_token_weights(kl, k_dim=8, w_max=w_max)
        expected = 0.25 + 0.75 * np.clip(kl / med, 0.25, w_max)
        np.testing.assert_allclose(w, expected, rtol=1e-12, atol=1e-12)
        assert not meta["fallback_to_uniform"]
        assert meta["meets_neff"]
        assert meta["n_eff"] >= 16.0

    # Extreme spike with high w_max collapses N_eff < 2*K -> auto-fallback + UserWarning
    kl_spike = np.ones(40, dtype=np.float64)
    kl_spike[:2] = 1000.0
    with pytest.warns(UserWarning, match="collapsed N_eff"):
        w_fb, meta_fb = compute_qwer_token_weights(kl_spike, k_dim=16, w_max=64.0)
    assert meta_fb["fallback_to_uniform"] is True
    assert meta_fb["fallback_reason"] == "neff_below_threshold"
    np.testing.assert_array_equal(w_fb, np.ones(40, dtype=np.float64))
    assert meta_fb["raw_n_eff"] < 32.0
    assert meta_fb["n_eff"] == 40.0

    # Near-zero median KL returns uniform ones
    kl_zero = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 2.0])
    w_z, meta_z = compute_qwer_token_weights(kl_zero, k_dim=2)
    assert meta_z["fallback_to_uniform"] is True
    assert meta_z["fallback_reason"] == "median_kl_near_zero"
    np.testing.assert_array_equal(w_z, np.ones(6))

    # Validation
    with pytest.raises(ValueError, match="alpha_anc"):
        compute_qwer_token_weights([1.0, 2.0], k_dim=1, alpha_anc=0.20)
    with pytest.raises(ValueError, match="w_max > w_min > 0"):
        compute_qwer_token_weights([1.0, 2.0], k_dim=1, w_min=2.0, w_max=2.0)
    with pytest.raises(ValueError, match="non-negative"):
        compute_qwer_token_weights([1.0, -0.1], k_dim=1)
    with pytest.raises(ValueError, match="finite"):
        compute_qwer_token_weights([1.0, np.inf], k_dim=1)
    with pytest.raises(ValueError, match="non-empty 1D"):
        compute_qwer_token_weights([], k_dim=1)
    with pytest.raises(TypeError, match="not bool"):
        compute_qwer_token_weights([1.0], k_dim=True)  # type: ignore[arg-type]


def test_mix_trace_normalized_hessians_invariance_anchor_and_dead_channels_cpu() -> None:
    rng = np.random.default_rng(19)
    k = 8
    mats = {}
    for d in DEFAULT_HMIX_DOMAINS:
        a = rng.standard_normal((24, k))
        mats[d] = a.T @ a

    assert DEFAULT_MIN_GENERAL_ANCHOR_WEIGHT == 0.20
    assert DEFAULT_GPTQ_DAMP_RATIO == 0.20

    # Scale invariance: multiplying "code" by 1e6 must not change trace-normalized mix direction!
    scaled = dict(mats)
    scaled["code"] = mats["code"] * 1e6
    h_base_u, _ = mix_trace_normalized_hessians(mats, damp_ratio=0.0, rescale_to_global_mean_diag=False)
    h_scal_u, _ = mix_trace_normalized_hessians(scaled, damp_ratio=0.0, rescale_to_global_mean_diag=False)
    np.testing.assert_allclose(h_base_u, h_scal_u, rtol=1e-12, atol=1e-12)
    assert np.isclose(float(np.mean(np.diag(h_base_u))), 1.0, rtol=1e-12)

    h_base_r, m_base = mix_trace_normalized_hessians(mats, damp_ratio=0.20, rescale_to_global_mean_diag=True)
    h_scal_r, m_scal = mix_trace_normalized_hessians(scaled, damp_ratio=0.20, rescale_to_global_mean_diag=True)
    np.testing.assert_allclose(
        h_base_r / m_base["post_damp_mean_diag"],
        h_scal_r / m_scal["post_damp_mean_diag"],
        rtol=1e-12,
        atol=1e-12,
    )

    # Anti-lobotomy guard (HeteroSafetyProofs.lean): alpha < 0.20 rejected unless ablation flag set
    with pytest.raises(ValueError, match="Anti-lobotomy anchor guard"):
        mix_trace_normalized_hessians({"code": mats["code"], "math": mats["math"]})
    with pytest.raises(ValueError, match="Anti-lobotomy anchor guard"):
        mix_trace_normalized_hessians(mats, {"web": 0.19, "code": 0.27, "math": 0.27, "json": 0.27})
    with pytest.raises(ValueError, match="Anti-lobotomy anchor guard"):
        mix_trace_normalized_hessians(mats, {"code": 1.0})  # omitted "web" -> weight 0

    # Boundary alpha == 0.20 passes; c4 alias passes; unanchored ablation passes
    _, m_ok = mix_trace_normalized_hessians(mats, {"web": 0.20, "code": 0.80})
    assert np.isclose(m_ok["general_anchor_weight"], 0.20)
    _, m_c4 = mix_trace_normalized_hessians({"c4": mats["web"], "code": mats["code"]}, {"c4": 0.25, "code": 0.75})
    assert np.isclose(m_c4["general_anchor_weight"], 0.25)
    _, m_abl = mix_trace_normalized_hessians({"code": mats["code"]}, allow_unanchored_ablation=True)
    assert m_abl["general_anchor_weight"] == 0.0 and m_abl["allow_unanchored_ablation"] is True

    # Dead-channel safe handling (H_ii <= 1e-12 with noisy off-diagonal)
    h_dead_a = np.eye(4)
    h_dead_a[2, 2] = 0.0
    h_dead_a[2, 0] = 1e-7
    h_dead_a[0, 2] = 1e-7
    h_dead_b = np.eye(4) * 5.0
    h_dead_b[2, 2] = 1e-15
    h_mix_d, m_d = mix_trace_normalized_hessians({"web": h_dead_a, "code": h_dead_b}, damp_ratio=0.0)
    assert m_d["n_dead_channels"] == 1
    assert m_d["dead_channel_indices"] == [2]
    assert np.all(h_mix_d[2, :] == 0.0) and np.all(h_mix_d[:, 2] == 0.0)
    # With ridge damping, strictly SPD (Cholesky succeeds, zero NaNs)
    h_mix_spd, _ = mix_trace_normalized_hessians({"web": h_dead_a, "code": h_dead_b}, damp_ratio=0.20)
    chol = np.linalg.cholesky(h_mix_spd)
    assert np.all(np.isfinite(chol)) and np.all(np.diag(chol) > 0.0)

    # All-dead positive-weight domain rejected; negative weights rejected
    with pytest.raises(ValueError, match="zero/dead trace"):
        mix_trace_normalized_hessians({"web": np.zeros((4, 4)), "code": np.eye(4)})
    with pytest.raises(ValueError, match="non-negative"):
        mix_trace_normalized_hessians(mats, {"web": 0.5, "code": -0.1, "math": 0.3, "json": 0.3})
    with pytest.raises(ValueError, match="unknown domains"):
        mix_trace_normalized_hessians(mats, {"web": 0.5, "nope": 0.5})


def test_build_balanced_4domain_corpus_disjoint_and_deterministic_cpu() -> None:
    shared_13 = " ".join(f"sharedphraseword{i}" for i in range(15))
    sources: dict[str, list[str | dict[str, object]]] = {}
    for dom in DEFAULT_HMIX_DOMAINS:
        items: list[str | dict[str, object]] = [
            _unique_doc(dom, i, n_words=40) for i in range(40)
        ]
        # Inject exact duplicate and 13-gram overlap items
        items.append(items[0])
        items.append(f"leadin{dom} {shared_13} taila{dom}")
        items.append(f"other{dom} {shared_13} tailb{dom}")
        sources[dom] = items

    c1 = build_balanced_4domain_corpus(
        sources, n_cal_tokens=200, k_dim=600, cal_score_seqs=32, cal_score_seq_len=256, seed=123
    )
    c2 = build_balanced_4domain_corpus(
        sources, n_cal_tokens=200, k_dim=600, cal_score_seqs=32, cal_score_seq_len=256, seed=123
    )
    assert c1["target_tokens"] == 1200  # max(200, 2*600)
    assert c1["cal_fit"] == c2["cal_fit"]
    assert c1["cal_score"] == c2["cal_score"]
    assert c1["n_score_seqs"] == 32
    # Docs are only 40 words (< 256), so widened 32x256 gate MUST be False!
    assert c1["meets_widened_cal_score"] is False
    assert c1["n_score_seqs_meeting_widened_len"] == 0
    assert c1["meets_2k"] is True
    assert c1["disjoint_verified"] is True
    assert DEFAULT_CAL_SCORE_MIN_SEQS == 32 and DEFAULT_CAL_SCORE_SEQ_LEN == 256

    # Drain the entire pool (target larger than pool) so every injected duplicate & 13-gram overlap is checked
    with pytest.warns(UserWarning, match="target"):
        c_full = build_balanced_4domain_corpus(
            sources, n_cal_tokens=20000, cal_score_seqs=16, cal_score_seq_len=32, seed=123
        )
    assert (
        c_full["dropped"]["duplicate_score"]
        + c_full["dropped"]["overlap_score"]
        + c_full["dropped"]["duplicate_fit"]
    ) == 11  # 4 exact dups (1/dom) + 7 cross/within-domain 13-gram overlaps of shared_13 (8 copies -> 1 kept)

    # Independently verify zero exact & zero 13-gram word overlap between cal_fit and cal_score
    fit_exact = {normalize_text(r["text"]) for r in c1["cal_fit"]}
    score_exact = {normalize_text(r["text"]) for r in c1["cal_score"]}
    assert not (fit_exact & score_exact)
    fit_g = {g for r in c1["cal_fit"] for g in iter_word_ngrams(word_tokens(r["text"]), 13)}
    score_g = {g for r in c1["cal_score"] for g in iter_word_ngrams(word_tokens(r["text"]), 13)}
    assert not (fit_g & score_g)

    # Small cal_score -> meets_widened_cal_score is False; optional ocr_vlm included when present
    sources_opt = dict(sources)
    sources_opt["c4"] = sources_opt.pop("web")
    sources_opt["ocr_vlm"] = [{"id": f"ocr_{i}", "text": _unique_doc("ocr", i, 35)} for i in range(25)]
    c_opt = build_balanced_4domain_corpus(sources_opt, n_cal_tokens=400, cal_score_seqs=10, seed=7)
    assert c_opt["domains"] == ["c4", "code", "math", "json", "ocr_vlm"]
    assert c_opt["meets_widened_cal_score"] is False
    assert c_opt["fit_by_domain"]["ocr_vlm"] > 0

    # Shortfall emits UserWarning; missing core domain raises ValueError
    with pytest.warns(UserWarning, match="target"):
        c_short = build_balanced_4domain_corpus(sources, n_cal_tokens=999999, cal_score_seqs=4)
    assert c_short["meets_target_tokens"] is False
    with pytest.raises(ValueError, match="missing required core domains"):
        build_balanced_4domain_corpus({"web": ["a"], "code": ["b"], "math": ["c"]})

    # Widened cal_score requires actual >= 256-token docs (not just cal_score_seq_len=256 arg)
    long_sources = {
        dom: [_unique_doc(f"long{dom}", i, n_words=260) for i in range(12)]
        for dom in DEFAULT_HMIX_DOMAINS
    }
    c_long = build_balanced_4domain_corpus(
        long_sources, n_cal_tokens=1000, cal_score_seqs=32, cal_score_seq_len=256, seed=11
    )
    assert c_long["n_score_seqs"] == 32
    assert c_long["min_score_est_tokens"] >= 256
    assert c_long["n_score_seqs_meeting_widened_len"] == 32
    assert c_long["meets_widened_cal_score"] is True


def test_lodo_and_split_half_folds_cpu() -> None:
    rng = np.random.default_rng(29)
    k = 4
    batches = {d: rng.standard_normal((24, k)) for d in DEFAULT_HMIX_DOMAINS}
    h_dom = {d: x.T @ x for d, x in batches.items()}

    # LODO fails when holding out sole general domain without ablation flag
    with pytest.raises(ValueError, match="LODO fold holding out 'web'"):
        leave_one_domain_out_folds(h_dom)

    folds = leave_one_domain_out_folds(h_dom, allow_unanchored_ablation=True, damp_ratio=0.1)
    assert set(folds.keys()) == set(DEFAULT_HMIX_DOMAINS)
    for held, (hm, meta) in folds.items():
        assert hm.shape == (k, k)
        assert meta["held_out_domain"] == held
        assert held not in meta["train_domains"]
        assert len(meta["train_domains"]) == 3

    # LODO succeeds without ablation flag when two general domains are present
    h_two_gen = dict(h_dom)
    h_two_gen["c4"] = rng.standard_normal((24, k))
    h_two_gen["c4"] = h_two_gen["c4"].T @ h_two_gen["c4"]
    folds_ok = leave_one_domain_out_folds(h_two_gen)
    assert set(folds_ok.keys()) == set(h_two_gen.keys())

    # Split-half partitions tokens disjointly so raw Gram halves sum to full Gram
    sh1 = split_half_hessian_folds(batches, seed=99, damp_ratio=0.0, rescale_to_global_mean_diag=False)
    sh2 = split_half_hessian_folds(batches, seed=99, damp_ratio=0.0, rescale_to_global_mean_diag=False)
    np.testing.assert_array_equal(sh1["fold_a"]["hessian"], sh2["fold_a"]["hessian"])
    for d in DEFAULT_HMIX_DOMAINS:
        assert sh1["split_counts"][d]["fold_a_tokens"] == 12
        assert sh1["split_counts"][d]["fold_b_tokens"] == 12
        summed = sh1["fold_a"]["domain_hessians"][d] + sh1["fold_b"]["domain_hessians"][d]
        np.testing.assert_allclose(summed, h_dom[d], rtol=1e-12, atol=1e-11)

    # 3D sequence split-half keeps whole sequences intact
    batches_3d = {d: rng.standard_normal((10, 4, k)) for d in ("web", "code")}
    sh3 = split_half_hessian_folds(batches_3d, seed=5)
    assert sh3["split_counts"]["web"]["fold_a_tokens"] == 20
    assert sh3["split_counts"]["web"]["fold_b_tokens"] == 20

    # Frozen contract signature check
    assert "k_dim" in inspect.signature(compute_qwer_token_weights).parameters


def test_dead_channel_decoupling_resurrection_wipe_and_p2_guards_cpu() -> None:
    """Regression tests for P1-5 (dead-channel edge cases) and P2 calibrator guards."""
    # 1. Low-scale noisy off-diagonal on a dead channel is decoupled BEFORE trace-norm -> stays PSD!
    h_low = np.array([[0.0, 1e-7], [1e-7, 1e-10]], dtype=np.float64)
    h_hi = np.eye(2, dtype=np.float64)
    h_psd, meta_psd = mix_trace_normalized_hessians(
        {"web": h_low, "code": h_hi}, damp_ratio=0.0, rescale_to_global_mean_diag=False
    )
    eigs = np.linalg.eigvalsh(h_psd)
    assert np.all(eigs >= 0.0), f"Expected PSD after decoupling, got eigs={eigs}"
    assert meta_psd["n_dead_channels"] == 0
    assert h_psd[0, 1] == 0.0 and h_psd[1, 0] == 0.0

    # 2. Doubly-dead channel stays dead even with a 1e6 sibling (no resurrection after rescaling!)
    h_d1 = np.diag([1e-13, 2e-12]).astype(np.float64)
    h_d2 = np.diag([1e-13, 1e6]).astype(np.float64)
    h_dd, meta_dd = mix_trace_normalized_hessians(
        {"web": h_d1, "code": h_d2}, damp_ratio=0.0, rescale_to_global_mean_diag=True
    )
    assert meta_dd["n_dead_channels"] == 1
    assert meta_dd["dead_channel_indices"] == [0]
    assert h_dd[0, 0] == 0.0 and h_dd[1, 1] > 0.0

    # 3. Disjoint 2e-12 alive domains are NOT wiped to zero when rescaled by global_mean_diag!
    h_a = np.diag([2e-12, 0.0]).astype(np.float64)
    h_b = np.diag([0.0, 2e-12]).astype(np.float64)
    h_disj, meta_disj = mix_trace_normalized_hessians(
        {"web": h_a, "code": h_b}, damp_ratio=0.0, rescale_to_global_mean_diag=True
    )
    assert meta_disj["n_dead_channels"] == 0
    np.testing.assert_allclose(np.diag(h_disj), [1e-12, 1e-12], rtol=1e-12)

    # 4. P2: masked-out NaN/negative token_weights are ignored; active invalid weights still raise
    acc = StreamingDomainHessianAccumulator(4, ("web",), chunk_size=4)
    x = np.ones((4, 4), dtype=np.float64)
    mask = np.array([True, False, True, False])
    tw = np.array([1.0, np.nan, 2.0, -5.0], dtype=np.float64)
    assert acc.update("web", x, token_weights=tw, keep_mask=mask) == 2
    with pytest.raises(ValueError, match="finite"):
        acc.update("web", x, token_weights=np.array([np.nan, 1.0, 1.0, 1.0]), keep_mask=mask)

    # 5. P2: huge 1e308 domain_weights do not overflow sum to inf
    h_bigw, meta_bigw = mix_trace_normalized_hessians(
        {"web": np.eye(2), "code": np.eye(2)},
        {"web": 1e308, "code": 1e308},
        damp_ratio=0.0,
    )
    assert np.isclose(meta_bigw["domain_weights"]["web"], 0.5)
    assert np.isclose(meta_bigw["domain_weights"]["code"], 0.5)
    assert np.all(np.isfinite(h_bigw))

    # 6. P2: unknown domain keys rejected in LODO domain_weights and split_half token_weights/domain_weights
    with pytest.raises(ValueError, match="unknown domains"):
        leave_one_domain_out_folds(
            {"web": np.eye(2), "code": np.eye(2)},
            domain_weights={"web": 0.5, "code": 0.5, "typo": 0.1},
            allow_unanchored_ablation=True,
        )
    batches = {"web": np.ones((4, 2)), "code": np.ones((4, 2))}
    with pytest.raises(ValueError, match="unknown domains"):
        split_half_hessian_folds(batches, token_weights={"typo": np.ones(4)})
    with pytest.raises(ValueError, match="unknown domains"):
        split_half_hessian_folds(batches, domain_weights={"web": 0.5, "typo": 0.5})
