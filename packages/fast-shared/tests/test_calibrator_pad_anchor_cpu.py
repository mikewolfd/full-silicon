"""Pure-CPU regression tests for `fs-1q05` (trailing <pad> masking & QEP N < K guard)
and `fs-qhx9` (anti-lobotomy general anchor floor alpha >= 0.20 & eta > 0.3049 guard).
"""

from __future__ import annotations

import json
from pathlib import Path
import warnings

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from fast_gemma4.gptq_calibrate import (
    DEFAULT_CAL_PROMPTS,
    build_cal_token_keep_mask,
    load_cal_prompts,
)
from fast_shared.gptq_mlx_packer import (
    compute_mixquant_qep_target,
    quantize_gptq_linear,
)
from fast_shared.mixed_bit_calibrator import (
    DEFAULT_GENERAL_ANCHOR_SEQUENCES,
    DEFAULT_MIN_GENERAL_ANCHOR_WEIGHT,
    DOMAIN_DIVERGENCE_ETA_THRESHOLD,
    _build_padded_token_batches,
    _select_eligible_token_indices,
    build_hutchinson_cli_parser,
    calibrate_qwen3_hutchinson_kkt,
    classify_calibration_domain,
    compute_domain_divergence_eta,
    enforce_general_anchor_mix,
    load_calibration_sequences,
)


class _ToyAttn(nn.Module):
    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden, hidden, bias=False)

    def __call__(self, x: mx.array, mask: mx.array | None = None) -> mx.array:
        del mask
        return self.proj(x) * 0.2


class _ToyMlp(nn.Module):
    def __init__(self, hidden: int, inter: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden, inter, bias=False)
        self.up_proj = nn.Linear(hidden, inter, bias=False)
        self.down_proj = nn.Linear(inter, hidden, bias=False)


class _ToyLayer(nn.Module):
    def __init__(self, hidden: int, inter: int) -> None:
        super().__init__()
        self.is_linear = False
        self.input_layernorm = nn.RMSNorm(hidden)
        self.self_attn = _ToyAttn(hidden)
        self.post_attention_layernorm = nn.RMSNorm(hidden)
        self.mlp = _ToyMlp(hidden, inter)


class _ToyModel(nn.Module):
    def __init__(self, vocab: int = 32, hidden: int = 16, inter: int = 16, num_layers: int = 2) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, hidden)
        self.layers = [_ToyLayer(hidden, inter) for _ in range(num_layers)]
        self.norm = nn.RMSNorm(hidden)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)

    def forward_hidden(self, ids: mx.array, cache: object | None = None) -> mx.array:
        del cache
        h = self.embed_tokens(ids)
        for layer in self.layers:
            h = h + layer.self_attn(layer.input_layernorm(h), None)
            x = layer.post_attention_layernorm(h)
            mid = nn.silu(layer.mlp.gate_proj(x)) * layer.mlp.up_proj(x)
            h = h + layer.mlp.down_proj(mid)
        return self.norm(h)

    def project_logits(self, h: mx.array) -> mx.array:
        return self.lm_head(h)


# ---------------------------------------------------------------------------
# fs-1q05: Trailing <pad> Token Masking & QEP N < K Rank-Deficiency Guard
# ---------------------------------------------------------------------------


def test_gemma4_build_cal_token_keep_mask_excludes_all_trailing_pads_cpu() -> None:
    """Zero <pad> positions survive build_cal_token_keep_mask, with or without shared-prefix dedup."""
    pad_id = 0
    # 4 prompts sharing a 10-token prefix, right-padded to seq_len=32 with 25-60% trailing <pad>
    pfx = list(range(101, 111))
    rows = [
        pfx + [201, 202, 203, 204] + [pad_id] * 18,
        pfx + [211, 212, 213, 214, 215, 216] + [pad_id] * 16,
        pfx + [221, 222] + [pad_id] * 20,
        pfx + [231, 232, 233, 234, 235, 236, 237, 238, 239, 240] + [pad_id] * 12,
    ]
    real_lens = [14, 16, 12, 20]

    # 1. With shared-prefix dedup enabled
    mask_dedup, st_dedup = build_cal_token_keep_mask(
        rows, pad_id=pad_id, real_lens=real_lens, deduplicate_shared_prefix=True
    )
    arr = np.asarray(rows)
    assert int(np.count_nonzero(arr[mask_dedup] == pad_id)) == 0
    assert st_dedup["n_pad_tokens_masked"] == sum(32 - rl for rl in real_lens)
    assert st_dedup["shared_prefix_tokens"] == 10
    # Kept = 14 (row 0) + (16-10) + (12-10) + (20-10) = 32 real non-dedup tokens
    assert st_dedup["n_kept_tokens"] == 32

    # 2. With shared-prefix dedup disabled and real_lens=None (pad_id detection alone)
    mask_nodedup, st_nodedup = build_cal_token_keep_mask(
        rows, pad_id=pad_id, real_lens=None, deduplicate_shared_prefix=False
    )
    assert int(np.count_nonzero(arr[mask_nodedup] == pad_id)) == 0
    assert st_nodedup["n_kept_tokens"] == sum(real_lens)
    assert st_nodedup["n_pad_tokens_masked"] == sum(32 - rl for rl in real_lens)

    # 3. Single-prompt B=1 still excludes trailing <pad>
    mask_b1, st_b1 = build_cal_token_keep_mask([rows[0]], pad_id=pad_id, deduplicate_shared_prefix=True)
    assert int(np.count_nonzero(np.asarray([rows[0]])[mask_b1] == pad_id)) == 0
    assert st_b1["n_kept_tokens"] == 14
    assert st_b1["n_pad_tokens_masked"] == 18


def test_pad_masking_prevents_gptq_oos_mse_corruption_cpu() -> None:
    """Excluding 40% outlier <pad> activation rows prevents GPTQ OOS MSE corruption (fs-1q05 Probe P5)."""
    rng = np.random.default_rng(105)
    in_d, out_d = 128, 32
    w = rng.normal(0.0, 0.08, size=(out_d, in_d)).astype(np.float32)

    # Correlated real activations + 40% high-norm untrained <pad> activations
    z_real = rng.normal(0.0, 1.0, size=(300, in_d)).astype(np.float32)
    x_real = z_real.copy()
    x_real[:, 1::2] = 0.85 * z_real[:, 0::2] + 0.15 * z_real[:, 1::2]

    x_ood = rng.normal(0.0, 1.0, size=(256, in_d)).astype(np.float32)
    x_ood[:, 1::2] = 0.85 * x_ood[:, 0::2] + 0.15 * x_ood[:, 1::2]

    pad_vec = rng.normal(0.0, 6.0, size=(1, in_d)).astype(np.float32)
    x_pad = pad_vec + rng.normal(0.0, 0.2, size=(200, in_d)).astype(np.float32)
    x_corrupt = np.concatenate([x_real, x_pad], axis=0)

    ql_corrupt, _ = quantize_gptq_linear(w, x_corrupt, bits=4, group_size=64, warn_underdetermined=False)
    ql_clean, _ = quantize_gptq_linear(w, x_real, bits=4, group_size=64, warn_underdetermined=False)

    def _deq(ql):
        wh = mx.dequantize(
            ql.weight, ql.scales.astype(mx.float32), ql.biases.astype(mx.float32),
            group_size=64, bits=4, mode="affine", dtype=mx.float32,
        )
        mx.eval(wh)
        return np.asarray(wh, dtype=np.float32)

    mse_corrupt = float(np.mean((x_ood @ (_deq(ql_corrupt) - w).T) ** 2))
    mse_clean = float(np.mean((x_ood @ (_deq(ql_clean) - w).T) ** 2))
    assert mse_clean < mse_corrupt * 0.80


def test_hutchinson_kkt_excludes_trailing_pads_from_elig_idx_and_fork_mask_cpu() -> None:
    """Zero <pad> tokens enter elig_idx or fork_mask in calibrate_qwen3_hutchinson_kkt & batch packing."""
    pad_id = 31

    # 1. Direct helper check
    row = np.array([1, 2, 3, 4, pad_id, pad_id, pad_id, pad_id], dtype=np.int32)
    elig, n_pad = _select_eligible_token_indices(row, start_tok=0, pad_token_id=pad_id)
    assert np.array_equal(elig, np.array([0, 1, 2, 3]))
    assert n_pad == 4
    assert not np.any(row[elig] == pad_id)

    # All-pad row returns empty elig safely
    all_pad = np.full((6,), pad_id, dtype=np.int32)
    elig_empty, n_pad_all = _select_eligible_token_indices(all_pad, start_tok=0, pad_token_id=pad_id)
    assert elig_empty.size == 0
    assert n_pad_all == 6

    # 2. Micro-batch trimming eliminates wasted padding up to --seq-len 256
    batches = _build_padded_token_batches(
        [[1, 2, 3, 4], [5, 6, 7, 8, 9, 10]],
        seq_len=256,
        batch_size=2,
        pad_token_id=pad_id,
    )
    assert len(batches) == 1
    assert tuple(batches[0].shape) == (2, 6)  # Trimmed to max real len 6 instead of 256!

    # 3. End-to-end pure-CPU calibrate_qwen3_hutchinson_kkt with 75% trailing <pad> tokens
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        mx.random.seed(42)
        model = _ToyModel(vocab=32, hidden=16, inter=16, num_layers=2)
        mx.eval(model.parameters())

        # Real length = 4 tokens per sequence; padded to 16 (75% trailing <pad>!)
        real_batch = mx.array([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=mx.int32)
        pad_batch = mx.array(
            [
                [1, 2, 3, 4] + [pad_id] * 12,
                [5, 6, 7, 8] + [pad_id] * 12,
            ],
            dtype=mx.int32,
        )

        # Unpadded reference vs padded with pad_token_id masking (both fork_mask=True & False)
        for use_fork in (True, False):
            res_real = calibrate_qwen3_hutchinson_kkt(
                model,
                [real_batch],
                use_fork_mask=use_fork,
                fork_threshold=0.0,
                k_probes=1,
                seed=99,
                group_size=8,
                check_grad_parity=False,
                deduplicate_shared_prefix=False,
                pad_token_id=pad_id,
            )
            res_pad = calibrate_qwen3_hutchinson_kkt(
                model,
                [pad_batch],
                use_fork_mask=use_fork,
                fork_threshold=0.0,
                k_probes=1,
                seed=99,
                group_size=8,
                check_grad_parity=False,
                deduplicate_shared_prefix=False,
                pad_token_id=pad_id,
            )
            assert res_pad["pad_tokens_excluded"] == 24
            assert res_pad["mean_masked_tokens_per_seq"] == pytest.approx(4.0)
            assert res_real["mean_masked_tokens_per_seq"] == pytest.approx(4.0)
            assert np.all(np.isfinite(res_pad["lambda_mlp"]))
            assert all(x > 0.0 for x in res_pad["lambda_mlp"])

        # All-pad sequence alongside valid sequence does not NaN or ZeroDivisionError
        mixed_allpad = mx.array([[1, 2, 3, 4], [pad_id, pad_id, pad_id, pad_id]], dtype=mx.int32)
        res_allpad = calibrate_qwen3_hutchinson_kkt(
            model,
            [mixed_allpad],
            use_fork_mask=True,
            k_probes=1,
            seed=7,
            group_size=8,
            check_grad_parity=False,
            deduplicate_shared_prefix=False,
            pad_token_id=pad_id,
        )
        assert res_allpad["pad_tokens_excluded"] == 4
        assert np.all(np.isfinite(res_allpad["lambda_mlp"]))
    finally:
        mx.set_default_device(prev_dev)


def test_compute_mixquant_qep_target_n_lt_k_warning_and_guard_metadata_cpu() -> None:
    """compute_mixquant_qep_target emits UserWarning & rank-deficiency metadata when N < K (fs-1q05)."""
    rng = np.random.default_rng(1050)
    out_d, in_d = 16, 128
    w0 = rng.normal(0.0, 0.08, size=(out_d, in_d)).astype(np.float32)

    # 1. Underdetermined (N=32 < K=128 -> nullspace=75%): warning fires + metadata flags True
    x_fp_u = rng.normal(0.0, 1.0, size=(32, in_d)).astype(np.float32)
    x_hat_u = x_fp_u + 0.1 * x_fp_u
    with pytest.warns(UserWarning, match=r"MixQuant/QEP calibration is underdetermined"):
        w_opt_u, info_u = compute_mixquant_qep_target(w0, x_hat_u, x_fp_u, alpha=0.25)
    assert info_u["qep_applied"] == 1.0
    assert info_u["n_cal"] == 32
    assert info_u["in_features"] == 128
    assert info_u["n_cal_underdetermined"] is True
    assert info_u["qep_underdetermined"] is True
    assert info_u["nullspace_frac"] == pytest.approx(0.75)
    assert np.all(np.isfinite(w_opt_u))

    # 2. Optional opt-in skip_if_underdetermined=True returns w0 unchanged
    w_skip, info_skip = compute_mixquant_qep_target(
        w0, x_hat_u, x_fp_u, alpha=0.25, warn_underdetermined=False, skip_if_underdetermined=True
    )
    assert np.array_equal(w_skip, w0)
    assert info_skip["qep_applied"] == 0.0
    assert info_skip["qep_skipped_underdetermined"] is True
    assert info_skip["n_cal_underdetermined"] is True

    # 3. Full-rank (N=160 >= K=128): zero warning and n_cal_underdetermined=False
    x_fp_ok = rng.normal(0.0, 1.0, size=(160, in_d)).astype(np.float32)
    x_hat_ok = x_fp_ok + 0.1 * x_fp_ok
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        _w_ok, info_ok = compute_mixquant_qep_target(w0, x_hat_ok, x_fp_ok, alpha=0.25)
    assert not [w for w in rec if "underdetermined" in str(w.message)]
    assert info_ok["n_cal"] == 160
    assert info_ok["in_features"] == 128
    assert info_ok["n_cal_underdetermined"] is False
    assert info_ok["qep_underdetermined"] is False
    assert info_ok["nullspace_frac"] == 0.0


# ---------------------------------------------------------------------------
# fs-qhx9: Anti-Lobotomy General Anchor Floor (alpha >= 0.20) & eta > 0.3049
# ---------------------------------------------------------------------------


def test_domain_divergence_eta_and_mixed_bit_calibrator_anchor_floor_cpu(tmp_path: Path) -> None:
    """Default calibration mixes include >=20% general anchors; narrow math-only triggers guard & eta > 0.3049."""
    assert DEFAULT_MIN_GENERAL_ANCHOR_WEIGHT == pytest.approx(0.20)
    assert DOMAIN_DIVERGENCE_ETA_THRESHOLD == pytest.approx(0.3049)
    assert len(DEFAULT_GENERAL_ANCHOR_SEQUENCES) >= 8
    assert all(classify_calibration_domain(s) != "math" for s in DEFAULT_GENERAL_ANCHOR_SEQUENCES)

    # Exact TV distance math
    assert compute_domain_divergence_eta([1.0, 1.0, 1.0, 1.0]) == pytest.approx(0.0)
    assert compute_domain_divergence_eta([1.0, 0.0, 0.0, 0.0]) == pytest.approx(0.75)
    assert compute_domain_divergence_eta([0.9, 0.1], [0.1, 0.9]) == pytest.approx(0.80)

    # 1. Built-in default (dataset=None, n_cal=16): MUST inject >=20% general anchors (4/16 = 0.25)
    with pytest.warns(UserWarning, match=r"eta=.*exceeds"):
        texts_def, ids_def, meta_def = load_calibration_sequences(None, 16, return_meta=True)
    assert len(texts_def) == 16
    assert meta_def["raw_alpha_general"] == 0.0
    assert meta_def["alpha_general"] >= 0.20
    assert meta_def["anchors_injected"] >= 4
    assert sum(meta_def["anchor_mask"]) >= 4
    assert meta_def["domain_divergence_eta"] > DOMAIN_DIVERGENCE_ETA_THRESHOLD
    assert meta_def["eta_exceeds_threshold"] is True
    assert meta_def["warning"] is not None

    # 2. Narrow MATH-500 JSONL: enforces >=20% general anchors by default; explicit opt-out disables injection
    math_path = tmp_path / "narrow_math.jsonl"
    rows = [
        {"unique_id": f"m_{i}", "level": (i % 5) + 1, "problem": f"Solve x + {i} = 10", "solution": f"x = {10 - i}", "answer": str(10 - i)}
        for i in range(10)
    ]
    math_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    with pytest.warns(UserWarning, match=r"eta=.*exceeds"):
        t_anch, id_anch, m_anch = load_calibration_sequences(math_path, 10, return_meta=True)
    assert len(t_anch) == 10
    assert m_anch["alpha_general"] >= 0.20
    assert m_anch["anchors_injected"] == 2
    assert any(x.startswith("general_anchor_") for x in id_anch)
    assert m_anch["eta_exceeds_threshold"] is True

    # Explicit opt-out preserves pure math-only set while still warning on eta > 0.3049
    with pytest.warns(UserWarning, match=r"eta=.*exceeds"):
        t_optout, id_optout, m_optout = load_calibration_sequences(
            math_path, 10, allow_unanchored_calibration=True, return_meta=True
        )
    assert len(t_optout) == 10
    assert m_optout["anchors_injected"] == 0
    assert m_optout["alpha_general"] == 0.0
    assert not any(x.startswith("general_anchor_") for x in id_optout)
    assert m_optout["domain_divergence_eta"] == pytest.approx(0.75)
    assert m_optout["eta_exceeds_threshold"] is True

    # CLI exposes anchor floor knobs
    parser = build_hutchinson_cli_parser()
    ns = parser.parse_args(["--model-dir", "dummy"])
    assert ns.min_general_anchor_weight == pytest.approx(0.20)
    assert ns.allow_unanchored_calibration is False
    ns_off = parser.parse_args(["--model-dir", "dummy", "--allow-unanchored-calibration", "--min-general-anchor-weight", "0.30"])
    assert ns_off.allow_unanchored_calibration is True
    assert ns_off.min_general_anchor_weight == pytest.approx(0.30)


def test_gemma4_load_cal_prompts_anchor_floor_and_eta_guard_cpu(tmp_path: Path) -> None:
    """fast-gemma4 default 4-domain mix is balanced (eta=0, alpha=0.75); math-only triggers anchor floor + eta warning."""
    # 1. Default 16 prompts: balanced 4 math + 4 code + 4 JSON + 4 prose -> eta=0.0, zero warning
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        prompts_def, meta_def = load_cal_prompts(None, return_meta=True)
    assert len(prompts_def) == 16
    assert prompts_def == list(DEFAULT_CAL_PROMPTS)
    assert meta_def["alpha_general"] == pytest.approx(0.75)
    assert meta_def["anchors_injected"] == 0
    assert meta_def["domain_divergence_eta"] == pytest.approx(0.0)
    assert meta_def["eta_exceeds_threshold"] is False
    assert not [w for w in rec if "domain divergence" in str(w.message).lower()]

    # 2. Narrow math-only JSON triggers >=20% general anchor injection and eta > 0.3049 warning
    math_only = [DEFAULT_CAL_PROMPTS[i % 4] for i in range(10)]
    p_math = tmp_path / "math_only.json"
    p_math.write_text(json.dumps(math_only), encoding="utf-8")

    with pytest.warns(UserWarning, match=r"eta=.*exceeds"):
        p_anchored, m_anchored = load_cal_prompts(p_math, return_meta=True)
    assert len(p_anchored) == 10
    assert m_anchored["raw_alpha_general"] == 0.0
    assert m_anchored["alpha_general"] >= 0.20
    assert m_anchored["anchors_injected"] == 2
    assert m_anchored["eta_exceeds_threshold"] is True

    # 3. Explicit opt-out keeps math-only prompts intact while still reporting eta > 0.3049
    with pytest.warns(UserWarning, match=r"eta=.*exceeds"):
        p_raw, m_raw = load_cal_prompts(p_math, allow_unanchored_calibration=True, return_meta=True)
    assert p_raw == math_only
    assert m_raw["anchors_injected"] == 0
    assert m_raw["alpha_general"] == 0.0
    assert m_raw["domain_divergence_eta"] == pytest.approx(0.75)
    assert m_raw["eta_exceeds_threshold"] is True

    # 4. Balanced 4-domain mix via enforce_general_anchor_mix directly stays silent
    with warnings.catch_warnings(record=True) as rec2:
        warnings.simplefilter("always")
        _, _, m_bal = enforce_general_anchor_mix(DEFAULT_CAL_PROMPTS)
    assert m_bal["eta_exceeds_threshold"] is False
    assert not rec2
