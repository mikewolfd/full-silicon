"""Trace-Normalized Balanced Multi-Domain Streaming Hessian Calibrator (`fs-u0nb`).

Pure Python stdlib + NumPy at import time (zero eager ``mlx`` import, zero network access,
and zero CVaR LP/saddle solver code — per W3-10A seam hygiene, per-layer KKT bit allocation
belongs in ``mixed_bit_calibrator.py``, not in Hessian accumulation):

  1. **`compute_qwer_token_weights`:** Anchored, clamped token-KL Hessian weights
     ``w_t = alpha_anc + (1 - alpha_anc) * clip(kl_t / med(kl), w_min, w_max)``
     (``alpha_anc >= 0.25``, ``w_max`` typically in ``[4, 8]``; QWER, arXiv:2612.01177v1)
     with an ``N_eff >= 2 * K`` Kish effective-sample-size guard that automatically falls
     back to uniform weights on collapse (Dead-End #50 & #124).
  2. **`StreamingDomainHessianAccumulator`:** Strict ``O(K^2)`` per-domain symmetric Gram
     accumulator (``H_m += (X_c * w_c[:, None]).T @ X_c``) in ``float32``/``float64`` that
     never materializes ``[N, K]`` on CPU or GPU. Evaluates and clears cache per chunk when
     fed lazy ``mx.array`` batches (lazy ``mlx.core`` import only on ``mx.array`` inputs),
     deduplicates ``shared_prefix_len`` tokens for ``B > 8`` batches (``fs-xzgh``), and
     tracks ``N_cal >= 2 * K``, ``N_eff``, dead channels (``H_ii <= 1e-12``), and RSS.
  3. **`mix_trace_normalized_hessians`:** Trace-normalizes each domain Hessian
     ``H_m_norm = H_m / mean(diag(H_m))`` so high-activation-RMS domains cannot silently
     hijack unweighted ``X^T X``, enforces the formally verified anti-lobotomy general-anchor
     floor ``alpha >= 0.20`` (``HeteroSafetyProofs.lean``), decouples dead channels safely,
     and applies ridge damping ``damp_ratio * mean(diag(H_mix)) * I`` (default ``0.20``).
  4. **`build_balanced_4domain_corpus`:** Deterministic, offline 4-domain (plus optional
     ``ocr_vlm``) corpus builder enforcing ``target_tokens = max(n_cal_tokens, 2 * K)`` and
     strictly disjoint ``cal_fit`` vs widened ``cal_score`` (``>= 32 x 256``) splits verified
     by exact normalized text + 13-gram word overlap checks.
  5. **`leave_one_domain_out_folds` & `split_half_hessian_folds`:** Zero-leak cross-validation
     helpers for damping/shrinkage validation.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
import math
import platform
import random
import resource
from typing import Any
import warnings

import numpy as np

from .decontaminate import iter_word_ngrams, normalize_text, word_tokens

DEFAULT_HMIX_DOMAINS: tuple[str, ...] = ("web", "code", "math", "json")
DEFAULT_GENERAL_DOMAINS: tuple[str, ...] = ("web", "c4", "general_prose")
DEFAULT_MIN_GENERAL_ANCHOR_WEIGHT: float = 0.20
DEFAULT_GPTQ_DAMP_RATIO: float = 0.20
DEFAULT_QWER_ALPHA_ANC: float = 0.25
DEFAULT_QWER_W_MIN: float = 0.25
DEFAULT_QWER_W_MAX: float = 8.0
DEFAULT_MIN_NEFF_RATIO: float = 2.0
DEFAULT_DEAD_CHANNEL_EPS: float = 1e-12
DEFAULT_CAL_SCORE_MIN_SEQS: int = 32
DEFAULT_CAL_SCORE_SEQ_LEN: int = 256
DEFAULT_MAX_RSS_BYTES: int = 12 * (1 << 30)

_TEXT_FIELD_CANDIDATES: tuple[str, ...] = ("text", "content", "prompt", "input", "problem")
_ACCUM_DTYPES: dict[str, np.dtype[Any]] = {
    "float32": np.dtype(np.float32),
    "float64": np.dtype(np.float64),
}


# ---------------------------------------------------------------------------
# Internal validation & telemetry helpers (zero eager MLX)
# ---------------------------------------------------------------------------


def _require_pos_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an int (not bool), got {type(value).__name__}")
    iv = int(value)
    if iv <= 0:
        raise ValueError(f"{name} must be > 0, got {iv}")
    return iv


def _require_nonneg_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an int (not bool), got {type(value).__name__}")
    iv = int(value)
    if iv < 0:
        raise ValueError(f"{name} must be >= 0, got {iv}")
    return iv


def _require_finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise TypeError(f"{name} must be a real number (not bool), got {type(value).__name__}")
    fv = float(value)
    if not math.isfinite(fv):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return fv


def _reject_bare_str(seq: Any, name: str) -> None:
    if isinstance(seq, (str, bytes, bytearray)):
        raise TypeError(f"{name} must be a sequence of strings, not a bare {type(seq).__name__}")


def _is_mlx_array(obj: Any) -> bool:
    return type(obj).__module__.startswith("mlx.")


def _read_process_rss_bytes() -> int:
    """Read current process physical footprint / RSS in bytes without importing MLX."""
    try:
        from .bench import get_unified_memory_footprint

        info = get_unified_memory_footprint()
        val = int(info.get("phys_footprint_bytes", info.get("rss_bytes", 0)))
        if val > 0:
            return val
    except (ImportError, OSError, RuntimeError, ValueError, TypeError, KeyError, AttributeError):
        pass
    ru_max = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return ru_max if platform.system() == "Darwin" else ru_max * 1024


def _kish_neff(sum_w: float, sum_w2: float) -> float:
    if sum_w <= 0.0 or sum_w2 <= 0.0 or not (math.isfinite(sum_w) and math.isfinite(sum_w2)):
        return 0.0
    return float((sum_w * sum_w) / sum_w2)


def _extract_leading_array(
    arr: Any,
    name: str,
    leading_shape: tuple[int, ...],
    dtype: Any,
) -> np.ndarray:
    out = np.asarray(arr, dtype=dtype)
    expected_n = int(math.prod(leading_shape))
    if out.shape == leading_shape:
        return out
    if len(leading_shape) == 2 and out.ndim == 1 and out.size == expected_n:
        return out.reshape(leading_shape)
    raise ValueError(
        f"{name} shape {out.shape} does not match leading batch shape {leading_shape}"
    )


def _chunk_to_numpy(chunk: Any, np_dtype: np.dtype[Any], *, is_mlx: bool) -> np.ndarray:
    if not is_mlx:
        return np.asarray(chunk, dtype=np_dtype)
    import mlx.core as mx

    sub = chunk
    if sub.dtype == mx.bfloat16:
        sub = sub.astype(mx.float32)  # guard: allow-fp32
    mx.eval(sub)  # guard: allow-eval
    arr = np.array(sub, dtype=np_dtype, copy=True)
    del sub
    mx.clear_cache()
    return arr


# ---------------------------------------------------------------------------
# 1. Anchored & Clamped QWER Token Weights
# ---------------------------------------------------------------------------


def compute_qwer_token_weights(
    kl_nats: Sequence[float] | np.ndarray,
    *,
    k_dim: int,
    alpha_anc: float = DEFAULT_QWER_ALPHA_ANC,
    w_max: float = DEFAULT_QWER_W_MAX,
    w_min: float = DEFAULT_QWER_W_MIN,
    min_neff_ratio: float = DEFAULT_MIN_NEFF_RATIO,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Compute anchored, clamped token-KL Hessian weights with ``N_eff >= 2 * K`` fallback.

    Formula (QWER, arXiv:2612.01177v1):
        ``w_t = alpha_anc + (1 - alpha_anc) * clip(kl_t / max(med(kl), 1e-12), w_min, w_max)``

    When ``med(kl) <= 1e-12`` or the resulting Kish effective sample size
    ``N_eff = (sum w)^2 / sum(w^2)`` drops below ``min_neff_ratio * k_dim``, returns
    uniform ``1.0`` weights with ``fallback_to_uniform=True`` (and emits a ``UserWarning``
    on ``N_eff`` collapse). Recommended ``w_max`` is in ``[4.0, 8.0]``.
    """
    k = _require_pos_int(k_dim, "k_dim")
    anc = _require_finite_float(alpha_anc, "alpha_anc")
    lo = _require_finite_float(w_min, "w_min")
    hi = _require_finite_float(w_max, "w_max")
    ratio_req = _require_finite_float(min_neff_ratio, "min_neff_ratio")

    if anc < DEFAULT_QWER_ALPHA_ANC or anc > 1.0:
        raise ValueError(
            f"alpha_anc must be in [{DEFAULT_QWER_ALPHA_ANC}, 1.0], got {anc!r}"
        )
    if lo <= 0.0 or hi <= lo:
        raise ValueError(f"Expected w_max > w_min > 0, got w_min={lo!r}, w_max={hi!r}")
    if ratio_req < 0.0:
        raise ValueError(f"min_neff_ratio must be >= 0, got {ratio_req!r}")

    kl = np.asarray(kl_nats, dtype=np.float64)
    if kl.ndim != 1 or kl.size == 0:
        raise ValueError(f"kl_nats must be a non-empty 1D array, got shape {kl.shape}")
    if not np.all(np.isfinite(kl)):
        raise ValueError("kl_nats must contain only finite values")
    if np.any(kl < 0.0):
        raise ValueError(f"kl_nats must be non-negative, got min={float(np.min(kl))!r}")

    n_tok = int(kl.size)
    min_req = float(ratio_req * k)
    med = float(np.median(kl))

    if med <= 1e-12:
        w = np.ones(n_tok, dtype=np.float64)
        n_eff = float(n_tok)
        return w, {
            "n_tokens": n_tok,
            "k_dim": k,
            "median_kl": med,
            "alpha_anc": anc,
            "w_min": lo,
            "w_max": hi,
            "min_neff_ratio": ratio_req,
            "min_neff_required": min_req,
            "raw_n_eff": n_eff,
            "n_eff": n_eff,
            "meets_neff": bool(n_eff >= min_req),
            "fallback_to_uniform": True,
            "fallback_reason": "median_kl_near_zero",
            "min_weight": 1.0,
            "max_weight": 1.0,
            "mean_weight": 1.0,
        }

    clipped = np.clip(kl / max(med, 1e-12), lo, hi)
    w = np.ascontiguousarray(anc + (1.0 - anc) * clipped, dtype=np.float64)
    sum_w = float(np.sum(w, dtype=np.float64))
    sum_w2 = float(np.sum(w * w, dtype=np.float64))
    raw_n_eff = _kish_neff(sum_w, sum_w2)

    fallback = False
    reason: str | None = None
    n_eff = raw_n_eff
    if raw_n_eff < min_req:
        fallback = True
        reason = "neff_below_threshold"
        warnings.warn(
            f"QWER token weights collapsed N_eff={raw_n_eff:.1f} < {ratio_req:.2f}*K={min_req:.1f} "
            f"(N={n_tok}, K={k}, w_max={hi}); falling back to uniform weights "
            "(Dead-End #50 & #124).",
            UserWarning,
            stacklevel=2,
        )
        w = np.ones(n_tok, dtype=np.float64)
        n_eff = float(n_tok)

    return w, {
        "n_tokens": n_tok,
        "k_dim": k,
        "median_kl": med,
        "alpha_anc": anc,
        "w_min": lo,
        "w_max": hi,
        "min_neff_ratio": ratio_req,
        "min_neff_required": min_req,
        "raw_n_eff": raw_n_eff,
        "n_eff": n_eff,
        "meets_neff": bool(n_eff >= min_req),
        "fallback_to_uniform": fallback,
        "fallback_reason": reason,
        "min_weight": float(np.min(w)),
        "max_weight": float(np.max(w)),
        "mean_weight": float(np.mean(w)),
    }


# ---------------------------------------------------------------------------
# 2. Strict O(K^2) Streaming Per-Domain Hessian Accumulator
# ---------------------------------------------------------------------------


class StreamingDomainHessianAccumulator:
    """Strict ``O(K^2)`` per-domain streaming Gram accumulator (``H_m += X_m^T W_m X_m``).

    Never materializes a full ``[N, K]`` activation tensor. Accepts 2D ``(N, K)`` or 3D
    ``(B, T, K)`` NumPy arrays or lazy ``mx.array`` batches (chunk-evaluating and calling
    ``mx.clear_cache()`` per chunk without importing ``mlx`` at module import time).
    """

    def __init__(
        self,
        k_dim: int,
        domains: Sequence[str] = DEFAULT_HMIX_DOMAINS,
        *,
        accum_dtype: str = "float64",
        chunk_size: int = 256,
        max_rss_bytes: int = DEFAULT_MAX_RSS_BYTES,
    ) -> None:
        self.k_dim = _require_pos_int(k_dim, "k_dim")
        _reject_bare_str(domains, "domains")
        dom_list: list[str] = []
        seen: set[str] = set()
        for raw_d in domains:
            if not isinstance(raw_d, str) or not raw_d.strip():
                raise ValueError(f"Domain names must be non-empty strings, got {raw_d!r}")
            if raw_d in seen:
                raise ValueError(f"Duplicate domain name {raw_d!r}")
            seen.add(raw_d)
            dom_list.append(raw_d)
        if not dom_list:
            raise ValueError("domains must be non-empty")
        self.domains: tuple[str, ...] = tuple(dom_list)

        dt_key = str(accum_dtype).strip().lower()
        if dt_key not in _ACCUM_DTYPES:
            raise ValueError(
                f"accum_dtype must be one of {sorted(_ACCUM_DTYPES)}, got {accum_dtype!r}"
            )
        self.accum_dtype: str = dt_key
        self.np_dtype: np.dtype[Any] = _ACCUM_DTYPES[dt_key]
        self.chunk_size: int = _require_pos_int(chunk_size, "chunk_size")
        self.max_rss_bytes: int = _require_pos_int(max_rss_bytes, "max_rss_bytes")

        self._grams: dict[str, np.ndarray] = {
            d: np.zeros((self.k_dim, self.k_dim), dtype=self.np_dtype) for d in self.domains
        }
        self._n_tokens: dict[str, int] = {d: 0 for d in self.domains}
        self._sum_w: dict[str, float] = {d: 0.0 for d in self.domains}
        self._sum_w2: dict[str, float] = {d: 0.0 for d in self.domains}
        self._weighted_used: dict[str, bool] = {d: False for d in self.domains}

    def _require_domain(self, domain: str) -> str:
        if domain not in self._grams:
            raise ValueError(f"Unknown domain {domain!r}; expected one of {list(self.domains)}")
        return domain

    def _accumulate_slice(
        self,
        domain: str,
        raw_chunk: Any,
        mask_chunk: np.ndarray | None,
        weight_chunk: np.ndarray | None,
        *,
        is_mlx: bool,
    ) -> int:
        wc = weight_chunk
        if mask_chunk is not None:
            if not np.any(mask_chunk):
                return 0
            if wc is not None:
                wc = wc[mask_chunk]
        if wc is not None:
            if not np.all(np.isfinite(wc)):
                raise ValueError("token_weights must contain only finite values")
            if np.any(wc < 0.0):
                raise ValueError(
                    f"token_weights must be non-negative, got min={float(np.min(wc))!r}"
                )

        xc = _chunk_to_numpy(raw_chunk, self.np_dtype, is_mlx=is_mlx)
        if mask_chunk is not None:
            xc = xc[mask_chunk]
        m = int(xc.shape[0])
        if m == 0:
            return 0
        if not np.all(np.isfinite(xc)):
            raise ValueError(f"Non-finite activation detected while updating domain {domain!r}")

        gram = self._grams[domain]
        if wc is None:
            gram += xc.T @ xc
            self._sum_w[domain] += float(m)
            self._sum_w2[domain] += float(m)
        else:
            wc_f64 = np.asarray(wc, dtype=np.float64)
            sw = float(np.sum(wc_f64, dtype=np.float64))
            sw2 = float(np.sum(wc_f64 * wc_f64, dtype=np.float64))
            if sw > 0.0:
                wc_d = wc_f64.astype(self.np_dtype, copy=False)
                gram += (xc * wc_d[:, None]).T @ xc
            self._sum_w[domain] += sw
            self._sum_w2[domain] += sw2
            self._weighted_used[domain] = True
        self._n_tokens[domain] += m
        return m

    def update(
        self,
        domain: str,
        x_batch: Any,
        *,
        token_weights: np.ndarray | None = None,
        keep_mask: np.ndarray | None = None,
        shared_prefix_len: int = 0,
    ) -> int:
        """Stream a 2D ``(N, K)`` or 3D ``(B, T, K)`` batch into ``domain``'s Gram matrix.

        Shared-prefix deduplication (``fs-xzgh``):
          - For 2D ``(N, K)`` inputs, skips the first ``shared_prefix_len`` rows
            (``x_batch[pfx:]``) representing a repeated prefix already seen earlier.
          - For 3D ``(B, T, K)`` inputs, keeps sequence ``b = 0`` intact and skips the
            leading ``shared_prefix_len`` duplicate tokens on sequences ``b >= 1``.

        Returns the number of kept tokens accumulated in this call.
        """
        dom = self._require_domain(domain)
        pfx = _require_nonneg_int(shared_prefix_len, "shared_prefix_len")

        is_mlx = _is_mlx_array(x_batch)
        if not is_mlx and not hasattr(x_batch, "shape"):
            x_batch = np.asarray(x_batch)
        shape = tuple(int(d) for d in x_batch.shape)
        if len(shape) not in (2, 3):
            raise ValueError(f"x_batch must be 2D (N, K) or 3D (B, T, K), got shape {shape}")
        if shape[-1] != self.k_dim:
            raise ValueError(f"x_batch trailing dim {shape[-1]} != k_dim {self.k_dim}")

        leading = shape[:-1]
        mask_arr = (
            _extract_leading_array(keep_mask, "keep_mask", leading, np.bool_)
            if keep_mask is not None
            else None
        )
        w_arr = (
            _extract_leading_array(token_weights, "token_weights", leading, np.float64)
            if token_weights is not None
            else None
        )

        added = 0
        if len(shape) == 2:
            n_rows = shape[0]
            start_row = min(pfx, n_rows)
            for i0 in range(start_row, n_rows, self.chunk_size):
                i1 = min(i0 + self.chunk_size, n_rows)
                mc = mask_arr[i0:i1] if mask_arr is not None else None
                wc = w_arr[i0:i1] if w_arr is not None else None
                added += self._accumulate_slice(dom, x_batch[i0:i1], mc, wc, is_mlx=is_mlx)
        else:
            b_sz, t_len, _ = shape
            for b in range(b_sz):
                t_start = min(pfx, t_len) if (b >= 1 and pfx > 0) else 0
                for t0 in range(t_start, t_len, self.chunk_size):
                    t1 = min(t0 + self.chunk_size, t_len)
                    mc = mask_arr[b, t0:t1] if mask_arr is not None else None
                    wc = w_arr[b, t0:t1] if w_arr is not None else None
                    added += self._accumulate_slice(
                        dom, x_batch[b, t0:t1, :], mc, wc, is_mlx=is_mlx
                    )
        return added

    def hessian(self, domain: str, *, normalized: bool = False) -> np.ndarray:
        """Return symmetrized Gram matrix for ``domain`` (optionally trace-normalized).

        Raises ``ValueError`` when the domain has zero accumulated tokens (or zero weight
        sum), or when ``normalized=True`` and ``trace(H) <= 1e-12``.
        """
        dom = self._require_domain(domain)
        n_tok = self._n_tokens[dom]
        sw = self._sum_w[dom]
        if n_tok == 0 or sw <= 0.0:
            raise ValueError(f"Domain {dom!r} has zero accumulated tokens/weight (n={n_tok})")

        min_req = 2 * self.k_dim
        n_eff = _kish_neff(sw, self._sum_w2[dom])
        if n_tok < min_req:
            warnings.warn(
                f"Domain {dom!r} Hessian is under-sampled: N_cal={n_tok} < 2*K={min_req} "
                f"(K={self.k_dim}); collect >= {min_req} tokens for full-rank conditioning.",
                UserWarning,
                stacklevel=2,
            )
        elif n_eff < float(min_req):
            warnings.warn(
                f"Domain {dom!r} weighted Hessian N_eff={n_eff:.1f} < 2*K={min_req} "
                f"(N_cal={n_tok}, K={self.k_dim}); use compute_qwer_token_weights to clamp "
                "or fall back to uniform weights.",
                UserWarning,
                stacklevel=2,
            )

        g = self._grams[dom]
        h = g.copy()
        h += g.T
        h *= 0.5
        if not normalized:
            return h

        diag = np.diag(h)
        tr = float(np.sum(np.where(diag > DEFAULT_DEAD_CHANNEL_EPS, diag, 0.0), dtype=np.float64))
        mean_diag = tr / float(self.k_dim)
        if (not math.isfinite(mean_diag)) or tr <= DEFAULT_DEAD_CHANNEL_EPS or mean_diag <= 0.0:
            raise ValueError(
                f"Cannot trace-normalize domain {dom!r}: non-positive/dead trace ({tr!r})"
            )
        if h.dtype == np.float64:
            h /= mean_diag
            return h
        h_f64 = h.astype(np.float64)
        h_f64 /= mean_diag
        return h_f64.astype(self.np_dtype, copy=False)

    def domain_stats(self, domain: str) -> dict[str, Any]:
        """Return token-count, ``N_eff``, trace, and dead-channel stats for one domain."""
        dom = self._require_domain(domain)
        n_tok = self._n_tokens[dom]
        sw = self._sum_w[dom]
        sw2 = self._sum_w2[dom]
        n_eff = _kish_neff(sw, sw2)
        diag = np.diag(self._grams[dom])
        tr = float(np.sum(diag, dtype=np.float64))
        mean_diag = tr / float(self.k_dim)
        n_dead = int(np.count_nonzero(diag <= DEFAULT_DEAD_CHANNEL_EPS))
        min_req = 2 * self.k_dim
        return {
            "n_tokens": n_tok,
            "sum_w": sw,
            "sum_w2": sw2,
            "n_eff": n_eff,
            "trace": tr,
            "mean_diag": mean_diag,
            "n_dead_channels": n_dead,
            "meets_2k": bool(n_tok >= min_req),
            "meets_neff_2k": bool(n_eff >= float(min_req)),
            "weighted_used": self._weighted_used[dom],
        }

    def check_sample_size(self, *, warn: bool = True, per_domain: bool = False) -> dict[str, Any]:
        """Check ``N_cal >= 2 * K`` and ``N_eff >= 2 * K`` and optionally emit ``UserWarning``."""
        min_req = 2 * self.k_dim
        per_dom = {d: self.domain_stats(d) for d in self.domains}
        total_tok = sum(s["n_tokens"] for s in per_dom.values())
        tot_sw = sum(s["sum_w"] for s in per_dom.values())
        tot_sw2 = sum(s["sum_w2"] for s in per_dom.values())
        total_neff = _kish_neff(tot_sw, tot_sw2)
        issues: list[str] = []
        if total_tok < min_req:
            issues.append(f"total N_cal={total_tok} < 2*K={min_req}")
        elif total_neff < float(min_req):
            issues.append(f"total N_eff={total_neff:.1f} < 2*K={min_req}")
        if per_domain:
            for d, st in per_dom.items():
                if not st["meets_2k"]:
                    issues.append(f"domain {d!r} N_cal={st['n_tokens']} < 2*K={min_req}")
                elif not st["meets_neff_2k"]:
                    issues.append(f"domain {d!r} N_eff={st['n_eff']:.1f} < 2*K={min_req}")
        if warn and issues:
            warnings.warn(
                "Hessian calibration under-sampled: " + "; ".join(issues),
                UserWarning,
                stacklevel=2,
            )
        return {
            "ok": len(issues) == 0,
            "min_required": min_req,
            "total_tokens": total_tok,
            "total_n_eff": total_neff,
            "issues": issues,
        }

    def summary(self) -> dict[str, Any]:
        """Return per-domain and aggregate diagnostics including RSS guard status."""
        per_dom = {d: self.domain_stats(d) for d in self.domains}
        total_tok = sum(s["n_tokens"] for s in per_dom.values())
        tot_sw = sum(s["sum_w"] for s in per_dom.values())
        tot_sw2 = sum(s["sum_w2"] for s in per_dom.values())
        total_neff = _kish_neff(tot_sw, tot_sw2)
        buffer_bytes = sum(int(g.nbytes) for g in self._grams.values())
        rss_bytes = _read_process_rss_bytes()
        min_req = 2 * self.k_dim
        return {
            "k_dim": self.k_dim,
            "accum_dtype": self.accum_dtype,
            "chunk_size": self.chunk_size,
            "domains": per_dom,
            "total_tokens": total_tok,
            "total_n_eff": total_neff,
            "total_meets_2k": bool(total_tok >= min_req),
            "total_meets_neff_2k": bool(total_neff >= float(min_req)),
            "buffer_bytes": buffer_bytes,
            "rss_bytes": rss_bytes,
            "max_rss_bytes": self.max_rss_bytes,
            "within_rss_guard": bool(rss_bytes <= self.max_rss_bytes),
        }


# ---------------------------------------------------------------------------
# 3. Trace-Normalized Convex Mixing + Anti-Lobotomy Anchor Guard
# ---------------------------------------------------------------------------


def mix_trace_normalized_hessians(
    domain_hessians: Mapping[str, np.ndarray],
    domain_weights: Mapping[str, float] | None = None,
    *,
    general_domains: Sequence[str] = DEFAULT_GENERAL_DOMAINS,
    min_general_anchor_weight: float = DEFAULT_MIN_GENERAL_ANCHOR_WEIGHT,
    allow_unanchored_ablation: bool = False,
    damp_ratio: float = DEFAULT_GPTQ_DAMP_RATIO,
    rescale_to_global_mean_diag: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Mix per-domain Hessians after trace normalization with anti-lobotomy anchor guard.

    Each positive-weight domain Hessian is normalized as
    ``H_m_norm = H_m / mean(diag(H_m))``, combined via ``H_mix = sum_m w_m * H_m_norm``,
    optionally rescaled by the weighted global ``mean_diag = sum_m w_m * mean(diag(H_m))``,
    cleaned on dead channels (``H_ii <= 1e-12``), and ridge-damped by
    ``damp_ratio * mean(diag(H_mix)) * I`` when ``damp_ratio > 0``.

    Enforces ``sum_{d in general_domains} w_d >= min_general_anchor_weight`` (default
    ``0.20``, formally verified in ``HeteroSafetyProofs.lean``) unless
    ``allow_unanchored_ablation=True`` is explicitly passed.
    """
    if not isinstance(domain_hessians, Mapping) or len(domain_hessians) == 0:
        raise ValueError("domain_hessians must be a non-empty mapping")
    _reject_bare_str(general_domains, "general_domains")
    min_anchor = _require_finite_float(min_general_anchor_weight, "min_general_anchor_weight")
    if min_anchor < 0.0 or min_anchor > 1.0:
        raise ValueError(f"min_general_anchor_weight must be in [0.0, 1.0], got {min_anchor!r}")
    damp = _require_finite_float(damp_ratio, "damp_ratio")
    if damp < 0.0:
        raise ValueError(f"damp_ratio must be >= 0.0, got {damp!r}")

    dom_keys = list(domain_hessians.keys())
    if domain_weights is None:
        raw_w = {d: 1.0 for d in dom_keys}
    else:
        unknown = sorted(set(domain_weights.keys()) - set(dom_keys))
        if unknown:
            raise ValueError(f"domain_weights contains unknown domains: {unknown}")
        raw_w = {}
        for d in dom_keys:
            if d in domain_weights:
                wv = _require_finite_float(domain_weights[d], f"domain_weights[{d!r}]")
                if wv < 0.0:
                    raise ValueError(f"domain_weights[{d!r}] must be non-negative, got {wv!r}")
                raw_w[d] = wv
            else:
                raw_w[d] = 0.0
    max_w = float(max(raw_w.values()))
    if max_w <= 0.0:
        raise ValueError("domain_weights must have positive total weight")
    scaled_w = {d: raw_w[d] / max_w for d in dom_keys}
    total_w = float(sum(scaled_w.values()))
    w_norm = {d: scaled_w[d] / total_w for d in dom_keys}

    gen_set = {str(g).strip().lower() for g in general_domains if str(g).strip()}
    matched_gen = sorted(d for d in dom_keys if str(d).strip().lower() in gen_set)
    general_weight = float(sum(w_norm[d] for d in matched_gen))
    if general_weight < (min_anchor - 1e-12) and not allow_unanchored_ablation:
        raise ValueError(
            f"Anti-lobotomy anchor guard failed (HeteroSafetyProofs.lean): "
            f"general-domain weight {general_weight:.6f} < min_general_anchor_weight "
            f"{min_anchor:.6f} (general_domains={sorted(gen_set)}, weights={w_norm}). "
            "Include >= 20% general anchor domain or pass allow_unanchored_ablation=True "
            "strictly for ablation runs."
        )

    k_dim: int | None = None
    h_mix: np.ndarray | None = None
    all_dead: np.ndarray | None = None
    domain_mean_diag: dict[str, float] = {}
    domain_trace: dict[str, float] = {}
    domain_dead: dict[str, int] = {}

    for d in dom_keys:
        arr = np.asarray(domain_hessians[d], dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] != arr.shape[1] or arr.shape[0] == 0:
            raise ValueError(f"Domain {d!r} Hessian must be non-empty square 2D, got {arr.shape}")
        if k_dim is None:
            k_dim = int(arr.shape[0])
            h_mix = np.zeros((k_dim, k_dim), dtype=np.float64)
            all_dead = np.ones(k_dim, dtype=np.bool_)
        elif arr.shape[0] != k_dim:
            raise ValueError(
                f"Domain {d!r} Hessian shape {arr.shape} mismatches expected ({k_dim}, {k_dim})"
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Domain {d!r} Hessian contains non-finite values")

        h_sym = arr.copy()
        h_sym += arr.T
        h_sym *= 0.5
        diag = np.diag(h_sym)
        max_abs_diag = float(np.max(np.abs(diag)))
        min_diag = float(np.min(diag))
        if min_diag < -1e-6 * max(1.0, max_abs_diag):
            raise ValueError(
                f"Domain {d!r} Hessian has negative diagonal {min_diag!r} (not PSD)"
            )

        dead_m = diag <= DEFAULT_DEAD_CHANNEL_EPS
        n_dead_m = int(np.count_nonzero(dead_m))
        # Decouple dead channels before trace-normalizing so low-scale domains cannot
        # amplify noisy sub-threshold off-diagonals into an indefinite mixture.
        if n_dead_m > 0:
            h_sym[dead_m, :] = 0.0
            h_sym[:, dead_m] = 0.0
        tr_m = float(np.sum(np.diag(h_sym), dtype=np.float64))
        md_m = tr_m / float(k_dim)
        domain_trace[d] = tr_m
        domain_mean_diag[d] = md_m
        domain_dead[d] = n_dead_m

        if w_norm[d] > 0.0:
            if tr_m <= DEFAULT_DEAD_CHANNEL_EPS or md_m <= 0.0:
                raise ValueError(
                    f"Domain {d!r} has zero/dead trace ({tr_m!r}) with positive weight {w_norm[d]:.4f}"
                )
            assert h_mix is not None and all_dead is not None
            all_dead &= dead_m
            h_sym *= w_norm[d] / md_m
            h_mix += h_sym

    assert k_dim is not None and h_mix is not None and all_dead is not None
    h_mix_sym = h_mix.copy()
    h_mix_sym += h_mix.T
    h_mix_sym *= 0.5
    h_mix = h_mix_sym

    # Evaluate combined dead mask on the unit-mean-diag mixture (plus channels dead in every
    # positive-weight domain) BEFORE rescaling by global_mean_diag so doubly-dead channels
    # cannot be resurrected and small-scale alive disjoint channels are never wiped.
    dead_mask = (np.diag(h_mix) <= DEFAULT_DEAD_CHANNEL_EPS) | all_dead
    n_dead = int(np.count_nonzero(dead_mask))
    dead_indices = [int(i) for i in np.flatnonzero(dead_mask)]
    if n_dead > 0:
        h_mix[dead_mask, :] = 0.0
        h_mix[:, dead_mask] = 0.0

    global_mean_diag = float(sum(w_norm[d] * domain_mean_diag[d] for d in dom_keys))
    if rescale_to_global_mean_diag:
        h_mix *= global_mean_diag

    pre_damp_mean_diag = float(np.mean(np.diag(h_mix), dtype=np.float64))
    if (not math.isfinite(pre_damp_mean_diag)) or pre_damp_mean_diag <= 0.0:
        raise ValueError(
            f"Mixed Hessian has non-positive/non-finite mean diagonal ({pre_damp_mean_diag!r}) "
            "after dead-channel decoupling"
        )
    ridge_lambda = float(damp * pre_damp_mean_diag) if damp > 0.0 else 0.0
    if ridge_lambda > 0.0:
        idx = np.arange(k_dim)
        h_mix[idx, idx] += ridge_lambda
    post_damp_mean_diag = float(np.mean(np.diag(h_mix), dtype=np.float64))

    return np.ascontiguousarray(h_mix, dtype=np.float64), {
        "k_dim": k_dim,
        "domain_weights": w_norm,
        "domain_mean_diag": domain_mean_diag,
        "domain_trace": domain_trace,
        "domain_dead_channels": domain_dead,
        "general_anchor_weight": general_weight,
        "min_general_anchor_weight": min_anchor,
        "allow_unanchored_ablation": bool(allow_unanchored_ablation),
        "general_domains_matched": matched_gen,
        "rescale_to_global_mean_diag": bool(rescale_to_global_mean_diag),
        "global_mean_diag": global_mean_diag,
        "pre_damp_mean_diag": pre_damp_mean_diag,
        "damp_ratio": damp,
        "ridge_lambda": ridge_lambda,
        "n_dead_channels": n_dead,
        "dead_channel_indices": dead_indices,
        "post_damp_mean_diag": post_damp_mean_diag,
    }


# ---------------------------------------------------------------------------
# 4. Deterministic Offline Balanced 4-Domain Corpus Builder
# ---------------------------------------------------------------------------


def _unpack_corpus_item(
    domain: str,
    idx: int,
    raw: str | Mapping[str, Any],
) -> tuple[str, str, int | None, dict[str, Any]]:
    if isinstance(raw, str):
        return f"{domain}_{idx:06d}", raw, None, {}
    if not isinstance(raw, Mapping):
        raise TypeError(
            f"Corpus item in domain {domain!r} must be str or Mapping, got {type(raw).__name__}"
        )
    text_val: str | None = None
    for fld in _TEXT_FIELD_CANDIDATES:
        cand = raw.get(fld)
        if isinstance(cand, str):
            text_val = cand
            break
    if text_val is None:
        raise ValueError(
            f"Corpus mapping item {idx} in domain {domain!r} missing text field "
            f"(checked {_TEXT_FIELD_CANDIDATES})"
        )
    item_id = str(raw.get("id") or raw.get("item_id") or f"{domain}_{idx:06d}")
    tok_override: int | None = None
    for tf in ("token_count", "n_tokens"):
        if tf in raw and raw[tf] is not None:
            tok_override = _require_nonneg_int(raw[tf], f"{domain}[{idx}].{tf}")
            break
    extra = {
        str(k): v
        for k, v in raw.items()
        if k not in (*_TEXT_FIELD_CANDIDATES, "id", "item_id", "token_count", "n_tokens")
    }
    return item_id, text_val, tok_override, extra


def _has_ngram_overlap(
    grams: tuple[tuple[str, ...], ...],
    seen: set[tuple[str, ...]],
) -> bool:
    for g in grams:
        if g in seen:
            return True
    return False


def build_balanced_4domain_corpus(
    sources: Mapping[str, Sequence[str | Mapping[str, Any]]],
    *,
    n_cal_tokens: int = 8192,
    k_dim: int | None = None,
    cal_score_seqs: int = DEFAULT_CAL_SCORE_MIN_SEQS,
    cal_score_seq_len: int = DEFAULT_CAL_SCORE_SEQ_LEN,
    seed: int = 42,
    include_optional_domains: Sequence[str] = ("ocr_vlm",),
    dedup_ngram: int = 13,
) -> dict[str, Any]:
    """Deterministically build balanced, strictly disjoint ``cal_fit`` and ``cal_score`` splits.

    Zero-network, offline builder over caller-supplied local sequences for the 4 core domains
    (``web`` — or ``c4`` alias when ``web`` is absent — plus ``code``, ``math``, ``json``) and
    any non-empty optional domain listed in ``include_optional_domains`` (e.g. ``ocr_vlm``).

    Enforces ``target_tokens = max(n_cal_tokens, 2 * k_dim)`` when ``k_dim`` is supplied, and
    verifies zero exact-normalized and zero ``dedup_ngram``-word overlaps between ``cal_fit``
    and ``cal_score``.
    """
    if not isinstance(sources, Mapping):
        raise TypeError(f"sources must be a Mapping, got {type(sources).__name__}")
    base_target = _require_pos_int(n_cal_tokens, "n_cal_tokens")
    k_val = _require_pos_int(k_dim, "k_dim") if k_dim is not None else None
    score_target = _require_nonneg_int(cal_score_seqs, "cal_score_seqs")
    score_seq_len = _require_pos_int(cal_score_seq_len, "cal_score_seq_len")
    seed_val = int(seed)
    ngram_n = _require_pos_int(dedup_ngram, "dedup_ngram")
    _reject_bare_str(include_optional_domains, "include_optional_domains")

    active_domains: list[str] = []
    missing_core: list[str] = []
    for req in DEFAULT_HMIX_DOMAINS:
        if req in sources:
            active_domains.append(req)
        elif req == "web" and "c4" in sources:
            active_domains.append("c4")
        else:
            missing_core.append(req)
    if missing_core:
        raise ValueError(
            f"sources missing required core domains: {missing_core} "
            f"(provided: {sorted(sources.keys())})"
        )
    for opt in include_optional_domains:
        opt_s = str(opt)
        if opt_s in sources and opt_s not in active_domains:
            _reject_bare_str(sources[opt_s], f"sources[{opt_s!r}]")
            if len(sources[opt_s]) > 0:
                active_domains.append(opt_s)

    target_tokens = max(base_target, 2 * k_val) if k_val is not None else base_target
    rng = random.Random(seed_val)

    # Prepare normalized, deterministically shuffled candidate pools per domain.
    pools: dict[str, list[dict[str, Any]]] = {}
    dropped_empty = 0
    for dom in active_domains:
        raw_seq = sources[dom]
        _reject_bare_str(raw_seq, f"sources[{dom!r}]")
        entries: list[dict[str, Any]] = []
        for idx, raw_item in enumerate(raw_seq):
            item_id, text, tok_override, extra = _unpack_corpus_item(dom, idx, raw_item)
            norm = normalize_text(text)
            if not norm:
                dropped_empty += 1
                continue
            wtoks = word_tokens(text)
            est_toks = tok_override if tok_override is not None else (
                len(wtoks) if wtoks else max(1, len(text.split()))
            )
            if est_toks <= 0:
                dropped_empty += 1
                continue
            grams = tuple(iter_word_ngrams(wtoks, ngram_n))
            entries.append(
                {
                    "id": item_id,
                    "domain": dom,
                    "text": text,
                    "norm": norm,
                    "est_tokens": int(est_toks),
                    "grams": grams,
                    "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                    "extra": extra,
                }
            )
        rng.shuffle(entries)
        pools[dom] = entries

    # Reserve cal_score first (preferring entries with est_tokens >= score_seq_len), balanced.
    cal_score_internal: list[dict[str, Any]] = []
    score_exact: set[str] = set()
    score_ngrams: set[tuple[str, ...]] = set()
    score_used_ids: dict[str, set[int]] = {d: set() for d in active_domains}
    dropped_dup_score = 0

    def _public_record(rec: dict[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": rec["id"],
            "domain": rec["domain"],
            "text": rec["text"],
            "est_tokens": rec["est_tokens"],
            "sha256": rec["sha256"],
        }
        if rec["extra"]:
            out["metadata"] = dict(rec["extra"])
        return out

    if score_target > 0:
        ordered_indices: dict[str, list[int]] = {}
        for dom in active_domains:
            long_idx = [i for i, r in enumerate(pools[dom]) if r["est_tokens"] >= score_seq_len]
            short_idx = [i for i, r in enumerate(pools[dom]) if r["est_tokens"] < score_seq_len]
            ordered_indices[dom] = long_idx + short_idx

        cursors = {d: 0 for d in active_domains}
        progress = True
        while len(cal_score_internal) < score_target and progress:
            progress = False
            for dom in active_domains:
                if len(cal_score_internal) >= score_target:
                    break
                order = ordered_indices[dom]
                while cursors[dom] < len(order):
                    pos = order[cursors[dom]]
                    cursors[dom] += 1
                    rec = pools[dom][pos]
                    if rec["norm"] in score_exact or _has_ngram_overlap(rec["grams"], score_ngrams):
                        dropped_dup_score += 1
                        score_used_ids[dom].add(pos)
                        continue
                    score_exact.add(rec["norm"])
                    score_ngrams.update(rec["grams"])
                    score_used_ids[dom].add(pos)
                    cal_score_internal.append(rec)
                    progress = True
                    break

    # Fill cal_fit balanced round-robin across active domains, strictly disjoint from cal_score.
    per_domain_target = int(math.ceil(float(target_tokens) / float(len(active_domains))))
    fit_tokens_by_domain = {d: 0 for d in active_domains}
    fit_by_domain = {d: 0 for d in active_domains}
    cal_fit_internal: list[dict[str, Any]] = []
    fit_exact: set[str] = set()
    fit_ngrams: set[tuple[str, ...]] = set()
    fit_cursors = {d: 0 for d in active_domains}
    dropped_overlap_score = 0
    dropped_dup_fit = 0

    fit_progress = True
    while sum(fit_tokens_by_domain.values()) < target_tokens and fit_progress:
        fit_progress = False
        for dom in active_domains:
            if fit_tokens_by_domain[dom] >= per_domain_target:
                continue
            pool = pools[dom]
            used = score_used_ids[dom]
            while fit_cursors[dom] < len(pool):
                pos = fit_cursors[dom]
                fit_cursors[dom] += 1
                if pos in used:
                    continue
                rec = pool[pos]
                if rec["norm"] in score_exact or _has_ngram_overlap(rec["grams"], score_ngrams):
                    dropped_overlap_score += 1
                    continue
                if rec["norm"] in fit_exact or _has_ngram_overlap(rec["grams"], fit_ngrams):
                    dropped_dup_fit += 1
                    continue
                fit_exact.add(rec["norm"])
                fit_ngrams.update(rec["grams"])
                cal_fit_internal.append(rec)
                fit_by_domain[dom] += 1
                fit_tokens_by_domain[dom] += rec["est_tokens"]
                fit_progress = True
                break

    # Self-verify strict disjointness between cal_fit and cal_score (exact + n-gram).
    if (fit_exact & score_exact) or (fit_ngrams & score_ngrams):
        raise RuntimeError("Internal disjointness invariant violated between cal_fit and cal_score")

    cal_fit = [_public_record(r) for r in cal_fit_internal]
    cal_score = [_public_record(r) for r in cal_score_internal]
    fit_tokens = int(sum(fit_tokens_by_domain.values()))
    score_tokens = int(sum(r["est_tokens"] for r in cal_score_internal))
    min_score_toks = (
        int(min(r["est_tokens"] for r in cal_score_internal)) if cal_score_internal else 0
    )
    score_by_domain = {d: 0 for d in active_domains}
    for r in cal_score_internal:
        score_by_domain[r["domain"]] += 1

    meets_target = bool(fit_tokens >= target_tokens)
    if not meets_target:
        warnings.warn(
            f"Balanced 4-domain cal_fit collected {fit_tokens} est. tokens < target {target_tokens} "
            f"(per-domain={fit_tokens_by_domain}); supply additional deduplicated local texts.",
            UserWarning,
            stacklevel=2,
        )

    n_score_ge_widened = sum(
        1 for r in cal_score_internal if r["est_tokens"] >= DEFAULT_CAL_SCORE_SEQ_LEN
    )
    meets_widened = bool(
        len(cal_score) >= DEFAULT_CAL_SCORE_MIN_SEQS
        and score_seq_len >= DEFAULT_CAL_SCORE_SEQ_LEN
        and min_score_toks >= DEFAULT_CAL_SCORE_SEQ_LEN
    )
    return {
        "domains": list(active_domains),
        "seed": seed_val,
        "dedup_ngram": ngram_n,
        "k_dim": k_val,
        "target_tokens": int(target_tokens),
        "per_domain_target_tokens": per_domain_target,
        "requested_cal_score_seqs": score_target,
        "cal_score_seq_len": score_seq_len,
        "cal_fit": cal_fit,
        "cal_score": cal_score,
        "n_fit": len(cal_fit),
        "n_score_seqs": len(cal_score),
        "fit_tokens": fit_tokens,
        "score_tokens": score_tokens,
        "min_score_est_tokens": min_score_toks,
        "fit_by_domain": fit_by_domain,
        "fit_tokens_by_domain": fit_tokens_by_domain,
        "score_by_domain": score_by_domain,
        "meets_target_tokens": meets_target,
        "meets_2k": bool(k_val is None or fit_tokens >= 2 * k_val),
        "meets_widened_cal_score": meets_widened,
        "n_score_seqs_meeting_widened_len": n_score_ge_widened,
        "score_meets_seq_len": bool(len(cal_score) > 0 and min_score_toks >= score_seq_len),
        "dropped": {
            "empty": dropped_empty,
            "duplicate_score": dropped_dup_score,
            "overlap_score": dropped_overlap_score,
            "duplicate_fit": dropped_dup_fit,
        },
        "disjoint_verified": True,
    }


# ---------------------------------------------------------------------------
# 5. Leave-One-Domain-Out & Split-Half Cross-Validation Folds
# ---------------------------------------------------------------------------


def leave_one_domain_out_folds(
    domain_hessians: Mapping[str, np.ndarray],
    **mix_kwargs: Any,
) -> dict[str, tuple[np.ndarray, dict[str, Any]]]:
    """Construct trace-normalized Hessian mixtures holding out one domain per fold.

    Forwards ``**mix_kwargs`` to :func:`mix_trace_normalized_hessians` (filtering
    ``domain_weights`` to the retained training domains when supplied). Note: if holding
    out a domain removes the sole general anchor domain, pass
    ``allow_unanchored_ablation=True`` explicitly.
    """
    if not isinstance(domain_hessians, Mapping) or len(domain_hessians) < 2:
        raise ValueError("leave_one_domain_out_folds requires at least 2 domains")

    raw_weights = mix_kwargs.get("domain_weights")
    if raw_weights is not None:
        if not isinstance(raw_weights, Mapping):
            raise TypeError(f"domain_weights must be a Mapping, got {type(raw_weights).__name__}")
        unknown_w = sorted(set(raw_weights.keys()) - set(domain_hessians.keys()))
        if unknown_w:
            raise ValueError(f"domain_weights contains unknown domains: {unknown_w}")
    base_kwargs = {k: v for k, v in mix_kwargs.items() if k != "domain_weights"}
    folds: dict[str, tuple[np.ndarray, dict[str, Any]]] = {}
    for held_out in domain_hessians:
        train_h = {d: h for d, h in domain_hessians.items() if d != held_out}
        fold_kw = dict(base_kwargs)
        if raw_weights is not None:
            fold_kw["domain_weights"] = {
                d: raw_weights[d] for d in train_h if d in raw_weights
            }
        try:
            h_mix, meta = mix_trace_normalized_hessians(train_h, **fold_kw)
        except ValueError as exc:
            raise ValueError(
                f"LODO fold holding out {held_out!r} failed: {exc}"
            ) from exc
        meta_out = dict(meta)
        meta_out["held_out_domain"] = held_out
        meta_out["train_domains"] = list(train_h.keys())
        folds[held_out] = (h_mix, meta_out)
    return folds


def split_half_hessian_folds(
    domain_batches: Mapping[str, Any],
    *,
    k_dim: int | None = None,
    seed: int = 42,
    token_weights: Mapping[str, np.ndarray] | None = None,
    accum_dtype: str = "float64",
    chunk_size: int = 256,
    max_rss_bytes: int = DEFAULT_MAX_RSS_BYTES,
    **mix_kwargs: Any,
) -> dict[str, Any]:
    """Deterministically partition each domain's rows/sequences into two disjoint halves.

    Splits along axis 0 (tokens for 2D ``(N, K)``; whole sequences for 3D ``(B, T, K)``)
    via ``keep_mask`` inside two :class:`StreamingDomainHessianAccumulator` instances so
    neither half copies the full ``[N, K]`` tensor, then mixes each half with
    :func:`mix_trace_normalized_hessians`.
    """
    if not isinstance(domain_batches, Mapping) or len(domain_batches) == 0:
        raise ValueError("domain_batches must be a non-empty mapping")

    domains = list(domain_batches.keys())
    if token_weights is not None:
        if not isinstance(token_weights, Mapping):
            raise TypeError(f"token_weights must be a Mapping, got {type(token_weights).__name__}")
        unknown_tw = sorted(set(token_weights.keys()) - set(domains))
        if unknown_tw:
            raise ValueError(f"token_weights contains unknown domains: {unknown_tw}")
    mix_dw = mix_kwargs.get("domain_weights")
    if mix_dw is not None:
        if not isinstance(mix_dw, Mapping):
            raise TypeError(f"domain_weights must be a Mapping, got {type(mix_dw).__name__}")
        unknown_dw = sorted(set(mix_dw.keys()) - set(domains))
        if unknown_dw:
            raise ValueError(f"domain_weights contains unknown domains: {unknown_dw}")
    inferred_k: int | None = _require_pos_int(k_dim, "k_dim") if k_dim is not None else None
    shapes: dict[str, tuple[int, ...]] = {}
    for d in domains:
        x = domain_batches[d]
        sh = tuple(int(v) for v in (x.shape if hasattr(x, "shape") else np.asarray(x).shape))
        if len(sh) not in (2, 3):
            raise ValueError(f"domain_batches[{d!r}] must be 2D or 3D, got shape {sh}")
        if sh[0] < 2:
            raise ValueError(
                f"domain_batches[{d!r}] needs at least 2 rows/sequences to split, got {sh[0]}"
            )
        if inferred_k is None:
            inferred_k = sh[-1]
        elif sh[-1] != inferred_k:
            raise ValueError(
                f"domain_batches[{d!r}] trailing dim {sh[-1]} != k_dim {inferred_k}"
            )
        shapes[d] = sh

    assert inferred_k is not None
    acc_a = StreamingDomainHessianAccumulator(
        inferred_k,
        domains,
        accum_dtype=accum_dtype,
        chunk_size=chunk_size,
        max_rss_bytes=max_rss_bytes,
    )
    acc_b = StreamingDomainHessianAccumulator(
        inferred_k,
        domains,
        accum_dtype=accum_dtype,
        chunk_size=chunk_size,
        max_rss_bytes=max_rss_bytes,
    )

    rng = np.random.default_rng(int(seed))
    split_counts: dict[str, dict[str, int]] = {}
    for d in domains:
        sh = shapes[d]
        n0 = sh[0]
        perm = rng.permutation(n0)
        mid = n0 // 2
        idx_a = perm[:mid]
        mask_a_1d = np.zeros(n0, dtype=np.bool_)
        mask_a_1d[idx_a] = True
        mask_b_1d = ~mask_a_1d

        if len(sh) == 2:
            mask_a = mask_a_1d
            mask_b = mask_b_1d
        else:
            mask_a = np.broadcast_to(mask_a_1d[:, None], (sh[0], sh[1])).copy()
            mask_b = np.broadcast_to(mask_b_1d[:, None], (sh[0], sh[1])).copy()

        tw = token_weights.get(d) if token_weights is not None else None
        na = acc_a.update(d, domain_batches[d], token_weights=tw, keep_mask=mask_a)
        nb = acc_b.update(d, domain_batches[d], token_weights=tw, keep_mask=mask_b)
        split_counts[d] = {"fold_a_tokens": na, "fold_b_tokens": nb, "total_units": n0}

    h_dom_a = {d: acc_a.hessian(d, normalized=False) for d in domains}
    h_dom_b = {d: acc_b.hessian(d, normalized=False) for d in domains}
    h_mix_a, meta_a = mix_trace_normalized_hessians(h_dom_a, **mix_kwargs)
    h_mix_b, meta_b = mix_trace_normalized_hessians(h_dom_b, **mix_kwargs)

    return {
        "seed": int(seed),
        "k_dim": inferred_k,
        "domains": domains,
        "split_counts": split_counts,
        "fold_a": {
            "hessian": h_mix_a,
            "domain_hessians": h_dom_a,
            "meta": meta_a,
            "summary": acc_a.summary(),
        },
        "fold_b": {
            "hessian": h_mix_b,
            "domain_hessians": h_dom_b,
            "meta": meta_b,
            "summary": acc_b.summary(),
        },
    }


__all__ = [
    "DEFAULT_CAL_SCORE_MIN_SEQS",
    "DEFAULT_CAL_SCORE_SEQ_LEN",
    "DEFAULT_DEAD_CHANNEL_EPS",
    "DEFAULT_GENERAL_DOMAINS",
    "DEFAULT_GPTQ_DAMP_RATIO",
    "DEFAULT_HMIX_DOMAINS",
    "DEFAULT_MAX_RSS_BYTES",
    "DEFAULT_MIN_GENERAL_ANCHOR_WEIGHT",
    "DEFAULT_MIN_NEFF_RATIO",
    "DEFAULT_QWER_ALPHA_ANC",
    "DEFAULT_QWER_W_MAX",
    "DEFAULT_QWER_W_MIN",
    "StreamingDomainHessianAccumulator",
    "build_balanced_4domain_corpus",
    "compute_qwer_token_weights",
    "leave_one_domain_out_folds",
    "mix_trace_normalized_hessians",
    "split_half_hessian_folds",
]
