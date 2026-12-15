import Init.Data.Rat

/-!
# Frozen Specification: BellowsKV Capacity & Decode-Compute Impossibility Theorem (+ xKV Separation) (`fs-bnu8`)

Pure-kernel Lean 4.36 specification (`Init.Data.Rat` only, zero Mathlib).
All proof obligations live in `BellowsKVProofs.lean`, audited against this
frozen specification via `audit_lean_proof.py --spec BellowsKVSpec.lean --run-lean --vacuity-check`.
-/

/-- Matched-bitwidth theoretical compression ratio of sharing one `H`-dim hidden state across `n` KV layers,
    where each layer stores `kappa ∈ {1, 2}` tensors of width `n_kv * d_head`.
    `bellowsRatio < 1` means BellowsKV strictly EXPANDS KV-cache RAM. -/
def bellowsRatio (n kappa n_kv d_head H : Nat) : Rat :=
  ((n * kappa * n_kv * d_head : Nat) : Rat) / (H : Rat)

/-- Per-layer single-query (`q = 1`) full SDPA FLOPs across `L` cached tokens (`Q·K^T` + `P·V` = `4 * L * n_q * d_head`). -/
def sdpaFlops (L n_q d_head : Nat) : Rat :=
  ((4 * L * n_q * d_head : Nat) : Rat)

/-- Per-layer single-query (`q = 1`) K-only attention-score FLOPs across `L` cached tokens (`Q·K^T` = `2 * L * n_q * d_head`). -/
def sdpaKeyOnlyFlops (L n_q d_head : Nat) : Rat :=
  ((2 * L * n_q * d_head : Nat) : Rat)

/-- Per-layer on-demand `W_K` (+ `W_V` when `kappa = 2`) hidden-to-KV expansion FLOPs across `L` cached tokens. -/
def expandFlops (L kappa H n_kv d_head : Nat) : Rat :=
  ((2 * L * kappa * H * n_kv * d_head : Nat) : Rat)

/-- Total compute time (seconds) spent on on-demand hidden expansion across `n` layers and `L` cached tokens
    on hardware with peak compute `P` (FLOP/s), where `D_kv = kappa * n_kv * d_head`. -/
def expandComputeTime (n L D_kv H : Nat) (P : Rat) : Rat :=
  ((2 * n * L * H * D_kv : Nat) : Rat) / P

/-- Total DRAM read time (seconds) for direct KV-cache decode across `n` layers and `L` cached tokens
    at `b_kv` bytes/element on hardware with bandwidth `B_mem` (bytes/s). -/
def kvMemTime (n L D_kv : Nat) (b_kv B_mem : Rat) : Rat :=
  (((n * L * D_kv : Nat) : Rat) * b_kv) / B_mem

/-- Fused on-demand expansion arithmetic intensity (FLOP/byte) reading shared hidden state `X` once across `n` layers
    (`L * H * b_x` bytes) plus `n` projection weights `W` (`n * H * D_kv * b_w` bytes) with zero KV DRAM write-back. -/
def bellowsFusedAI (n L D_kv H : Nat) (b_x b_w : Rat) : Rat :=
  ((2 * n * L * H * D_kv : Nat) : Rat) /
    ((((L * H : Nat) : Rat) * b_x) + (((n * H * D_kv : Nat) : Rat) * b_w))

/-- Asymptotic per-token storage compression ratio of a rank-`r` KV-space SVD latent (`xKV`) across `n` layers. -/
def xkvRatio (n kappa n_kv d_head r : Nat) : Rat :=
  ((n * kappa * n_kv * d_head : Nat) : Rat) / (r : Rat)

/-- Finite-context storage compression ratio of a rank-`r` KV-space SVD latent (`xKV`) including the basis matrix
    `r * (n * kappa * n_kv * d_head)` alongside `L * r` latent coordinates across `L` tokens. -/
def xkvFiniteRatio (L n kappa n_kv d_head r : Nat) : Rat :=
  ((L * n * kappa * n_kv * d_head : Nat) : Rat) /
    ((r * (L + n * kappa * n_kv * d_head) : Nat) : Rat)

/-- Single-pass reconstruction GEMM FLOPs (`2 * L * r * (n * kappa * n_kv * d_head)`) for `n` KV layers across
    `L` tokens from a rank-`r` SVD latent (omits SVD construction cost; applies to offline `.pfxd` reload or one online pass). -/
def xkvReloadFlops (L n kappa n_kv d_head r : Nat) : Rat :=
  ((2 * L * r * n * kappa * n_kv * d_head : Nat) : Rat)

/-- Offline `.pfxd` one-shot reload FLOPs amortized across `M` subsequent decode steps (applicable ONLY in the
    resting-disk regime where reconstructed KV is held uncompressed in live RAM during those `M` steps). -/
def xkvAmortizedReloadFlopsPerStep (L n kappa n_kv d_head r M : Nat) : Rat :=
  xkvReloadFlops L n kappa n_kv d_head r / (M : Rat)

/-! ### Target Theorem Signatures -/

/-- Theorem 1a: Exact Capacity Compression Ratio Equivalence. -/
theorem bellows_capacity_ratio_exact
    (n kappa n_kv d_head H : Nat) (hH : 0 < H) (rho : Rat) :
    bellowsRatio n kappa n_kv d_head H ≥ rho ↔
      ((n * kappa * n_kv * d_head : Nat) : Rat) ≥ rho * (H : Rat) := by
  sorry

/-- Theorem 1b: BellowsKV Strictly Expands RAM at `n = 2` on `k_eq_v = True` Gemma-4-26B-A4B and Gemma-4-31B Global Layers. -/
theorem bellows_expands_gemma4_26b_31b_n2 :
    bellowsRatio 2 1 2 512 2816 = 8 / 11 ∧
      bellowsRatio 2 1 2 512 2816 < 1 ∧
      bellowsRatio 2 1 4 512 5376 = 16 / 21 ∧
      bellowsRatio 2 1 4 512 5376 < 1 := by
  sorry

/-- Theorem 1c: Exact `n = 2` Capacity Ratios on GQA Models
    (Llama-3.1-8B breaks even at `1`; Qwen2.5-7B strictly expands at `4/7 < 1`; E2B `4/3` & E4B `8/5` fall below `9/5`). -/
theorem bellows_expands_gqa_n2 :
    bellowsRatio 2 2 8 128 4096 = 1 ∧
      bellowsRatio 2 2 4 128 3584 = 4 / 7 ∧
      bellowsRatio 2 2 4 128 3584 < 1 ∧
      bellowsRatio 2 2 1 512 1536 = 4 / 3 ∧
      bellowsRatio 2 2 2 512 2560 = 8 / 5 := by
  sorry

/-- Theorem 1d: Exact Minimum Layer Sharing Span `n_min` Required to Reach the `1.8x` (`9/5`) Compression Gate Across All 6 Models. -/
theorem bellows_min_span_for_1p8x :
    ((∀ n : Nat, n < 5 → bellowsRatio n 1 2 512 2816 < 9 / 5) ∧
      bellowsRatio 5 1 2 512 2816 = 20 / 11 ∧ bellowsRatio 5 1 2 512 2816 ≥ 9 / 5) ∧
    ((∀ n : Nat, n < 5 → bellowsRatio n 1 4 512 5376 < 9 / 5) ∧
      bellowsRatio 5 1 4 512 5376 = 40 / 21 ∧ bellowsRatio 5 1 4 512 5376 ≥ 9 / 5) ∧
    ((∀ n : Nat, n < 4 → bellowsRatio n 2 8 128 4096 < 9 / 5) ∧
      bellowsRatio 4 2 8 128 4096 = 2 ∧ bellowsRatio 4 2 8 128 4096 ≥ 9 / 5) ∧
    ((∀ n : Nat, n < 7 → bellowsRatio n 2 4 128 3584 < 9 / 5) ∧
      bellowsRatio 7 2 4 128 3584 = 2 ∧ bellowsRatio 7 2 4 128 3584 ≥ 9 / 5) ∧
    ((∀ n : Nat, n < 3 → bellowsRatio n 2 1 512 1536 < 9 / 5) ∧
      bellowsRatio 3 2 1 512 1536 = 2 ∧ bellowsRatio 3 2 1 512 1536 ≥ 9 / 5) ∧
    ((∀ n : Nat, n < 3 → bellowsRatio n 2 2 512 2560 < 9 / 5) ∧
      bellowsRatio 3 2 2 512 2560 = 12 / 5 ∧ bellowsRatio 3 2 2 512 2560 ≥ 9 / 5) := by
  sorry

/-- Theorem 2a: Exact PLE-Independent Single-Query (`q = 1`) Decode Compute-Blowup Identity (`d_head`, `L` Cancel).
    Conjunct 1 compares full `(W_K [+ W_V])` expansion against single-query `(Q·K^T + P·V)` SDPA;
    Conjunct 2 compares K-only (`W_K`, `kappa = 1`) expansion against single-query (`Q·K^T`) SDPA. -/
theorem bellows_mac_blowup_exact
    (L kappa H n_kv n_q d_head : Nat) (hL : 0 < L) (hd : 0 < d_head) (hnq : 0 < n_q) :
    expandFlops L kappa H n_kv d_head / sdpaFlops L n_q d_head =
      ((kappa * H * n_kv : Nat) : Rat) / ((2 * n_q : Nat) : Rat) ∧
    expandFlops L 1 H n_kv d_head / sdpaKeyOnlyFlops L n_q d_head =
      ((H * n_kv : Nat) : Rat) / (n_q : Rat) := by
  sorry

/-- Theorem 2b: Exact GQA-Form Compute-Blowup Identity (`kappa * H / (2 * G_gqa)` full, `H / G_gqa` K-only). -/
theorem bellows_mac_blowup_gqa
    (L kappa H n_kv G d_head : Nat)
    (hL : 0 < L) (hd : 0 < d_head) (hnkv : 0 < n_kv) (hG : 0 < G) :
    expandFlops L kappa H n_kv d_head / sdpaFlops L (G * n_kv) d_head =
      ((kappa * H : Nat) : Rat) / ((2 * G : Nat) : Rat) ∧
    expandFlops L 1 H n_kv d_head / sdpaKeyOnlyFlops L (G * n_kv) d_head =
      (H : Rat) / (G : Rat) := by
  sorry

/-- Theorem 2c: Exact Apples-to-Apples Operating-Point Decode MAC Blowups Across All 6 Production Architectures
    (full SDPA `W_K[+W_V] / (Q·K^T + P·V)` for all 6 models, plus true K-only `W_K / Q·K^T` for `k_eq_v = True` 26B/31B). -/
theorem bellows_mac_blowup_models (L : Nat) (hL : 0 < L) :
    expandFlops L 2 1536 1 512 / sdpaFlops L 8 512 = 192 ∧
      expandFlops L 2 2560 2 512 / sdpaFlops L 8 512 = 640 ∧
      expandFlops L 1 2816 2 512 / sdpaFlops L 16 512 = 176 ∧
      expandFlops L 1 5376 4 512 / sdpaFlops L 32 512 = 336 ∧
      expandFlops L 2 4096 8 128 / sdpaFlops L 32 128 = 1024 ∧
      expandFlops L 2 3584 4 128 / sdpaFlops L 28 128 = 512 ∧
      expandFlops L 1 2816 2 512 / sdpaKeyOnlyFlops L 16 512 = 352 ∧
      expandFlops L 1 5376 4 512 / sdpaKeyOnlyFlops L 32 512 = 672 := by
  sorry

/-- Theorem 2d: Exact Single-Query (`q = 1`) Compute-Wall vs KV-Bandwidth-Wall Slowdown (`n`/`L`/`D_kv` Cancel; independent-prompt `B`-invariant). -/
theorem bellows_compute_wall_exceeds_bw
    (n L D_kv H : Nat) (hn : 0 < n) (hL : 0 < L) (hD : 0 < D_kv)
    (b_kv P B_mem : Rat) (hb : 0 < b_kv) (hP : 0 < P) (hB : 0 < B_mem) :
    expandComputeTime n L D_kv H P / kvMemTime n L D_kv b_kv B_mem =
      ((2 * (H : Rat)) / b_kv) / (P / B_mem) ∧
    (expandComputeTime n L D_kv H P > kvMemTime n L D_kv b_kv B_mem ↔
      (2 * (H : Rat)) / b_kv > P / B_mem) := by
  sorry

/-- Theorem 2e: Parameterized Compute-Roof Bound (`H ≥ 1536`, `b_kv ≤ 4`, `ridge ≤ 180 FLOP/B`; Apple Silicon M4/M5 ridges grounded externally). -/
theorem bellows_exceeds_apple_silicon_ridge
    (H : Nat) (hH : 1536 ≤ H)
    (b_kv ridge : Rat) (hb0 : 0 < b_kv) (hb4 : b_kv ≤ 4) (hr0 : 0 < ridge) (hr180 : ridge ≤ 180) :
    ((2 * (H : Rat)) / b_kv) / ridge ≥ 64 / 15 ∧
      (b_kv ≤ 2 → ((2 * (H : Rat)) / b_kv) / ridge ≥ 128 / 15) ∧
      (b_kv ≤ 1 / 2 → ((2 * (H : Rat)) / b_kv) / ridge ≥ 512 / 15) := by
  sorry

/-- Theorem 2f: Fused Zero-Writeback On-Demand Expansion Arithmetic Intensity Lower Bound (`H` Cancels; `AI ≥ n * D_kv / 2` for `L ≥ n * D_kv`). -/
theorem bellows_fused_ai_lower_bound
    (n L D_kv H : Nat) (hn : 0 < n) (hL : 0 < L) (hD : 0 < D_kv) (hH : 0 < H)
    (b_x b_w : Rat) (hbx0 : 0 < b_x) (hbw0 : 0 < b_w) (hbx2 : b_x ≤ 2) (hbw2 : b_w ≤ 2)
    (hL_ge : n * D_kv ≤ L) :
    bellowsFusedAI n L D_kv H b_x b_w =
      ((2 * n * L * D_kv : Nat) : Rat) / (((L : Rat) * b_x) + (((n * D_kv : Nat) : Rat) * b_w)) ∧
    bellowsFusedAI n L D_kv H b_x b_w ≥ ((n * D_kv : Nat) : Rat) / 2 := by
  sorry

/-- Theorem 3a: Exact Iso-Regime Low-Rank `xKV` Separation Boundary.
    Conjunct 1 gives the exact asymptotic storage compression threshold decoupled from `H`;
    Conjuncts 2–3 give the exact iso-regime single-pass reconstruction compute ratio `r / H`
    (`L, n, kappa, n_kv, d_head` cancel identically, strictly beating BellowsKV iff `r < H`). -/
theorem low_rank_xkv_escapes_barrier
    (L n kappa H n_kv d_head r : Nat)
    (hL : 0 < L) (hn : 0 < n) (hk : 0 < kappa) (hH : 0 < H) (hnkv : 0 < n_kv) (hd : 0 < d_head) (hr : 0 < r)
    (rho : Rat) (hrho : 0 < rho) :
    (xkvRatio n kappa n_kv d_head r ≥ rho ↔
      (r : Rat) ≤ ((n * kappa * n_kv * d_head : Nat) : Rat) / rho) ∧
    (xkvReloadFlops L n kappa n_kv d_head r / ((n : Rat) * expandFlops L kappa H n_kv d_head) =
      (r : Rat) / (H : Rat)) ∧
    (xkvReloadFlops L n kappa n_kv d_head r < (n : Rat) * expandFlops L kappa H n_kv d_head ↔ r < H) := by
  sorry

/-- Theorem 3b: Exact Finite-Context `xKV` Threshold Including Projection Basis Matrix Overhead. -/
theorem xkv_finite_context_ratio_exact
    (L n kappa n_kv d_head r : Nat) (hL : 0 < L) (hr : 0 < r) (rho : Rat) (hrho : 0 < rho) :
    xkvFiniteRatio L n kappa n_kv d_head r ≥ rho ↔
      (r : Rat) ≤ ((L * n * kappa * n_kv * d_head : Nat) : Rat) /
        (rho * ((L + n * kappa * n_kv * d_head : Nat) : Rat)) := by
  sorry

/-- Theorem 3c: Factored Cross-Regime Compute Ratio Between One-Shot Resting-Disk `.pfxd` `xKV` Reload
    (reconstructed once into uncompressed live KV RAM before `M` decode steps) and Online Per-Step BellowsKV:
    explicitly factors into intrinsic rank separation `(r / H)` times serving-regime amortization `(1 / M)`. -/
theorem xkv_amortized_compute_separation
    (L n kappa H n_kv d_head r M : Nat)
    (hL : 0 < L) (hn : 0 < n) (hk : 0 < kappa) (hH : 0 < H) (hnkv : 0 < n_kv) (hd : 0 < d_head) (hM : 0 < M) :
    xkvAmortizedReloadFlopsPerStep L n kappa n_kv d_head r M / ((n : Rat) * expandFlops L kappa H n_kv d_head) =
      ((r : Rat) / (H : Rat)) * (1 / (M : Rat)) ∧
    xkvAmortizedReloadFlopsPerStep L n kappa n_kv d_head r M / ((n : Rat) * expandFlops L kappa H n_kv d_head) =
      (r : Rat) / ((M * H : Nat) : Rat) := by
  sorry
