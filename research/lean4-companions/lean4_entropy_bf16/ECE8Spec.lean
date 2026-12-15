import Init.Data.Rat

/-!
# Frozen Specification: Package 1 (`fs-ihlv`)
# EC-E8 8D Lattice Shell+Index & Pair-tANS Rate-Distortion / Converse Theorems

Pure-kernel Lean 4.36 specification (`Init.Data.Rat` only, zero Mathlib).
Matches `ECE8Proofs.lean` declaration-for-declaration up to `:=`.

## Explicit Modeling Scope
- `e8ShellCount k` encodes Jacobi `Θ_{E₈}(q) = E₄(q)` (`1` at `0`, `240·σ₃(k)` for `k ≥ 1`) by
  definition; direct lattice DP parity for `k = 0..6` is cross-checked in `verify_ec_e8_exact_q.py`.
- In `plugin_ceiling_violates_shannon_rd_327680`, `(381/500)·log₂(10) > 2.53` is the **i.i.d. Gaussian**
  Shannon RD floor `R_N(15.24 dB)` (violation holds whenever `D_KL(p_X || N) + I_corr < 143/600 ≈ 0.238 bpw`).
- `finProdCodeLen` models idealized / Benford-stationary quantized-frequency ANS cross-entropy
  `∑ (c_i/M) log₂(L/F_i)` (exact for rANS and asymptotic tANS; omits `< 0.002 bpw` `O(1/L)` finite-state
  spread residual at `L = 512`). Per-weight Pair-tANS bounds divide per-pair bounds by `2` weights/pair.
-/

/-- Exact rational natural-number power. -/
def rpow (x : Rat) : Nat → Rat
  | 0 => 1
  | n + 1 => x * rpow x n

/-- Sum of a `Fin K`-indexed natural-number count vector. -/
def finSum : {K : Nat} → (Fin K → Nat) → Nat
  | 0, _ => 0
  | _ + 1, f => f 0 + finSum (fun i => f i.succ)

/-- Number of active (`c i > 0`) symbols in an empirical count vector. -/
def finActiveCount : {K : Nat} → (Fin K → Nat) → Nat
  | 0, _ => 0
  | _ + 1, f => (if 0 < f 0 then 1 else 0) + finActiveCount (fun i => f i.succ)

/-- Exact log-free exponentiated empirical plug-in entropy `2^(M * H_plug-in) = ∏_{c_i > 0} (M / c_i)^(c_i)`. -/
def finProdInvFreq (M : Nat) : {K : Nat} → (Fin K → Nat) → Rat
  | 0, _ => 1
  | _ + 1, f =>
    (if 0 < f 0 then rpow ((M : Rat) / (f 0 : Rat)) (f 0) else 1) *
    finProdInvFreq M (fun i => f i.succ)

/-- Sum of `f i` restricted to indices satisfying predicate `p`. -/
def finSumWhere {K : Nat} (p : Fin K → Bool) (f : Fin K → Nat) : Nat :=
  finSum (fun i => if p i then f i else 0)

/-- Cardinality of indices in `Fin K` satisfying predicate `p`. -/
def finCountWhere {K : Nat} (p : Fin K → Bool) : Nat :=
  finSum (fun i => if p i then 1 else 0)

/-- Exact log-free exponentiated idealized quantized-frequency ANS code length `∏_{p i, c_i > 0} (L / F_i)^(c_i)` over subset `p`. -/
def finProdCodeLen (L : Nat) : {K : Nat} → (Fin K → Bool) → (Fin K → Nat) → (Fin K → Nat) → Rat
  | 0, _, _, _ => 1
  | _ + 1, p, c, F =>
    (if p 0 && 0 < c 0 then rpow ((L : Rat) / (F 0 : Rat)) (c 0) else 1) *
    finProdCodeLen L (fun i => p i.succ) (fun i => c i.succ) (fun i => F i.succ)

/-- Helper accumulating cubes of divisors of `k` in `1..d`. -/
def sigma3Aux (k : Nat) : Nat → Nat
  | 0 => 0
  | d + 1 => (if k % (d + 1) = 0 then (d + 1) ^ 3 else 0) + sigma3Aux k d

/-- Divisor cube sum `σ₃(k) = ∑_{d | k} d³`. -/
def sigma3 (k : Nat) : Nat :=
  sigma3Aux k k

/-- Classical Jacobi theta-series shell cardinality `N_{E₈}(2k)` of the `E₈` lattice
    (`1` at `k = 0`, `240 * σ₃(k)` for `k ≥ 1`, via `Θ_{E₈} = E₄`). -/
def e8ShellCount (k : Nat) : Nat :=
  if k = 0 then 1 else 240 * sigma3 k

/-- Per-weight FP16 group-scale overhead `16 / g` bpw for group size `g`. -/
def fp16ScaleOverhead (g : Nat) : Rat :=
  (16 : Rat) / (g : Rat)

/-- Net coded bitrate decomposition `rawRate + scaleOverhead + hdrOverhead` (bpw). -/
def ecE8NetRate (rawRate scaleOverhead hdrOverhead : Rat) : Rat :=
  rawRate + scaleOverhead + hdrOverhead

/-! ### Theorem 1: Finite-Sample Plug-In Collision Ceiling -/

/-- Active empirical alphabet size never exceeds sample count `M`. -/
theorem active_card_le_samples {K : Nat} (c : Fin K → Nat) :
    finActiveCount c ≤ finSum c := by
  sorry

/-- Log-free Gibbs / AM-GM alphabet ceiling: `∏_{c_i > 0} (M / c_i)^(c_i) ≤ (K_active)^M`. -/
theorem plugin_entropy_le_alphabet_ceiling {K : Nat} (c : Fin K → Nat) (M : Nat)
    (hsum : finSum c = M) (hM : 0 < M) :
    finProdInvFreq M c ≤ rpow (finActiveCount c : Rat) M := by
  sorry

/-- Log-free finite-sample plug-in entropy ceiling: `∏_{c_i > 0} (M / c_i)^(c_i) ≤ M^M`
    (exact integer/rational form of `2^(H_plug-in) ≤ M`). -/
theorem plugin_entropy_le_log2_samples {K : Nat} (c : Fin K → Nat) (M : Nat)
    (hsum : finSum c = M) (hM : 0 < M) :
    finProdInvFreq M c ≤ rpow (M : Rat) M := by
  sorry

/-- Strict ceiling inequality whenever any symbol occurs at least twice (`∃ i, 2 ≤ c i`). -/
theorem plugin_entropy_strict_lt_of_collision {K : Nat} (c : Fin K → Nat) (M : Nat)
    (hsum : finSum c = M) (hM : 0 < M) (hcol : ∃ i : Fin K, 2 ≤ c i) :
    finProdInvFreq M c < rpow (M : Rat) M := by
  sorry

/-- Operating-point i.i.d. Gaussian Shannon RD violation at `M = 327,680` (`1024 * 2560 / 8` 8D vectors):
    proves `327680^3 < 2^55` (`log₂(M)/8 < 55/24`), `2^93 < 10^28` (`log₂(10) > 93/28`),
    `55/24 < 253/100 < (381/500) * (93/28) < R_Gaussian(15.24 dB)` (with margin
    `253/100 - 55/24 = 143/600 ≈ 0.238 bpw`), and for every empirical count vector with
    `M = 327,680` samples, `(2^(M * H_plug-in))^3 < (2^55)^M`. -/
theorem plugin_ceiling_violates_shannon_rd_327680 {K : Nat} (c : Fin K → Nat)
    (hsum : finSum c = 327680) :
    327680 ^ 3 < 2 ^ 55 ∧
    2 ^ 93 < 10 ^ 28 ∧
    ((55 : Rat) / 24 < (253 : Rat) / 100) ∧
    ((253 : Rat) / 100 < ((381 : Rat) / 500) * ((93 : Rat) / 28)) ∧
    rpow (finProdInvFreq 327680 c) 3 < rpow (rpow 2 55) 327680 := by
  sorry

/-! ### Theorem 2: Exact Jacobi Theta-Series `E₈` Shell Cardinalities & Net-Rate Kill Gate -/

/-- Exact `E₈` shell cardinalities for `k = 0..10` and exact power-of-2 bit-cost lower bounds. -/
theorem e8_shell_count_exact :
    e8ShellCount 0 = 1 ∧
    e8ShellCount 1 = 240 ∧
    e8ShellCount 2 = 2160 ∧
    e8ShellCount 3 = 6720 ∧
    e8ShellCount 4 = 17520 ∧
    e8ShellCount 5 = 30240 ∧
    e8ShellCount 6 = 60480 ∧
    e8ShellCount 7 = 82560 ∧
    e8ShellCount 8 = 140400 ∧
    e8ShellCount 9 = 181680 ∧
    e8ShellCount 10 = 272160 ∧
    2 ^ 7 < e8ShellCount 1 ∧
    2 ^ 11 < e8ShellCount 2 ∧
    2 ^ 12 < e8ShellCount 3 ∧
    2 ^ 14 < e8ShellCount 4 ∧
    2 ^ 14 < e8ShellCount 5 ∧
    2 ^ 15 < e8ShellCount 6 ∧
    2 ^ 16 < e8ShellCount 7 ∧
    2 ^ 17 < e8ShellCount 8 ∧
    2 ^ 17 < e8ShellCount 9 ∧
    2 ^ 18 < e8ShellCount 10 := by
  sorry

/-- General cubic lower bound `240 * k^3 ≤ N_{E₈}(2k)` for all `k ≥ 1`, and `240 * (k^3 + 1) ≤ N_{E₈}(2k)` for `k ≥ 2`. -/
theorem e8_shell_count_cubic_lower (k : Nat) (hk : 1 ≤ k) :
    240 * k ^ 3 ≤ e8ShellCount k ∧ (2 ≤ k → 240 * (k ^ 3 + 1) ≤ e8ShellCount k) := by
  sorry

/-- Exact net-rate kill-gate theorem for `EC-E8` (`g = 64` and `g = 128`) against `3.00 bpw` `L5-D8`
    and the `2.70 bpw` (`0.30 bpw` savings) Stage-0 kill gate. -/
theorem ec_e8_net_rate_exceeds_kill_gate (rawRate hdrOverhead : Rat) :
    ((27 : Rat) / 10 ≤ rawRate → (1 : Rat) / 20 ≤ hdrOverhead →
      (3 : Rat) ≤ ecE8NetRate rawRate (fp16ScaleOverhead 64) hdrOverhead) ∧
    ((269 : Rat) / 100 ≤ rawRate → (3 : Rat) / 50 ≤ hdrOverhead →
      (3 : Rat) ≤ ecE8NetRate rawRate (fp16ScaleOverhead 64) hdrOverhead) ∧
    ((269 : Rat) / 100 ≤ rawRate → (1 : Rat) / 20 ≤ hdrOverhead →
      (299 : Rat) / 100 ≤ ecE8NetRate rawRate (fp16ScaleOverhead 64) hdrOverhead ∧
      (3 : Rat) - ecE8NetRate rawRate (fp16ScaleOverhead 64) hdrOverhead < (3 : Rat) / 10) ∧
    ((269 : Rat) / 100 ≤ rawRate → (1 : Rat) / 32 ≤ hdrOverhead →
      (27 : Rat) / 10 < ecE8NetRate rawRate (fp16ScaleOverhead 128) hdrOverhead ∧
      (3 : Rat) - ecE8NetRate rawRate (fp16ScaleOverhead 128) hdrOverhead < (3 : Rat) / 10) := by
  sorry

/-! ### Theorem 3: Finite-Table `Pair-tANS` Frequency-Floor KL Waste & Optimal-Escape Kill Gate -/

/-- State-space theft lemma: forcing `F_s ≥ 1` on `K_rare` low-probability symbols in an `L`-state
    tANS table steals at least `K_rare / L` of the table's state space from useful symbols. -/
theorem pair_tans_floor_waste_states {K : Nat} (L : Nat) (isRare : Fin K → Bool) (F : Fin K → Nat)
    (hL : 0 < L) (hsumF : finSum F = L)
    (hfloor : ∀ i : Fin K, isRare i = true → 1 ≤ F i) :
    finCountWhere isRare ≤ finSumWhere isRare F ∧
    finSumWhere (fun i => !isRare i) F + finCountWhere isRare ≤ L ∧
    (finSumWhere (fun i => !isRare i) F : Rat) / (L : Rat) ≤
      1 - (finCountWhere isRare : Rat) / (L : Rat) := by
  sorry

/-- Exact full-alphabet log-free KL divergence floor-waste theorem:
    when `K_rare > 0` rare symbols are each forced `F_i ≥ 1` in an `L`-state tANS table and their
    combined empirical mass satisfies the binding inequality `P_u ≥ 1 - K_rare / L`
    (`M * (L - K_rare) ≤ C_u * L`), the FULL-ALPHABET exponentiated tANS code length exceeds
    the FULL-ALPHABET exponentiated Shannon entropy `finProdInvFreq M c` by at least
    `2^(M * D_KL(Bern(C_u / M) || Bern((L - K_rare) / L)))`. -/
theorem pair_tans_floor_waste {K : Nat} (M L : Nat) (isRare : Fin K → Bool)
    (c F : Fin K → Nat)
    (hsumc : finSum c = M)
    (hM : 0 < M)
    (hsumF : finSum F = L)
    (hfloor : ∀ i : Fin K, isRare i = true → 1 ≤ F i)
    (hKr_pos : 0 < finCountWhere isRare)
    (hLu : 0 < finSumWhere (fun i => !isRare i) F)
    (hFpos : ∀ i : Fin K, 0 < c i → 0 < F i)
    (hBind : M * (L - finCountWhere isRare) ≤ finSumWhere (fun i => !isRare i) c * L) :
    rpow (((finSumWhere (fun i => !isRare i) c : Rat) * (L : Rat)) /
          ((M : Rat) * ((L - finCountWhere isRare : Nat) : Rat)))
         (finSumWhere (fun i => !isRare i) c) *
    rpow (((finSumWhere isRare c : Rat) * (L : Rat)) /
          ((M : Rat) * (finCountWhere isRare : Rat)))
         (finSumWhere isRare c) *
    finProdInvFreq M c ≤
    finProdCodeLen L (fun _ => true) c F := by
  sorry

/-- Composed operating-point theorem (`L = 512, K_rare = 150, P_u ≥ 24/25 = 96%`):
    directly composes `pair_tans_floor_waste` to prove strictly `> +0.15 bpw` TRUE total rate
    waste above full Shannon entropy `H(c)` (`(R_tANS - H(c)) / 2 > 15/100 bpw`, in exact
    log-free form `2^(15 * M) * (2^(M * H(c)))^50 < (2^(M * R_tANS))^50`). -/
theorem pair_tans_L512_K150_waste_gt_0p15 {K : Nat} (M : Nat) (isRare : Fin K → Bool)
    (c F : Fin K → Nat)
    (hsumc : finSum c = M)
    (hM : 0 < M)
    (hsumF : finSum F = 512)
    (hfloor : ∀ i : Fin K, isRare i = true → 1 ≤ F i)
    (hKr : finCountWhere isRare = 150)
    (hLu : 0 < finSumWhere (fun i => !isRare i) F)
    (hFpos : ∀ i : Fin K, 0 < c i → 0 < F i)
    (hPu : 24 * M ≤ 25 * finSumWhere (fun i => !isRare i) c) :
    rpow (rpow 2 15) M * rpow (finProdInvFreq M c) 50 <
    rpow (finProdCodeLen 512 (fun _ => true) c F) 50 := by
  sorry

/-- Composed operating-point theorem (`L = 512, K_rare = 130, P_u ≥ 29/30 ≈ 96.67%`, satisfied by
    real Qwen3.5-4B `K_rare = 130, P_u = 96.704%`): directly composes `pair_tans_floor_waste`
    to prove strictly `> +0.13 bpw` TRUE total rate waste above `H(c)` from binary-partition
    state theft alone (`(R_tANS - H(c)) / 2 > 39/300 = 13/100 bpw`). -/
theorem pair_tans_L512_K130_qwen35_waste_gt_0p13 {K : Nat} (M : Nat) (isRare : Fin K → Bool)
    (c F : Fin K → Nat)
    (hsumc : finSum c = M)
    (hM : 0 < M)
    (hsumF : finSum F = 512)
    (hfloor : ∀ i : Fin K, isRare i = true → 1 ≤ F i)
    (hKr : finCountWhere isRare = 130)
    (hLu : 0 < finSumWhere (fun i => !isRare i) F)
    (hFpos : ∀ i : Fin K, 0 < c i → 0 < F i)
    (hPu : 29 * M ≤ 30 * finSumWhere (fun i => !isRare i) c) :
    rpow (rpow 2 39) M * rpow (finProdInvFreq M c) 150 <
    rpow (finProdCodeLen 512 (fun _ => true) c F) 150 := by
  sorry

/-- Optimal-escape `Pair-tANS` kill gate: even after fixing the frequency-floor bug completely
    (attaining raw pair Shannon entropy `rawRate ≥ 2807/1000` bpw at `15.24 dB` SQNR), adding
    `g = 128` FP16 scales (`1/8 bpw`) and any `hdrOverhead ≥ 0` exceeds `2.70 bpw` and fails
    the `≥ 0.30 bpw` savings gate against `3.00 bpw L5-D8`. -/
theorem optimal_pair_tans_fails_gate (rawRate hdrOverhead : Rat)
    (hraw : (2807 : Rat) / 1000 ≤ rawRate) (hhdr : 0 ≤ hdrOverhead) :
    (27 : Rat) / 10 < ecE8NetRate rawRate (fp16ScaleOverhead 128) hdrOverhead ∧
    (3 : Rat) - ecE8NetRate rawRate (fp16ScaleOverhead 128) hdrOverhead < (3 : Rat) / 10 := by
  sorry
