import Init.Data.Rat

/-!
# Package 5 (`fs-u9va`): Exact Per-List Inverted-Index Short-List Padding Explosion &
# `OptPFD128` vs `AdaptiveGap-16` vs `BP128` Cluster-Jump Dominance

Pure-kernel Lean 4.36 proof matching frozen `BM25DominanceSpec.lean`
(`Init.Data.Rat` only, zero Mathlib, zero `sorry`, zero `native_decide`,
zero custom axioms).
-/

/-- Total bits of a naive `B`-element padded block with an `h`-bit mode header
    and `b` bits per slot. -/
def padBlockBits (B h b : Nat) : Nat := h + B * b

/-- Exact payload bits required by `df` postings at `b` bits per gap. -/
def exactPayloadBits (df b : Nat) : Nat := df * b

/-- Exact padding + header waste bits incurred when padding `df < B` postings
    to a `B`-element block at `b` bits/slot plus `h`-bit header. -/
def padWasteBits (B h df b : Nat) : Nat := h + (B - df) * b

/-- VByte bit cost for an unsigned `b`-bit gap (`b ≥ 1`, 7 payload bits/byte; `vbyteBits 0 = 0`, all theorems guard `b ≥ 2`). -/
def vbyteBits (b : Nat) : Nat := 8 * ((b + 6) / 7)

/-- Total postings across a list of `(df, b)` posting-list descriptors. -/
def totalPostings : List (Nat × Nat) → Nat
  | [] => 0
  | (df, _) :: xs => df + totalPostings xs

/-- Total naive 16-pad payload-only waste bits `∑ (16 - df) * b` across short lists. -/
def totalPayloadWaste16 : List (Nat × Nat) → Nat
  | [] => 0
  | (df, b) :: xs => (16 - df) * b + totalPayloadWaste16 xs

/-- Total naive 16-pad waste bits (header + dummy slots) across a list of `(df, b)` short lists. -/
def totalWaste16 (h : Nat) : List (Nat × Nat) → Nat
  | [] => 0
  | (df, b) :: xs => padWasteBits 16 h df b + totalWaste16 h xs

/-- Predicate certifying every entry `(df, b)` is a short list (`1 ≤ df < 16`)
    with bitwidth at least `b_min`. -/
def AllShortLists (b_min : Nat) : List (Nat × Nat) → Prop
  | [] => True
  | (df, b) :: xs => 1 ≤ df ∧ df < 16 ∧ b_min ≤ b ∧ AllShortLists b_min xs

/-- `BP128` block bit cost (`W = 128`): 8-bit bitwidth header + `128 * b_out` payload. -/
def bp128Bits (b_out : Nat) : Nat := 8 + 128 * b_out

/-- `AdaptiveGap-16` bit cost across 8 sub-blocks of 16 (`W = 128`):
    `4 * 8 = 32`-bit mode header + `s` outlier sub-blocks at `b_out` + `8 - s` base sub-blocks at `b`. -/
def ag16Bits (b b_out s : Nat) : Nat := 32 + 16 * s * b_out + 16 * (8 - s) * b

/-- `AdaptiveGap-16` bit cost including a `W = 128` MaxScore skip-offset field (`skip_bits`). -/
def ag16WithSkipBits (b b_out s skip_bits : Nat) : Nat := ag16Bits b b_out s + skip_bits

/-- `OptPFD128` block bit cost (`W = 128`): 16-bit packed header
    (`b`: 5 bits, `e`: 7 bits, `hi_bytes` selector: 2 bits; `5 + 7 + 2 = 14 ≤ 16`, matching
    `run_probes_bcde.py`'s 2-byte header vs `run_u9va_wire_check.py`'s unpacked 3-byte prototype)
    + `128 * b` base payload + `e` exceptions each storing 8-bit slot index + `b_exc` high bits. -/
def optpfd128Bits (b b_exc e : Nat) : Nat := 16 + 128 * b + e * (8 + b_exc)

/-! ## Elementary Helper Lemmas -/

private theorem nat_cast_le_rat {m n : Nat} (h : m ≤ n) : (m : Rat) ≤ (n : Rat) := by
  have hi : (m : Int) ≤ (n : Int) := Int.ofNat_le.mpr h
  exact Rat.intCast_le_intCast.mpr hi

private theorem nat_cast_pos_rat {n : Nat} (h : 0 < n) : (0 : Rat) < (n : Rat) := by
  have hi : (0 : Int) < (n : Int) := Int.ofNat_lt.mpr h
  exact Rat.intCast_lt_intCast.mpr hi

private theorem rat_div_le_div_of_le_pos {a b c : Rat} (hab : a ≤ b) (hc : 0 < c) :
    a / c ≤ b / c := by
  have hc_inv : 0 ≤ c⁻¹ := by
    have : 0 < c⁻¹ := Rat.inv_pos.mpr hc
    exact Rat.le_of_lt this
  rw [Rat.div_def, Rat.div_def]
  have hdiff : 0 ≤ (b - a) * c⁻¹ := Rat.mul_nonneg (by grind) hc_inv
  grind

private theorem totalPostings_le_15_len {b_min : Nat} (lists : List (Nat × Nat))
    (hall : AllShortLists b_min lists) :
    totalPostings lists ≤ 15 * lists.length := by
  induction lists with
  | nil => simp [totalPostings]
  | cons hd tl ih =>
    rcases hd with ⟨df, b⟩
    rcases hall with ⟨_, hdf16, _, htl⟩
    have h1 := ih htl
    simp only [totalPostings, List.length_cons]
    omega

private theorem totalWaste16_eq_hdr_add_payload (h : Nat) (lists : List (Nat × Nat)) :
    totalWaste16 h lists = h * lists.length + totalPayloadWaste16 lists := by
  induction lists with
  | nil => simp [totalWaste16, totalPayloadWaste16]
  | cons hd tl ih =>
    rcases hd with ⟨df, b⟩
    simp only [totalWaste16, totalPayloadWaste16, padWasteBits, List.length_cons, ih]
    rw [Nat.mul_add, Nat.mul_one]
    omega

private theorem totalPayloadWaste16_lower_bound_nat (b_min : Nat) (lists : List (Nat × Nat))
    (hall : AllShortLists b_min lists) :
    (16 * lists.length - totalPostings lists) * b_min ≤ totalPayloadWaste16 lists := by
  induction lists with
  | nil => simp [totalPostings, totalPayloadWaste16]
  | cons hd tl ih =>
    rcases hd with ⟨df, b⟩
    rcases hall with ⟨_, hdf16, hb, htl⟩
    have htl_post : totalPostings tl ≤ 15 * tl.length := totalPostings_le_15_len tl htl
    have htl_pay := ih htl
    simp only [totalPostings, totalPayloadWaste16, List.length_cons]
    have hmul_b : (16 - df) * b_min ≤ (16 - df) * b := Nat.mul_le_mul_left (16 - df) hb
    have hsub_eq : 16 * (tl.length + 1) - (df + totalPostings tl) =
        (16 - df) + (16 * tl.length - totalPostings tl) := by omega
    rw [hsub_eq, Nat.add_mul]
    omega

private theorem ag16Bits_decomp (b b_out s : Nat) (hb : b ≤ b_out) (hs : s ≤ 8) :
    ag16Bits b b_out s = 32 + 128 * b + 16 * s * (b_out - b) := by
  unfold ag16Bits
  have h1 : 16 * s * b_out = 16 * s * (b_out - b) + 16 * s * b := by
    have : b_out = (b_out - b) + b := by omega
    conv => lhs; rw [this]
    rw [Nat.mul_add]
  have h2 : 16 * s * b + 16 * (8 - s) * b = 128 * b := by
    have hsum : 16 * s + 16 * (8 - s) = 128 := by omega
    rw [← Nat.add_mul, hsum]
  omega

/-! ## Frozen Target Theorems -/

/-- Theorem 5.1a: Exact per-list block-padding waste identity and singleton worst-case bound. -/
theorem perlist_pad_waste_exact (B h df b : Nat)
    (hdf1 : 1 ≤ df) (hdfB : df < B) (hb : 2 ≤ b) :
    exactPayloadBits df b + padWasteBits B h df b = padBlockBits B h b ∧
    padBlockBits B h b - exactPayloadBits df b = padWasteBits B h df b ∧
    h + 2 * (B - df) ≤ padWasteBits B h df b ∧
    h + b ≤ padWasteBits B h df b ∧
    padWasteBits B h df b ≤ padWasteBits B h 1 b ∧
    padWasteBits B h 1 b = h + (B - 1) * b := by
  unfold exactPayloadBits padWasteBits padBlockBits
  have hsum : df * b + (B - df) * b = B * b := by
    rw [← Nat.add_mul]
    have : df + (B - df) = B := by omega
    rw [this]
  have h1 : df * b + (h + (B - df) * b) = h + B * b := by omega
  have h2 : h + B * b - df * b = h + (B - df) * b := by omega
  have h3 : h + 2 * (B - df) ≤ h + (B - df) * b := by
    have : (B - df) * 2 ≤ (B - df) * b := Nat.mul_le_mul_left (B - df) hb
    omega
  have h4 : h + b ≤ h + (B - df) * b := by
    have hge1 : 1 ≤ B - df := by omega
    have : 1 * b ≤ (B - df) * b := Nat.mul_le_mul_right b hge1
    omega
  have h5 : h + (B - df) * b ≤ h + (B - 1) * b := by
    have hle : B - df ≤ B - 1 := by omega
    have : (B - df) * b ≤ (B - 1) * b := Nat.mul_le_mul_right b hle
    omega
  exact ⟨h1, h2, h3, h4, h5, by omega⟩

/-- Theorem 5.1b: Exact corpus-wide lower bound on naive 16-pad waste per posting
    (preserving the full `h * lists.length` header term and supporting both minimum-bitwidth
    subsets and heterogeneous dummy-slot-weighted-average bitwidth `b_avg`). -/
theorem corpus_pad16_waste_lower_bound (h b_min b_avg P_tot : Nat) (lists : List (Nat × Nat))
    (hall : AllShortLists b_min lists) (hP : 0 < P_tot) :
    totalPostings lists ≤ 15 * lists.length ∧
    totalWaste16 h lists = h * lists.length + totalPayloadWaste16 lists ∧
    (((h * lists.length + (16 * lists.length - totalPostings lists) * b_min : Nat) : Rat) / (P_tot : Rat)) ≤
      ((totalWaste16 h lists : Nat) : Rat) / (P_tot : Rat) ∧
    ((16 * lists.length - totalPostings lists) * b_avg ≤ totalPayloadWaste16 lists →
      (((h * lists.length + (16 * lists.length - totalPostings lists) * b_avg : Nat) : Rat) / (P_tot : Rat)) ≤
        ((totalWaste16 h lists : Nat) : Rat) / (P_tot : Rat)) := by
  have hpost := totalPostings_le_15_len lists hall
  have heq := totalWaste16_eq_hdr_add_payload h lists
  have hpay := totalPayloadWaste16_lower_bound_nat b_min lists hall
  have hP_pos : (0 : Rat) < (P_tot : Rat) := nat_cast_pos_rat hP
  refine ⟨hpost, heq, ?_, ?_⟩
  · have hnat : h * lists.length + (16 * lists.length - totalPostings lists) * b_min ≤ totalWaste16 h lists := by
      omega
    exact rat_div_le_div_of_le_pos (nat_cast_le_rat hnat) hP_pos
  · intro havg
    have hnat : h * lists.length + (16 * lists.length - totalPostings lists) * b_avg ≤ totalWaste16 h lists := by
      omega
    exact rat_div_le_div_of_le_pos (nat_cast_le_rat hnat) hP_pos

/-- Theorem 5.1c: Pure rational arithmetic certificate (`decide +kernel`) on hardcoded FiQA
    integer literals (`N_short = 66373`, `P_short = 170499`, `P_tot = 4849319`, histogram sums)
    backed by bundled snapshots (`fiqa_exact_histogram.json`, `receipts/*.json`), not raw FiQA corpus parsing:
    - exact dummy-slot count (`891469`) and weighted-average bitwidth `≥ 15` (discharging
      `corpus_pad16_waste_lower_bound`'s `b_avg` precondition for both orderings),
    - parametric lower bounds `> 1.1` (at `b_avg = 6`) and `> 2.2` b/id (for any `b_avg ≥ 12`),
    - unconditional `AllShortLists 16` subset (`64285` RGP lists) waste `> 2.95` b/id,
    - exact-payload-baseline short-list waste `> 3.02` b/id (RGP) / `> 3.00` b/id (original),
    - exact-payload-baseline total pad16 waste (short lists + `10991` long-list partial tails):
      `> 3.27` b/id (RGP, `3.2729`) and `> 3.23` b/id (original, `3.2377`),
    - empirical `flat_ag_probe`-baseline bloat on RGP: `(10.629 - 7.384) / 7.384 > 43.9%` (`+3.245 b/id`;
      original-order `flat_ag_probe` bloat `+3.198 b/id` is verified separately in replay). -/
theorem fiqa_pad16_bloat_certificate (b_avg : Nat) (hb12 : 12 ≤ b_avg) :
    16 * 66373 - 170499 = 891469 ∧
    891469 * 15 ≤ 14133328 ∧
    891469 * 15 ≤ 14061662 ∧
    ((11 : Rat) / 10) < ((((16 * 66373 - 170499) * 6 : Nat) : Rat) / (4849319 : Rat)) ∧
    ((22 : Rat) / 10) < ((((16 * 66373 - 170499) * b_avg : Nat) : Rat) / (4849319 : Rat)) ∧
    ((295 : Rat) / 100) < (((8 * 64285 + (16 * 64285 - 166339) * 16 : Nat) : Rat) / (4849319 : Rat)) ∧
    ((302 : Rat) / 100) < (((8 * 66373 + (45 * 2 + 405 * 6 + 929 * 8 + 3294 * 10 + 24575 * 12 + 862221 * 16) : Nat) : Rat) / (4849319 : Rat)) ∧
    ((300 : Rat) / 100) < (((8 * 66373 + (45 * 2 + 270 * 4 + 345 * 6 + 2625 * 8 + 8593 * 10 + 30491 * 12 + 849100 * 16) : Nat) : Rat) / (4849319 : Rat)) ∧
    ((327 : Rat) / 100) < (((8 * 66373 + 14133328 + 1207102 : Nat) : Rat) / (4849319 : Rat)) ∧
    ((323 : Rat) / 100) < (((8 * 66373 + 14061662 + 1108110 : Nat) : Rat) / (4849319 : Rat)) ∧
    ((439 : Rat) / 1000) < (((10629 : Rat) / 1000 - (7384 : Rat) / 1000) / ((7384 : Rat) / 1000)) := by
  have h0 : 16 * 66373 - 170499 = 891469 := by decide +kernel
  have havg_rgp : 891469 * 15 ≤ 14133328 := by decide +kernel
  have havg_orig : 891469 * 15 ≤ 14061662 := by decide +kernel
  have h1 : ((11 : Rat) / 10) < ((((16 * 66373 - 170499) * 6 : Nat) : Rat) / (4849319 : Rat)) := by
    decide +kernel
  have h2_base : ((22 : Rat) / 10) < ((((16 * 66373 - 170499) * 12 : Nat) : Rat) / (4849319 : Rat)) := by
    decide +kernel
  have h2_mono : ((((16 * 66373 - 170499) * 12 : Nat) : Rat) / (4849319 : Rat)) ≤
      ((((16 * 66373 - 170499) * b_avg : Nat) : Rat) / (4849319 : Rat)) := by
    apply rat_div_le_div_of_le_pos
    · exact nat_cast_le_rat (Nat.mul_le_mul_left (16 * 66373 - 170499) hb12)
    · decide +kernel
  have h2 : ((22 : Rat) / 10) < ((((16 * 66373 - 170499) * b_avg : Nat) : Rat) / (4849319 : Rat)) := by
    grind
  have h3 : ((295 : Rat) / 100) < (((8 * 64285 + (16 * 64285 - 166339) * 16 : Nat) : Rat) / (4849319 : Rat)) := by
    decide +kernel
  have h4 : ((302 : Rat) / 100) < (((8 * 66373 + (45 * 2 + 405 * 6 + 929 * 8 + 3294 * 10 + 24575 * 12 + 862221 * 16) : Nat) : Rat) / (4849319 : Rat)) := by
    decide +kernel
  have h5 : ((300 : Rat) / 100) < (((8 * 66373 + (45 * 2 + 270 * 4 + 345 * 6 + 2625 * 8 + 8593 * 10 + 30491 * 12 + 849100 * 16) : Nat) : Rat) / (4849319 : Rat)) := by
    decide +kernel
  have h6 : ((327 : Rat) / 100) < (((8 * 66373 + 14133328 + 1207102 : Nat) : Rat) / (4849319 : Rat)) := by
    decide +kernel
  have h7 : ((323 : Rat) / 100) < (((8 * 66373 + 14061662 + 1108110 : Nat) : Rat) / (4849319 : Rat)) := by
    decide +kernel
  have h8 : ((439 : Rat) / 1000) < (((10629 : Rat) / 1000 - (7384 : Rat) / 1000) / ((7384 : Rat) / 1000)) := by
    decide +kernel
  exact ⟨h0, havg_rgp, havg_orig, h1, h2, h3, h4, h5, h6, h7, h8⟩

/-- Theorem 5.1d: Naive 16-pad (`h = 4`) exceeds 0-header docID-gap VByte strictly on the scoped
    regimes `(1 ≤ df ≤ 4, b ≥ 2)` and `(1 ≤ df ≤ 8, b ≥ 8)` (fails outside, e.g. `df = 5, b = 2`,
    see `verify_bm25_exact_q.py` NC1), plus rational arithmetic on hardcoded FiQA snapshot literals
    (`> 2.65` b/id over `64285` `b = 16` short lists; `> 2.97` b/id over all RGP short lists). -/
theorem naive_pad16_exceeds_vbyte_on_short_lists (df b : Nat) :
    (1 ≤ df → df ≤ 4 → 2 ≤ b → df * vbyteBits b < padBlockBits 16 4 b) ∧
    (1 ≤ df → df ≤ 8 → 8 ≤ b → df * vbyteBits b < padBlockBits 16 4 b) ∧
    (((24 * 170499 : Nat) : Rat) / (4849319 : Rat) + (265 / 100 : Rat) <
      ((8 * 64285 + 16 * 64285 * 16 : Nat) : Rat) / (4849319 : Rat)) ∧
    (((2947976 : Nat) : Rat) / (4849319 : Rat) + (297 / 100 : Rat) <
      ((17374760 : Nat) : Rat) / (4849319 : Rat)) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro _ hdf4 hb2
    unfold vbyteBits padBlockBits
    have hmul : df * (8 * ((b + 6) / 7)) ≤ 4 * (8 * ((b + 6) / 7)) :=
      Nat.mul_le_mul_right _ hdf4
    omega
  · intro _ hdf8 hb8
    unfold vbyteBits padBlockBits
    have hmul : df * (8 * ((b + 6) / 7)) ≤ 8 * (8 * ((b + 6) / 7)) :=
      Nat.mul_le_mul_right _ hdf8
    omega
  · decide +kernel
  · decide +kernel

/-- Theorem 5.2a: Exact single-outlier cluster-jump amplification in `BP128`. -/
theorem bp128_jump_amplification (b b_out e : Nat)
    (hjump : b < b_out) (he1 : 1 ≤ e) (he128 : e ≤ 128) :
    bp128Bits b_out = bp128Bits b + 128 * (b_out - b) ∧
    bp128Bits b_out - (8 + (128 - e) * b + e * b_out) = (128 - e) * (b_out - b) ∧
    (e = 1 → bp128Bits b_out - (8 + 127 * b + b_out) = 127 * (b_out - b)) := by
  unfold bp128Bits
  have hb_eq : b_out = (b_out - b) + b := by omega
  have h1 : 8 + 128 * b_out = 8 + 128 * b + 128 * (b_out - b) := by
    have : 128 * b_out = 128 * (b_out - b) + 128 * b := by
      conv => lhs; rw [hb_eq]
      rw [Nat.mul_add]
    omega
  have h2 : 8 + 128 * b_out - (8 + (128 - e) * b + e * b_out) = (128 - e) * (b_out - b) := by
    have hsplit : 128 * b_out = (128 - e) * b_out + e * b_out := by
      rw [← Nat.add_mul]
      have : (128 - e) + e = 128 := by omega
      rw [this]
    have hmul_sub : (128 - e) * b_out = (128 - e) * (b_out - b) + (128 - e) * b := by
      conv => lhs; rw [hb_eq]
      rw [Nat.mul_add]
    omega
  have h3 : e = 1 → 8 + 128 * b_out - (8 + 127 * b + b_out) = 127 * (b_out - b) := by
    intro heq
    have h2' := h2
    subst heq
    simpa [Nat.one_mul] using h2'
  exact ⟨h1, h2, h3⟩

/-- Theorem 5.2b: Exact `OptPFD128` vs `BP128` dominance criterion and single-jump >= 80-bit savings. -/
theorem optpfd128_beats_bp128_on_jump (b b_out b_exc e : Nat)
    (hb : b ≤ b_out) :
    (optpfd128Bits b b_exc e < bp128Bits b_out ↔ e * (8 + b_exc) + 8 < 128 * (b_out - b)) ∧
    (e = 1 → b < b_out → b_exc ≤ 32 →
      optpfd128Bits b b_exc 1 + (128 * (b_out - b) - 48) ≤ bp128Bits b_out ∧
      80 ≤ 128 * (b_out - b) - 48) := by
  unfold optpfd128Bits bp128Bits
  have hb_eq : 128 * b_out = 128 * (b_out - b) + 128 * b := by
    have : b_out = (b_out - b) + b := by omega
    conv => lhs; rw [this]
    rw [Nat.mul_add]
  refine ⟨?_, ?_⟩
  · constructor <;> intro h <;> omega
  · intro he hlt hexc
    subst he
    constructor <;> omega

/-- Theorem 5.2c: Exact `OptPFD128` (16-bit packed header) vs `AdaptiveGap-16` dominance:
    - Conjunct 1: symmetric equal-skip comparison (identical `skip_bits` on both codecs,
      matching `run_probes_bcde.py` / `blind_audit_bcde_receipt.json` where both pay `+32b`
      per `W = 128` block);
    - Conjunct 2: asymmetric comparison when `AdaptiveGap-16` pays an external 32-bit `W = 128`
      skip-offset while `OptPFD128` is evaluated without external skip offset;
    - Conjuncts 3–4: strict dominance requires distinct sub-blocks (`1 ≤ e = s ≤ 8`; fails when
      exceptions cluster with `s < e`, see NC2) and `b_exc ≤ 16, b_out - b ≥ 2` or byte-aligned `b_exc`. -/
theorem optpfd128_beats_ag16_on_jumps (b b_out b_exc e s skip_bits : Nat)
    (hb : b ≤ b_out) (hs : s ≤ 8) :
    (optpfd128Bits b b_exc e + skip_bits < ag16WithSkipBits b b_out s skip_bits ↔
      e * (8 + b_exc) < 16 + 16 * s * (b_out - b)) ∧
    (optpfd128Bits b b_exc e < ag16WithSkipBits b b_out s 32 ↔
      e * (8 + b_exc) < 48 + 16 * s * (b_out - b)) ∧
    (1 ≤ e → s = e → b_exc ≤ 16 → b + 2 ≤ b_out →
      optpfd128Bits b b_exc e + skip_bits + 16 + 8 * e ≤ ag16WithSkipBits b b_out s skip_bits ∧
      optpfd128Bits b b_exc e + 48 + 8 * e ≤ ag16WithSkipBits b b_out s 32) ∧
    (1 ≤ e → s = e → b_exc = 8 * ((b_out - b + 7) / 8) → b < b_out →
      optpfd128Bits b b_exc e + skip_bits < ag16WithSkipBits b b_out s skip_bits ∧
      optpfd128Bits b b_exc e < ag16WithSkipBits b b_out s 32) := by
  have hag := ag16Bits_decomp b b_out s hb hs
  unfold ag16WithSkipBits optpfd128Bits
  rw [hag]
  refine ⟨?_, ?_, ?_, ?_⟩
  · constructor <;> intro h <;> omega
  · constructor <;> intro h <;> omega
  · intro _ hse hexc hgap
    rw [hse]
    have h1 : e * (8 + b_exc) ≤ e * 24 := Nat.mul_le_mul_left e (by omega)
    have h2 : 16 * e * 2 ≤ 16 * e * (b_out - b) := Nat.mul_le_mul_left (16 * e) (by omega)
    constructor <;> omega
  · intro _ hse hba hlt
    rw [hse, hba]
    have hd1 : 1 ≤ b_out - b := by omega
    have hceil : 8 * ((b_out - b + 7) / 8) ≤ (b_out - b) + 7 := by omega
    have hbound : 8 + 8 * ((b_out - b + 7) / 8) ≤ 16 * (b_out - b) := by omega
    have hmul : e * (8 + 8 * ((b_out - b + 7) / 8)) ≤ e * (16 * (b_out - b)) :=
      Nat.mul_le_mul_left e hbound
    have hcomm : e * (16 * (b_out - b)) = 16 * e * (b_out - b) := by
      rw [← Nat.mul_assoc, Nat.mul_comm e 16]
    constructor <;> omega
