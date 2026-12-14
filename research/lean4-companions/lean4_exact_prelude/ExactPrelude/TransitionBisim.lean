/-!
# ExactPrelude.TransitionBisim
Generic Pure-`Init` deterministic transition-system & reversible undo-stack bisimulation
plus `Int`-safe invariant induction harness (zero Mathlib).
-/

namespace ExactPrelude

/-- Abstract deterministic matcher supporting push, undo-stack rollback, and pure peek. -/
structure ReversibleMatcher (State Tok Obs : Type) where
  init : State
  push : State → Tok → State
  pop : State → Option State
  peek : State → Obs
  /-- Axiom A1: `pop` is a strict left-inverse of `push`. -/
  pop_push : ∀ s t, pop (push s t) = some s

/-- Apply a token list sequentially. -/
def applyTokens {State Tok Obs : Type} (M : ReversibleMatcher State Tok Obs)
    (s : State) : List Tok → State
  | [] => s
  | t :: ts => applyTokens M (M.push s t) ts

/-- Apply `k` consecutive `pop` operations. -/
def rollbackN {State Tok Obs : Type} (M : ReversibleMatcher State Tok Obs)
    (s : State) : Nat → Option State
  | 0 => some s
  | k + 1 =>
      match M.pop s with
      | none => none
      | some s' => rollbackN M s' k

/-- Exact rollback cancellation: pushing `ts` and rolling back `ts.length` steps restores `s`. -/
theorem rollbackN_applyTokens {State Tok Obs : Type}
    (M : ReversibleMatcher State Tok Obs) :
    ∀ (ts : List Tok) (s : State), rollbackN M (applyTokens M s ts) ts.length = some s
  | [], s => rfl
  | t :: ts, s => by
      have ih := rollbackN_applyTokens M ts (M.push s t)
      -- Push `t` then `ts`, so `rollbackN ... (ts.length + 1)` peels `ts` then `t`!
      -- Wait: `rollbackN` pops `ts.length` from the top (`ts` last) first, then pops `t`!
      -- Let's prove via `rollbackN_add`!
      have hadd : ∀ (a b : Nat) (st st1 st2 : State),
          rollbackN M st a = some st1 → rollbackN M st1 b = some st2 →
          rollbackN M st (a + b) = some st2 := by
        intro a
        induction a with
        | zero =>
            intro b st st1 st2 h1 h2
            simp [rollbackN] at h1
            subst h1
            simpa [Nat.zero_add] using h2
        | succ a' iha =>
            intro b st st1 st2 h1 h2
            rw [Nat.succ_add]
            unfold rollbackN at h1 ⊢
            cases hpop : M.pop st with
            | none => simp [hpop] at h1
            | some sp =>
                simp [hpop] at h1
                exact iha b sp st1 st2 h1 h2
      have hstep : rollbackN M (M.push s t) 1 = some s := by
        simp [rollbackN, M.pop_push]
      simpa [applyTokens, List.length] using hadd ts.length 1 (applyTokens M (M.push s t) ts) (M.push s t) s ih hstep

/-- Generic `Int`-safe discrete transition invariant induction harness (avoids `Nat.sub` underflow). -/
theorem invariant_induction {S Act : Type} (Inv : S → Prop) (step : S → Act → S)
    (hstep : ∀ s a, Inv s → Inv (step s a)) :
    ∀ (tr : List Act) (s : S), Inv s → Inv (tr.foldl step s)
  | [], _, hs => hs
  | a :: tr, s, hs => invariant_induction Inv step hstep tr (step s a) (hstep s a hs)

end ExactPrelude
