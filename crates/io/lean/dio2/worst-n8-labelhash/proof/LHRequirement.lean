import Requirement_0
import LHSite

/-!
# The PRF selector requirement

`Requirement_0` checks that every PBC bucket's selector pair of the two PRF stage tables
(`input_10`, `input_11`) sums to one; a true requirement gives these sums (`req_selectors`).
-/

set_option autoImplicit false
set_option maxHeartbeats 1000000

namespace LHProof

/-- The two members of selector pair `i` of a table, summed by a requirement step's inner loop. -/
theorem req_pair_sum {f : Nat → Int → Int → Prop} {table : Fin 32 → Int} {idx : Nat → Int} {s : Int}
    (hstep : ∀ k cur next, f k cur next → ∃ v,
      MxxRuntime.familyGetDynamic table (idx k) v ∧ next = cur + v)
    (hloop : MxxIR.IterRuns f (Int.toNat 2) 0 s) :
    s = familyAtInt table (idx 0) + familyAtInt table (idx 1) := by
  obtain ⟨c1, h1, h2⟩ := MxxIR.IterRuns.step_of_succ hloop
  obtain ⟨c0, h0, h1'⟩ := MxxIR.IterRuns.step_of_succ h1
  cases h0
  obtain ⟨v0, hv0, rfl⟩ := hstep 0 _ _ h1'
  obtain ⟨v1, hv1, rfl⟩ := hstep 1 _ _ h2
  rw [familyGetDynamic_at hv0, familyGetDynamic_at hv1]
  simp

/-- **The PRF selector pairs are one-hot**: a true requirement makes every pair `i < 16` of the
stage tables sum to one. -/
theorem req_selectors {params : Requirement_0.Params}
    {inputs : (Fin 176000 → Int) × (Fin 176000 → Int) × (Fin 32 → Int) × (Fin 32 → Int) ×
      (Fin 35200 → Int) × (Fin 35200 → Int) × (Fin 32 → Int) × (Fin 32 → Int) × Unit}
    (h : Requirement_0.generatedRoot params inputs true) :
    ∀ i : Nat, i < 16 →
      familyAtInt inputs.2.2.2.2.2.2.1 (2 * (i : Int)) +
          familyAtInt inputs.2.2.2.2.2.2.1 (2 * (i : Int) + 1) = 1 ∧
        familyAtInt inputs.2.2.2.2.2.2.2.1 (2 * (i : Int)) +
          familyAtInt inputs.2.2.2.2.2.2.2.1 (2 * (i : Int) + 1) = 1 := by
  obtain ⟨w, hb⟩ := h
  obtain ⟨-, -, -, -, -, -, -, -, -, -, -, -, -, h14, -, h16, hout⟩ := hb
  -- A requirement step: a true next state needs a true current state and a pair sum of one.
  have inv : ∀ (table : Fin 32 → Int) {init final : Bool}
      (hl : MxxIR.IterRuns (fun (i : Nat) (current next : Bool) =>
        Requirement_0.sequential_generatedRoot_14 params i (current, (table, ())) next)
        (Int.toNat 16) init final),
      final = true → init = true ∧ ∀ i : Nat, i < 16 →
        familyAtInt table (2 * (i : Int)) + familyAtInt table (2 * (i : Int) + 1) = 1 := by
    intro table init final hl
    refine iterRuns_bounded (N := 16)
      (P := fun k st ↦ st = true → init = true ∧ ∀ i : Nat, i < k →
        familyAtInt table (2 * (i : Int)) + familyAtInt table (2 * (i : Int) + 1) = 1)
      (fun h ↦ ⟨h, fun _ hi ↦ absurd hi (Nat.not_lt_zero _)⟩)
      (fun k cur next _ hP hb ↦ ?_) hl le_rfl
    obtain ⟨wit, -, hl2, hnext⟩ := hb
    intro hn
    have hs := req_pair_sum (idx := fun j ↦ Int.ofNat k * 2 + Int.ofNat j) (fun j c n hb ↦ by
      obtain ⟨v, -, -, hv, rfl⟩ := hb
      exact ⟨v, hv, rfl⟩) hl2
    have e0 : Int.ofNat k * 2 + Int.ofNat 0 = 2 * (k : Int) := by simp; ring
    have e1 : Int.ofNat k * 2 + Int.ofNat 1 = 2 * (k : Int) + 1 := by simp; ring
    simp only [e0, e1] at hs
    rw [hn] at hnext
    have hc : cur = true ∧ wit.w_5_0 = 1 := by
      revert hnext
      cases cur <;> by_cases e : wit.w_5_0 = 1 <;> simp [e]
    obtain ⟨hc, h1⟩ := hc
    obtain ⟨hinit, hall⟩ := hP hc
    refine ⟨hinit, fun i hi ↦ ?_⟩
    rcases Nat.lt_succ_iff_lt_or_eq.mp hi with hi | rfl
    · exact hall i hi
    · rw [← hs, h1]
  have inv16 : ∀ (table : Fin 32 → Int) {init final : Bool}
      (hl : MxxIR.IterRuns (fun (i : Nat) (current next : Bool) =>
        Requirement_0.sequential_generatedRoot_16 params i (current, (table, ())) next)
        (Int.toNat 16) init final),
      final = true → init = true ∧ ∀ i : Nat, i < 16 →
        familyAtInt table (2 * (i : Int)) + familyAtInt table (2 * (i : Int) + 1) = 1 := by
    intro table init final hl
    refine iterRuns_bounded (N := 16)
      (P := fun k st ↦ st = true → init = true ∧ ∀ i : Nat, i < k →
        familyAtInt table (2 * (i : Int)) + familyAtInt table (2 * (i : Int) + 1) = 1)
      (fun h ↦ ⟨h, fun _ hi ↦ absurd hi (Nat.not_lt_zero _)⟩)
      (fun k cur next _ hP hb ↦ ?_) hl le_rfl
    obtain ⟨wit, -, hl2, hnext⟩ := hb
    intro hn
    have hs := req_pair_sum (idx := fun j ↦ Int.ofNat k * 2 + Int.ofNat j) (fun j c n hb ↦ by
      obtain ⟨v, -, -, hv, rfl⟩ := hb
      exact ⟨v, hv, rfl⟩) hl2
    have e0 : Int.ofNat k * 2 + Int.ofNat 0 = 2 * (k : Int) := by simp; ring
    have e1 : Int.ofNat k * 2 + Int.ofNat 1 = 2 * (k : Int) + 1 := by simp; ring
    simp only [e0, e1] at hs
    rw [hn] at hnext
    have hc : cur = true ∧ wit.w_5_0 = 1 := by
      revert hnext
      cases cur <;> by_cases e : wit.w_5_0 = 1 <;> simp [e]
    obtain ⟨hc, h1⟩ := hc
    obtain ⟨hinit, hall⟩ := hP hc
    refine ⟨hinit, fun i hi ↦ ?_⟩
    rcases Nat.lt_succ_iff_lt_or_eq.mp hi with hi | rfl
    · exact hall i hi
    · rw [← hs, h1]
  obtain ⟨h14t, h16c⟩ := inv16 _ h16 hout.symm
  obtain ⟨-, h14c⟩ := inv _ h14 h14t
  exact fun i hi ↦ ⟨h14c i hi, h16c i hi⟩

end LHProof
