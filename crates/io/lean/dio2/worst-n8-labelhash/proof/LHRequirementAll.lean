import LHRequirement

/-!
# Every PRF selector table of the requirement is pairwise one-hot

`Requirement_0` checks every PBC bucket's selector pair of all eight PRF stage tables (the refresh
step's `input_12`, `input_13`, `input_8`, `input_9`, `input_6`, `input_7`, the last step's `input_10`,
`input_11`); a true requirement gives all these sums (`req_all`).
-/

set_option autoImplicit false
set_option maxHeartbeats 4000000

namespace LHProof

/-- `req_pair_sum` for a table of any size. -/
theorem req_pair_sumM {M : Nat} {f : Nat → Int → Int → Prop} {table : Fin M → Int} {idx : Nat → Int} {s : Int}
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

theorem req_all {params : Requirement_0.Params}
    {inputs : (Fin 176000 → Int) × (Fin 176000 → Int) × (Fin 32 → Int) × (Fin 32 → Int) ×
      (Fin 35200 → Int) × (Fin 35200 → Int) × (Fin 32 → Int) × (Fin 32 → Int) × Unit}
    (h : Requirement_0.generatedRoot params inputs true) :
    (∀ i : Nat, i < 88000 → familyAtInt inputs.1 (2 * (i : Int)) + familyAtInt inputs.1 (2 * (i : Int) + 1) = 1) ∧
    (∀ i : Nat, i < 88000 → familyAtInt inputs.2.1 (2 * (i : Int)) + familyAtInt inputs.2.1 (2 * (i : Int) + 1) = 1) ∧
    (∀ i : Nat, i < 16 → familyAtInt inputs.2.2.1 (2 * (i : Int)) + familyAtInt inputs.2.2.1 (2 * (i : Int) + 1) = 1) ∧
    (∀ i : Nat, i < 16 → familyAtInt inputs.2.2.2.1 (2 * (i : Int)) + familyAtInt inputs.2.2.2.1 (2 * (i : Int) + 1) = 1) ∧
    (∀ i : Nat, i < 17600 → familyAtInt inputs.2.2.2.2.1 (2 * (i : Int)) + familyAtInt inputs.2.2.2.2.1 (2 * (i : Int) + 1) = 1) ∧
    (∀ i : Nat, i < 17600 → familyAtInt inputs.2.2.2.2.2.1 (2 * (i : Int)) + familyAtInt inputs.2.2.2.2.2.1 (2 * (i : Int) + 1) = 1) ∧
    (∀ i : Nat, i < 16 → familyAtInt inputs.2.2.2.2.2.2.1 (2 * (i : Int)) + familyAtInt inputs.2.2.2.2.2.2.1 (2 * (i : Int) + 1) = 1) ∧
    (∀ i : Nat, i < 16 → familyAtInt inputs.2.2.2.2.2.2.2.1 (2 * (i : Int)) + familyAtInt inputs.2.2.2.2.2.2.2.1 (2 * (i : Int) + 1) = 1) := by
  obtain ⟨w, hb⟩ := h
  obtain ⟨-, h2, -, h4, -, h6, -, h8, -, h10, -, h12, -, h14, -, h16, hout⟩ := hb
  have inv2 : ∀ (table : Fin 176000 → Int) {init final : Bool}
      (hl : MxxIR.IterRuns (fun (i : Nat) (current next : Bool) =>
        Requirement_0.sequential_generatedRoot_2 params i (current, (table, ())) next)
        (Int.toNat 88000) init final),
      final = true → init = true ∧ ∀ i : Nat, i < 88000 →
        familyAtInt table (2 * (i : Int)) + familyAtInt table (2 * (i : Int) + 1) = 1 := by
    intro table init final hl
    refine iterRuns_bounded (N := 88000)
      (P := fun k st ↦ st = true → init = true ∧ ∀ i : Nat, i < k →
        familyAtInt table (2 * (i : Int)) + familyAtInt table (2 * (i : Int) + 1) = 1)
      (fun h ↦ ⟨h, fun _ hi ↦ absurd hi (Nat.not_lt_zero _)⟩)
      (fun k cur next _ hP hb ↦ ?_) hl le_rfl
    obtain ⟨wit, -, hl2, hnext⟩ := hb
    intro hn
    have hs := req_pair_sumM (idx := fun j ↦ Int.ofNat k * 2 + Int.ofNat j) (fun j c n hb ↦ by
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
  have inv4 : ∀ (table : Fin 176000 → Int) {init final : Bool}
      (hl : MxxIR.IterRuns (fun (i : Nat) (current next : Bool) =>
        Requirement_0.sequential_generatedRoot_4 params i (current, (table, ())) next)
        (Int.toNat 88000) init final),
      final = true → init = true ∧ ∀ i : Nat, i < 88000 →
        familyAtInt table (2 * (i : Int)) + familyAtInt table (2 * (i : Int) + 1) = 1 := by
    intro table init final hl
    refine iterRuns_bounded (N := 88000)
      (P := fun k st ↦ st = true → init = true ∧ ∀ i : Nat, i < k →
        familyAtInt table (2 * (i : Int)) + familyAtInt table (2 * (i : Int) + 1) = 1)
      (fun h ↦ ⟨h, fun _ hi ↦ absurd hi (Nat.not_lt_zero _)⟩)
      (fun k cur next _ hP hb ↦ ?_) hl le_rfl
    obtain ⟨wit, -, hl2, hnext⟩ := hb
    intro hn
    have hs := req_pair_sumM (idx := fun j ↦ Int.ofNat k * 2 + Int.ofNat j) (fun j c n hb ↦ by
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
  have inv6 : ∀ (table : Fin 32 → Int) {init final : Bool}
      (hl : MxxIR.IterRuns (fun (i : Nat) (current next : Bool) =>
        Requirement_0.sequential_generatedRoot_6 params i (current, (table, ())) next)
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
    have hs := req_pair_sumM (idx := fun j ↦ Int.ofNat k * 2 + Int.ofNat j) (fun j c n hb ↦ by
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
  have inv8 : ∀ (table : Fin 32 → Int) {init final : Bool}
      (hl : MxxIR.IterRuns (fun (i : Nat) (current next : Bool) =>
        Requirement_0.sequential_generatedRoot_8 params i (current, (table, ())) next)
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
    have hs := req_pair_sumM (idx := fun j ↦ Int.ofNat k * 2 + Int.ofNat j) (fun j c n hb ↦ by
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
  have inv10 : ∀ (table : Fin 35200 → Int) {init final : Bool}
      (hl : MxxIR.IterRuns (fun (i : Nat) (current next : Bool) =>
        Requirement_0.sequential_generatedRoot_10 params i (current, (table, ())) next)
        (Int.toNat 17600) init final),
      final = true → init = true ∧ ∀ i : Nat, i < 17600 →
        familyAtInt table (2 * (i : Int)) + familyAtInt table (2 * (i : Int) + 1) = 1 := by
    intro table init final hl
    refine iterRuns_bounded (N := 17600)
      (P := fun k st ↦ st = true → init = true ∧ ∀ i : Nat, i < k →
        familyAtInt table (2 * (i : Int)) + familyAtInt table (2 * (i : Int) + 1) = 1)
      (fun h ↦ ⟨h, fun _ hi ↦ absurd hi (Nat.not_lt_zero _)⟩)
      (fun k cur next _ hP hb ↦ ?_) hl le_rfl
    obtain ⟨wit, -, hl2, hnext⟩ := hb
    intro hn
    have hs := req_pair_sumM (idx := fun j ↦ Int.ofNat k * 2 + Int.ofNat j) (fun j c n hb ↦ by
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
  have inv12 : ∀ (table : Fin 35200 → Int) {init final : Bool}
      (hl : MxxIR.IterRuns (fun (i : Nat) (current next : Bool) =>
        Requirement_0.sequential_generatedRoot_12 params i (current, (table, ())) next)
        (Int.toNat 17600) init final),
      final = true → init = true ∧ ∀ i : Nat, i < 17600 →
        familyAtInt table (2 * (i : Int)) + familyAtInt table (2 * (i : Int) + 1) = 1 := by
    intro table init final hl
    refine iterRuns_bounded (N := 17600)
      (P := fun k st ↦ st = true → init = true ∧ ∀ i : Nat, i < k →
        familyAtInt table (2 * (i : Int)) + familyAtInt table (2 * (i : Int) + 1) = 1)
      (fun h ↦ ⟨h, fun _ hi ↦ absurd hi (Nat.not_lt_zero _)⟩)
      (fun k cur next _ hP hb ↦ ?_) hl le_rfl
    obtain ⟨wit, -, hl2, hnext⟩ := hb
    intro hn
    have hs := req_pair_sumM (idx := fun j ↦ Int.ofNat k * 2 + Int.ofNat j) (fun j c n hb ↦ by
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
  have inv14 : ∀ (table : Fin 32 → Int) {init final : Bool}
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
    have hs := req_pair_sumM (idx := fun j ↦ Int.ofNat k * 2 + Int.ofNat j) (fun j c n hb ↦ by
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
    have hs := req_pair_sumM (idx := fun j ↦ Int.ofNat k * 2 + Int.ofNat j) (fun j c n hb ↦ by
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
  obtain ⟨t14, c16⟩ := inv16 _ h16 hout.symm
  obtain ⟨t12, c14⟩ := inv14 _ h14 t14
  obtain ⟨t10, c12⟩ := inv12 _ h12 t12
  obtain ⟨t8, c10⟩ := inv10 _ h10 t10
  obtain ⟨t6, c8⟩ := inv8 _ h8 t8
  obtain ⟨t4, c6⟩ := inv6 _ h6 t6
  obtain ⟨t2, c4⟩ := inv4 _ h4 t4
  obtain ⟨-, c2⟩ := inv2 _ h2 t2
  exact ⟨c2, c4, c6, c8, c10, c12, c14, c16⟩

end LHProof
