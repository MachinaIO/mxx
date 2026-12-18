import Ideal

/-!
# The exported ideal functionality of the label-hash DIO2 claim

`Ideal.generatedRoot` runs the streaming function: from the initial state, step `i` reads the
row `i` of the flattened state table (`table (4 i + j)`) at the state plus the two chunk bits of
step `i`. `ideal_step` is one step; `ideal_value` the exported two-step run.
-/

namespace LHProof

/-- The table entry step `i` reads at a natural index below four. -/
def idealEntry (table : Fin 8 → Int) (step : Fin 2) (index : Fin 4) : Int :=
  table ⟨4 * step.val + index.val, by omega⟩

/-- One exported ideal step reads the table row of its step at state plus both chunk bits. -/
theorem ideal_step {params : Ideal.Params} {step : Nat} {state next : Int}
    {table : Fin 8 → Int} {first second : Fin 2 → Int}
    (hrun : Ideal.sequential_generatedRoot_4 params step (state, (table, (first, (second, ())))) next) :
    ∃ (hstep : step < 2) (index : Fin 4),
      (index.val : Int) = state + first ⟨step, hstep⟩ + second ⟨step, hstep⟩ ∧
      next = idealEntry table ⟨step, hstep⟩ index := by
  obtain ⟨witness, hbody⟩ := hrun
  simp only [Ideal.sequential_generatedRoot_4.body,
    Ideal.sequential_generatedRoot_4.constraints_0, Ideal.parallel_sequential_generatedRoot_4_2,
    Ideal.parallel_sequential_generatedRoot_4_2.constraints_0] at hbody
  obtain ⟨-, hrow, -, hlt, ⟨p1, hp1, hfirst⟩, -, -, ⟨p2, hp2, hsecond⟩, -, -,
    ⟨p3, hp3, hselected⟩, hout⟩ := hbody
  have hstep : step < 2 := by simp only [Int.ofNat_eq_natCast] at hlt; omega
  have h1 : p1 = ⟨step, hstep⟩ :=
    Fin.ext (by show p1.val = step; simp only [Int.ofNat_eq_natCast] at hp1; omega)
  have h2 : p2 = ⟨step, hstep⟩ :=
    Fin.ext (by show p2.val = step; simp only [Int.ofNat_eq_natCast] at hp2; omega)
  subst h1 h2
  refine ⟨hstep, p3, ?_, ?_⟩
  · rw [hp3, hfirst, hsecond]
    ring
  · obtain ⟨entry, -, -, ⟨p4, hp4, hentry⟩, hw⟩ := hrow p3
    rw [hout, hselected, hw, hentry]
    simp only [idealEntry]
    congr 1
    apply Fin.ext
    show p4.val = 4 * step + p3.val
    simp only [Int.ofNat_eq_natCast] at hp4
    omega

/-- The exported two-step ideal run. -/
theorem ideal_value {params : Ideal.Params} {initial : Int} {table : Fin 8 → Int}
    {first second : Fin 2 → Int} {output : Int}
    (hrun : Ideal.generatedRoot params (initial, (table, (first, (second, ())))) output) :
    ∃ (index0 index1 : Fin 4),
      (index0.val : Int) = initial + first 0 + second 0 ∧
      (index1.val : Int) = idealEntry table 0 index0 + first 1 + second 1 ∧
      output = idealEntry table 1 index1 := by
  obtain ⟨witness, -, hiter, hout⟩ := hrun
  have htwo : Int.toNat (2 : Int) = 1 + 1 := rfl
  rw [htwo] at hiter
  obtain ⟨middle, hfirstRuns, hsecond⟩ := MxxIR.IterRuns.step_of_succ hiter
  obtain ⟨start, hzero, hfirst⟩ := MxxIR.IterRuns.step_of_succ hfirstRuns
  cases hzero
  simp only at hfirst hsecond
  obtain ⟨hs0, index0, h0, hmiddle⟩ := ideal_step hfirst
  obtain ⟨hs1, index1, h1, hfinal⟩ := ideal_step hsecond
  refine ⟨index0, index1, h0, ?_, ?_⟩
  · rw [h1, hmiddle]
    rfl
  · rw [hout, hfinal]
    rfl

end LHProof
