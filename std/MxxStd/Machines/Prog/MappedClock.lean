import MxxStd.Machines.Pack.MapBound

namespace SigabaNeo.Tape.Prog

/-- Compare a physical tape bank to its embedded program using a read-only tape.
Every outside tape costs at most the given multiple of that tape on each sweep. -/
private def FitsOutside (e : Fin n ↪ Fin k) (i : Fin n) (R : ℕ) (l : Fin k → ℕ) :=
  ∀ t, (∀ j, e j ≠ t) → l t ≤ R * l (e i)

private theorem FitsOutside.sup {e : Fin n ↪ Fin k} {i : Fin n} {R : ℕ} {l : Fin k → ℕ}
    (h : FitsOutside e i R l) (hr : 1 ≤ R) :
    supB l ≤ R * supB (l ∘ e) := by
  apply Finset.sup_le
  intro t _
  by_cases hit : ∃ j, e j = t
  · obtain ⟨j,rfl⟩ := hit
    exact (le_supB (l ∘ e) j).trans (Nat.le_mul_of_pos_left _ hr)
  · exact (h t (fun j eq => hit ⟨j,eq⟩)).trans (Nat.mul_le_mul_left _ (le_supB (l ∘ e) i))

private theorem FitsOutside.after {e : Fin n ↪ Fin k} {i : Fin n} {R : ℕ} {l : Fin k → ℕ}
    (h : FitsOutside e i R l) (p : Prog n) (hp : p.Preserves i) :
    FitsOutside e i R ((map e p).lenBoundT l) := by
  intro t miss
  rw [lenBoundT_of_preserves _ _ (preserves_map_of_not_mem miss p),
    lenBoundT_map_apply, lenBoundT_of_preserves _ _ hp]
  exact h t miss

private theorem FitsOutside.tail {e : Fin n ↪ Fin k} {i j : Fin n} {R : ℕ} {l : Fin k → ℕ}
    (h : FitsOutside e i R l) (hne : j ≠ i) : FitsOutside e i R (tailB (e j) l) := by
  intro t miss
  simpa [tailB,Function.update_apply,Ne.symm (miss j), e.injective.eq_iff,Ne.symm hne] using h t miss

/-- Upper bound for the flattened clock of an embedded program that preserves its
reference tape. The multiplier accounts for the longest external word. -/
theorem timeBoundT_map_le_mul (e : Fin n ↪ Fin k) (i : Fin n) (R : ℕ) (hr : 1 ≤ R)
    (p : Prog n) (hp : p.Preserves i) (l : Fin k → ℕ)
    (outside : ∀ t, (∀ j, e j ≠ t) → l t ≤ R * l (e i)) :
    (map e p).timeBoundT l ≤ R * p.timeBoundT (l ∘ e) := by
  change FitsOutside e i R l at outside
  induction p generalizing l with
  | prim a =>
    simp only [map,timeBoundT,Prim.pad_map]
    have := outside.sup hr
    have := Nat.le_mul_of_pos_left a.pad hr
    have := Nat.le_mul_of_pos_left 3 hr
    simp only [Nat.mul_add,Nat.mul_left_comm R 2]
    omega
  | coin j =>
    simp only [map,timeBoundT,Nat.mul_add,Nat.mul_left_comm R 2]
    have := outside.sup hr
    have := Nat.le_mul_of_pos_left 4 hr
    omega
  | seq p q ih iq =>
    simp only [map,timeBoundT,Nat.mul_add]
    apply Nat.add_le_add (ih hp.1 l outside)
    simpa only [Function.comp_def,lenBoundT_map_comp] using iq hp.2 _ (outside.after p hp.1)
  | ifBit t p q ih iq | ifBlank t p q ih iq =>
    simp only [map,timeBoundT,Nat.mul_add,Nat.mul_one]
    exact Nat.add_le_add (max_le ((ih hp.1 l outside).trans (Nat.mul_le_mul_left _ (le_max_left ..)))
      ((iq hp.2 l outside).trans (Nat.mul_le_mul_left _ (le_max_right ..)))) hr
  | loop j b ih =>
    let f := loopStepT (e j) (map e b)
    have state (m : ℕ) : (f^[m] l) ∘ e = (loopStepT j b)^[m] (l ∘ e) := by
      induction m with
      | zero => rfl
      | succ m hi =>
        rw [Function.iterate_succ_apply',Function.iterate_succ_apply',← hi]
        exact funext fun z => by simp [f,loopStepT,Function.comp_def,lenBoundT_map_apply,tailB_comp]
    have inv (m : ℕ) : FitsOutside e i R (f^[m] l) := by
      induction m with
      | zero => exact outside
      | succ m hi =>
        rw [Function.iterate_succ_apply']
        exact (hi.tail hp.1).after b hp.2
    have round (m : ℕ) : roundTimeT (map e b).timeBoundT (e j) (f^[m] l) ≤
        R * roundTimeT b.timeBoundT j ((loopStepT j b)^[m] (l ∘ e)) := by
      rw [← state]
      simp only [roundTimeT,Nat.mul_add,Nat.mul_left_comm R 2]
      apply Nat.add_le_add
      · exact Nat.add_le_add (Nat.mul_le_mul_left _ ((inv m).sup hr)) (Nat.le_mul_of_pos_left _ hr)
      · simpa only [Function.comp_def,tailB_comp] using ih hp.2 _ ((inv m).tail hp.1)
    simp only [map,timeBoundT,Nat.mul_add,Nat.mul_one,Function.comp_apply,Nat.mul_left_comm R (l (e j))]
    apply Nat.add_le_add _ (Nat.le_mul_of_pos_left _ hr)
    apply Nat.add_le_add _ (Nat.le_mul_of_pos_left _ hr)
    apply Nat.mul_le_mul_left
    apply Finset.sup_le
    intro m hm
    exact (round m).trans (Nat.mul_le_mul_left R (Finset.le_sup (f := fun z => roundTimeT b.timeBoundT j ((loopStepT j b)^[z] (l ∘ e))) hm))

end SigabaNeo.Tape.Prog
