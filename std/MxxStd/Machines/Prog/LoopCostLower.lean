import MxxStd.Machines.Prog.Frame

/-! Lower bounds on the clock charged for a counted loop, from its first round. -/

namespace SigabaNeo.Tape

private theorem count_mul_first (a : ℕ) (f : ℕ → ℕ) :
    a * f 0 ≤ a * ((Finset.range a).sup f + 1) + 2 := by
  cases a with
  | zero => simp
  | succ n =>
    have h := Finset.le_sup (f := f) (Finset.mem_range.mpr (Nat.succ_pos n))
    exact (Nat.mul_le_mul_left _ (h.trans (Nat.le_succ _))).trans (Nat.le_add_right ..)

/-- A plain loop charges its counter length times at least the cost of the first round. -/
theorem Prog.loop_entry_lower {k} (i : Fin k) (body : Prog k) (l : Fin k → ℕ) :
    l i * roundTimeT (timeBoundT body) i l ≤ timeBoundT (.loop i body) l := by
  simpa only [timeBoundT,Function.iterate_zero, id_eq] using
    count_mul_first (l i) (fun j => roundTimeT (timeBoundT body) i ((loopStepT i body)^[j] l))

/-- The same lower bound applies to loops in framed programs. -/
theorem XProg.loop_entry_lower {k} (i : Fin k) (body : XProg k) (l : Fin k → ℕ) :
    l i * Prog.roundTimeT (timeBoundT body) i l ≤ timeBoundT (.loop i body) l := by
  simpa only [timeBoundT,Function.iterate_zero,id_eq] using
    count_mul_first (l i) (fun j => Prog.roundTimeT (timeBoundT body) i ((loopStepT i body)^[j] l))

/-- The scan in the first round alone charges quadratic time in the initial counter length. -/
theorem XProg.loop_square_lower {k} (i : Fin k) (body : XProg k) (l : Fin k → ℕ) :
    (l i)^2 ≤ timeBoundT (.loop i body) l := by
  rw [pow_two]
  apply (Nat.mul_le_mul_left _ _).trans (loop_entry_lower i body l)
  unfold Prog.roundTimeT
  have h := le_supB l i
  omega

end SigabaNeo.Tape
