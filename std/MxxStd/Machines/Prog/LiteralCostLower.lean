import MxxStd.Machines.Prog.SampleTime
import MxxStd.Machines.Prog.LoopCostLower

/-! Lower bounds on the static length and clock of unary literal construction. -/
namespace SigabaNeo.Tape.XProg

open SigabaNeo.Tape.Prog

theorem iterate_add_one_at {k : ℕ} (t : Fin k) (g : (Fin k → ℕ) → (Fin k → ℕ))
    (hg : ∀ ℓ', g ℓ' t = ℓ' t + 1) : ∀ (j : ℕ) (ℓ : Fin k → ℕ), (g^[j] ℓ) t = ℓ t + j
  | 0, ℓ => rfl
  | j + 1, ℓ => by
    rw [Function.iterate_succ_apply', hg, iterate_add_one_at t g hg j ℓ]
    omega

/-- **Doubling doubles the bound** of `t`. -/
theorem dblP_bound_ge {k : ℕ} {t c : Fin k} (hct : c ≠ t) (ℓ : Fin k → ℕ) :
    2 * ℓ t ≤ XProg.lenBoundT (dblP t c) ℓ t := by
  set ℓ1 : Fin k → ℕ := Function.update ℓ c (ℓ t) with hℓ1
  set g : (Fin k → ℕ) → (Fin k → ℕ) := fun ℓ' => XProg.lenBoundT (bitAp t false) (tailB c ℓ')
  have e : XProg.lenBoundT (dblP t c) ℓ = iterSupT g (ℓ1 c) ℓ1 := rfl
  have hg : ∀ ℓ', g ℓ' t = ℓ' t + 1 := fun ℓ' => by
    show Prim.lenT (.snoc t false) (tailB c ℓ') t = _
    simp only [Prim.lenT, Function.update_self, tailB, Function.update_of_ne hct.symm]
  have h := le_iterSupT g (n := ℓ1 c) (j := ℓ1 c) le_rfl ℓ1 t
  rw [iterate_add_one_at t g hg] at h
  have h1 : ℓ1 t = ℓ t := by simp [hℓ1, Function.update_of_ne hct.symm]
  have h2 : ℓ1 c = ℓ t := by simp [hℓ1]
  rw [e]
  calc 2 * ℓ t = ℓ1 t + ℓ1 c := by rw [h1, h2]; ring
    _ ≤ _ := h

/-- **`natP` builds at least `n`** on `t` (statically). -/
theorem natP_bound_ge {k : ℕ} {t c : Fin k} (hct : c ≠ t) :
    ∀ (n : ℕ) (ℓ : Fin k → ℕ), n ≤ XProg.lenBoundT (natP t c n) ℓ t
  | 0, _ => Nat.zero_le _
  | n + 1, ℓ => by
    have ih := natP_bound_ge hct ((n + 1) / 2)
    rw [natP]
    split_ifs with h
    · show n + 1 ≤ XProg.lenBoundT (dblP t c) (XProg.lenBoundT (natP t c ((n + 1) / 2)) ℓ) t
      have := dblP_bound_ge hct (XProg.lenBoundT (natP t c ((n + 1) / 2)) ℓ)
      have := ih ℓ
      omega
    · show n + 1 ≤ Prim.lenT (.snoc t false)
        (XProg.lenBoundT (dblP t c) (XProg.lenBoundT (natP t c ((n + 1) / 2)) ℓ)) t
      simp only [Prim.lenT, Function.update_self]
      have := dblP_bound_ge hct (XProg.lenBoundT (natP t c ((n + 1) / 2)) ℓ)
      have := ih ℓ
      omega

/-- The last doubling scans a counter whose length is at least half the literal. -/
theorem natP_clock_lower {k : ℕ} {t c : Fin k} (hct : c ≠ t) (v : ℕ) (l : Fin k → ℕ) :
    (v / 2)^2 ≤ timeBoundT (natP t c v) l := by
  cases v with
  | zero => simp
  | succ v =>
    let m := (v+1)/2
    let a := lenBoundT (natP t c m) l
    let b := lenBoundT (.prog (.prim (.copy c t))) a
    have h : m ≤ b c := by
      simpa only [b, lenBoundT, Prog.lenBoundT, Prim.lenT, Function.update_self] using
        natP_bound_ge hct m l
    have hd : m^2 ≤ timeBoundT (dblP t c) a :=
      ((Nat.pow_le_pow_left h 2).trans (loop_square_lower c (bitAp t false) b)).trans
        (Nat.le_add_left _ _)
    rw [natP]
    split_ifs <;> simp only [timeBoundT] <;> dsimp only [a,m] at hd <;> omega

end SigabaNeo.Tape.XProg
