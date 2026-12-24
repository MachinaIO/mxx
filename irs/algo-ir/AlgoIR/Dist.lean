import AlgoIR.Comp
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Probability.ProbabilityMassFunction.Constructions

/-!
# Output distributions

Two computations are interchangeable, written `c ≈ d`, when their output distributions are
equal, aborts included.
-/

namespace AlgoIR.Comp

variable {α β : Type}

/-- The uniform distribution on `n + 1` values. -/
noncomputable def uniformFin (n : ℕ) : PMF (Fin (n + 1)) :=
  PMF.ofFintype (fun _ => ((n + 1 : ℕ) : ENNReal)⁻¹) (by
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    exact ENNReal.mul_inv_cancel (by simp) (ENNReal.natCast_ne_top _))

/-- The output distribution, with `none` for abort. -/
noncomputable def dist : Comp α → PMF (Option α)
  | ret a => PMF.pure (some a)
  | abort => PMF.pure none
  | draw n k => (uniformFin n).bind fun i => (k i).dist

theorem dist_bind (c : Comp α) (k : α → Comp β) :
    (c >>= k).dist = c.dist.bind fun
      | some a => (k a).dist
      | none => PMF.pure none := by
  induction c with
  | ret a => simp [dist]
  | abort => simp [dist]
  | draw n c ih =>
    rw [draw_bind, dist, dist, PMF.bind_bind]
    exact congrArg _ (funext ih)

/-- Equality of output distributions, aborts included. -/
def Same (c d : Comp α) : Prop := c.dist = d.dist

@[inherit_doc] scoped infix:50 " ≈ " => Same

@[refl] theorem Same.refl (c : Comp α) : c ≈ c := rfl
theorem Same.symm {c d : Comp α} (h : c ≈ d) : d ≈ c := Eq.symm h
theorem Same.trans {c d e : Comp α} (h : c ≈ d) (g : d ≈ e) : c ≈ e := Eq.trans h g

theorem Same.bind {c d : Comp α} {f g : α → Comp β} (h : c ≈ d) (k : ∀ a, f a ≈ g a) :
    (c >>= f) ≈ (d >>= g) := by
  unfold Same
  rw [dist_bind, dist_bind, show c.dist = d.dist from h]
  congr 1
  funext o
  cases o with
  | none => rfl
  | some a => exact k a

theorem Same.mapM {f g : α → Comp β} (xs : List α) (h : ∀ a, f a ≈ g a) :
    xs.mapM f ≈ xs.mapM g := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    rw [List.mapM_cons, List.mapM_cons]
    exact (h x).bind fun _ => ih.bind fun _ => .refl _

theorem Same.foldlM {f g : β → α → Comp β} (xs : List α) (b : β)
    (h : ∀ b a, f b a ≈ g b a) : xs.foldlM f b ≈ xs.foldlM g b := by
  induction xs generalizing b with
  | nil => rfl
  | cons x xs ih =>
    rw [List.foldlM_cons, List.foldlM_cons]
    exact (h b x).bind ih

end AlgoIR.Comp
