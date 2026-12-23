import MxxStd.Examples.RegevPKE.Scheme

/-! # Statistical hiding with a uniform public key -/

namespace SigabaNeo.Examples.RegevPKE
open SigabaNeo.Lattices Cslib Cslib.Probability Matrix
open scoped ENNReal

private def splitKey (m n K : ℕ) :
    Matrix (Option (Fin n)) (Fin m) (Zq K) ≃ Public m n K where
  toFun M := (Matrix.of fun i j ↦ M (some j) i, M none)
  invFun p := Matrix.of fun j i ↦ j.elim (p.2 i) (p.1 i)
  left_inv M := by ext j i; cases j <;> rfl
  right_inv p := rfl

private def splitMask (n K : ℕ) :
    (Option (Fin n) → Zq K) ≃ Cipher n K where
  toFun w := (fun j ↦ w (some j), w none)
  invFun c j := j.elim c.2 c.1
  left_inv w := by funext j; cases j <;> rfl
  right_inv c := rfl

noncomputable def loss (m n K : ℕ) : ℝ :=
  Real.sqrt (2^((n+1)*K) * (2^m : ℝ)⁻¹) / 2

theorem loss_nonneg (m n K : ℕ) : 0 ≤ loss m n K := by unfold loss; positivity

/-- The distinguisher may keep the entire public key, including the matrix. -/
theorem masks_close {m : ℕ} (hm : 0 < m) (n K : ℕ) :
    CloseTo
      ((unif (Public m n K)).bind fun p ↦ (unif (Coins m)).map fun r ↦ (p, mask p r))
      ((unif (Public m n K)).bind fun p ↦ (unif (Cipher n K)).map (p, ·))
      (ENNReal.ofReal (loss m n K)) := by
  let : Nonempty (Fin m) := ⟨⟨0,hm⟩⟩
  have h := (closeTo_binaryHash (R := Zq K) (rr := Option (Fin n)) (mm := Fin m)).map
    (Equiv.prodCongr (splitKey m n K) (splitMask n K))
  have hc : Fintype.card (Option (Fin n) → Zq K) = 2^((n+1)*K) := by
    rw [Fintype.card_fun, ZMod.card, Fintype.card_option, Fintype.card_fin, ← pow_mul, mul_comm]
  rw [hc, Fintype.card_fin, Nat.cast_pow, Nat.cast_ofNat] at h
  unfold unif
  rw [← PMF.uniformOfFintype_map_equiv (splitKey m n K),
      ← PMF.uniformOfFintype_map_equiv (splitMask n K)]
  simp only [seededHash, PMF.map_bind, PMF.map_comp, PMF.bind_map, Function.comp_def] at h ⊢
  exact h

theorem loss_bound (κ : ℕ) :
    16 * (2:ℝ)^κ * (loss (rows κ) (dim κ) (width κ))^2 ≤ 1 := by
  unfold loss rows
  rw [div_pow, Real.sq_sqrt (by positivity), pow_add, pow_add]
  field_simp
  norm_num

end SigabaNeo.Examples.RegevPKE
