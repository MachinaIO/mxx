import LHObfSwitchMono

/-!
# The obfuscation's helper switching ciphertexts of the refresh step

The refreshing loop's helper LUT (`parallel_parallel_generatedRoot_103_12`, one branch per
helper automorphism `σ_k`, `k ∈ {3, 5, …, 15}`, table `[1]`, no scale) publishes branches with
`σ_k(t) b₀ + b₁ = (t, 1) G`: its coefficient loop runs once and adds `1 · σ_k(1) = 1`.
-/

set_option maxHeartbeats 4000000
set_option autoImplicit false

namespace Stage_obfuscate

open Mxx.Primitives MxxRuntime MxxExponentLut LHProof

/-- **One helper switching ciphertext**: `σ(t) b₀ + b₁ = w11 (t, 1) G` with the coefficient loop's
`w11`. -/
theorem switch_branch_helper {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 : Nat}
    {inputs : ByteArray × ExactMatrix modulus_0 8 1 1 × Unit}
    {outputs : ExactMatrix modulus_0 8 1 25 × ExactMatrix modulus_0 8 1 25 ×
      ExactMatrix modulus_0 8 1 25 × ExactMatrix modulus_0 8 1 25 × Unit}
    (h : parallel_parallel_generatedRoot_100_12 backend hashModel params i_0 i_1 inputs outputs) :
    ∃ (σt : ExactPoly modulus_0 8) (G : ExactMatrix modulus_0 8 1 25),
      ringAutomorphismRuns (MxxIR.selectInt (Int.ofNat i_1) [3, 5, 7, 9, 11, 13, 15]) inputs.2.1
        (fun _ _ ↦ σt) ∧ gadgetMatrixRuns backend 4096 25 G ∧
      ∃ (tab : Fin 1 → Int) (w11 : ExactMatrix modulus_0 8 1 1),
        (∀ k : Fin 1, scope_587 backend hashModel params i_0 i_1 k () (tab k)) ∧
        MxxIR.IterRuns (fun (i : Nat) (current next : ExactMatrix modulus_0 8 1 1) ↦
          scope_1194 backend hashModel params i_0 i_1 i
            (current, (tab, ((matrixPolynomial [1] : ExactMatrix modulus_0 8 1 1), (-1, ()))))
            next) (Int.toNat 1) 0 w11 ∧
        ∀ j : Fin 2, σt • ![outputs.1, outputs.2.1] j + ![outputs.2.2.1, outputs.2.2.2.1] j =
          (w11 0 0 * unitPair (inputs.2.1 0 0) j) • G := by
  obtain ⟨w, hb⟩ := h
  obtain ⟨-, -, -, -, -, -, -, -, -, -, -, -, haut, -, htab, -, hloop, hG, hout⟩ := hb
  refine ⟨w.w_4_0 0 0, w.w_13_0, ?_, hG, w.w_8_0, w.w_11_0, htab, hloop, fun j ↦ ?_⟩
  · have e : (fun _ _ ↦ w.w_4_0 0 0 : ExactMatrix modulus_0 8 1 1) = w.w_4_0 := by
      funext r c
      rw [Subsingleton.elim r 0, Subsingleton.elim c 0]
    rw [e]
    exact haut
  · rw [hout]
    fin_cases j
    · funext r c
      show w.w_4_0 0 0 * w.w_1_0 r c + ((matrixMulScalarLeft (matrixNeg w.w_4_0) w.w_1_0 +
          matrixMulScalarLeft (matrixMulScalarLeft w.w_11_0 inputs.2.1) w.w_13_0) r c + 0) = _
      simp only [matrixMulScalarLeft, matrixNeg, unitPair, Matrix.add_apply,
        Matrix.smul_apply, Matrix.neg_apply, smul_eq_mul, Fin.zero_eta, Matrix.cons_val_zero]
      ring
    · funext r c
      show w.w_4_0 0 0 * w.w_2_0 r c + ((matrixMulScalarLeft (matrixNeg w.w_4_0) w.w_2_0 +
          matrixMulScalarLeft w.w_11_0 w.w_13_0) r c + 0) = _
      simp only [matrixMulScalarLeft, matrixNeg, unitPair, Matrix.add_apply,
        Matrix.smul_apply, Matrix.neg_apply, smul_eq_mul, Fin.mk_one, Matrix.cons_val_one,
        Matrix.cons_val_fin_one]
      ring

/-- One iteration of the helper coefficient loop (`scope_1194`). -/
theorem helper_step {backend : MxxRuntime.BackendContext} {params : Params}
    {hashModel : MxxRuntime.HashModel} {i_0 i_1 j : Nat} {tab : Fin 1 → Int}
    {cur next : ExactMatrix modulus_0 8 1 1}
    (h : scope_1194 backend hashModel params i_0 i_1 j
      (cur, (tab, ((matrixPolynomial [1] : ExactMatrix modulus_0 8 1 1), (-1, ())))) next) :
    ∃ (hj : j < 1) (σm : ExactMatrix modulus_0 8 1 1),
      ringAutomorphismRuns (MxxIR.selectInt (Int.ofNat i_1) [3, 5, 7, 9, 11, 13, 15])
        (multiplyMonomial (matrixPolynomial [1] : ExactMatrix modulus_0 8 1 1) ((j : Int) * -1)) σm ∧
      next = cur + matrixMulScalarLeft (liftInteger (tab ⟨j, hj⟩)) σm := by
  obtain ⟨t, σm, hc⟩ := h
  obtain ⟨-, hlt, hget, -, -, haut, rfl⟩ := hc
  have hj : j < 1 := by simp at hlt; omega
  refine ⟨hj, σm, ?_, ?_⟩
  · simpa using haut
  · obtain ⟨p, hp, rfl⟩ := hget
    have e : p = ⟨j, hj⟩ := Fin.ext (by simp at hp; omega)
    subst e
    rfl

/-- The helper coefficient loop computes `1`. -/
theorem helper_coef {backend : MxxRuntime.BackendContext} {params : Params}
    {hashModel : MxxRuntime.HashModel} {i_0 i_1 : Nat} (hi : i_1 < 7) {tab : Fin 1 → Int}
    (htab : ∀ k : Fin 1, scope_587 backend hashModel params i_0 i_1 k () (tab k))
    {w11 : ExactMatrix modulus_0 8 1 1}
    (hloop : MxxIR.IterRuns (fun (i : Nat) (current next : ExactMatrix modulus_0 8 1 1) ↦
      scope_1194 backend hashModel params i_0 i_1 i
        (current, (tab, ((matrixPolynomial [1] : ExactMatrix modulus_0 8 1 1), (-1, ())))) next)
      (Int.toNat 1) 0 w11) :
    w11 0 0 = 1 := by
  have ht : tab 0 = 1 := by
    obtain ⟨-, -, h0⟩ := htab 0
    rw [h0]
    rfl
  set idx := (MxxIR.selectInt (Int.ofNat i_1) [3, 5, 7, 9, 11, 13, 15]).toNat with hidx
  let f : Nat → ExactMatrix modulus_0 8 1 1 := fun j ↦
    if hj : j < 1 then matrixMulScalarLeft (liftInteger (tab ⟨j, hj⟩))
      (ringAutomorphism idx (multiplyMonomial (matrixPolynomial [1] : ExactMatrix modulus_0 8 1 1)
        ((j : Int) * -1)))
    else 0
  have hsum := RefreshTopProof.Gen.iter_sum_gen f (fun j cur next h ↦ by
    obtain ⟨hj, σm, haut, hnext⟩ := helper_step h
    obtain ⟨-, -, -, hσ⟩ := haut
    rw [hnext, hσ]
    simp only [f, dif_pos hj, hidx]) hloop
  rw [hsum]
  have hodd : Odd idx := by
    rw [hidx]
    interval_cases i_1 <;> decide
  rw [show Int.toNat 1 = 1 from rfl, zero_add, Finset.sum_range_one]
  simp only [f, dif_pos Nat.one_pos]
  rw [matrixMulScalarLeft, ringAutomorphism_eq (by norm_num [modulus_0]) (by norm_num) idx hodd,
    matrixPolynomial_one]
  have e0 : (⟨0, Nat.one_pos⟩ : Fin 1) = 0 := rfl
  simp only [e0, ht, multiplyMonomial, liftInteger, Matrix.one_apply_eq, one_mul, map_pow,
    substitution_root, Nat.cast_zero, zero_mul]
  simp

end Stage_obfuscate
