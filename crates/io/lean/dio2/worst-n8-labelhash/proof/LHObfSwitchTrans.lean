import LHObfLast

/-!
# The switching ciphertexts of the refresh transition LUT `r7`

`LHObfLast`'s transition-LUT proofs for the refreshing loop's branch scope
`parallel_parallel_generatedRoot_103_7` (four branches, table read from the step data).
-/

set_option maxHeartbeats 4000000
set_option autoImplicit false

namespace Stage_obfuscate

open Mxx.Primitives MxxRuntime MxxExponentLut LHProof

/-- **One switching ciphertext branch of the refresh transition LUT `r7`** (`σ(t) b₀ + b₁ = C (t, 1) G`, with
`C` the branch coefficient `4⁻¹ c` of the exported coefficient loop). -/
theorem switch_branch_r7 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 : Nat}
    {inputs : ByteArray × ExactMatrix modulus_0 8 1 1 × (Fin 4 → Int) × Unit}
    {outputs : ExactMatrix modulus_0 8 1 25 × ExactMatrix modulus_0 8 1 25 ×
      ExactMatrix modulus_0 8 1 25 × ExactMatrix modulus_0 8 1 25 × Unit}
    (h : parallel_parallel_generatedRoot_100_7 backend hashModel params i_0 i_1 inputs outputs) :
    ∃ (σt C : ExactPoly modulus_0 8) (G : ExactMatrix modulus_0 8 1 25),
      ringAutomorphismRuns (MxxIR.selectInt (Int.ofNat i_1) [1, 3, 5, 15]) inputs.2.1
        (fun _ _ ↦ σt) ∧ gadgetMatrixRuns backend 4096 25 G ∧
      (∀ j : Fin 2, σt • ![outputs.1, outputs.2.1] j + ![outputs.2.2.1, outputs.2.2.2.1] j =
        (C * unitPair (inputs.2.1 0 0) j) • G) ∧
      ∃ w9 : ExactMatrix modulus_0 8 1 1, MxxIR.IterRuns (fun (i : Nat) (current next : ExactMatrix modulus_0 8 1 1) ↦
        scope_1189 backend hashModel params i_0 i_1 i (current, (inputs.2.2.1, ())) next) (Int.toNat 4) 0 w9 ∧
        C = (1356938545745524308187737599098762797340022013559604731140326430414605958745 :
          ExactPoly modulus_0 8) * w9 0 0 := by
  obtain ⟨w, hb⟩ := h
  obtain ⟨-, -, -, -, -, -, -, -, -, -, -, -, haut, -, hloop, hG, hreb, hout⟩ := hb
  have hG' : w.w_13_0 = w.w_12_0 := by
    rw [centeredRebaseRuns_reduce hreb]
    funext r c
    exact reducePoly_centeredIntLift (by norm_num [modulus_0]) (by norm_num) _
  refine ⟨w.w_4_0 0 0, (1356938545745524308187737599098762797340022013559604731140326430414605958745 :
    ExactPoly modulus_0 8) * w.w_9_0 0 0, w.w_12_0, ?_, hG, fun j ↦ ?_, w.w_9_0, hloop, rfl⟩
  · have e : (fun _ _ ↦ w.w_4_0 0 0 : ExactMatrix modulus_0 8 1 1) = w.w_4_0 := by
      funext r c
      rw [Subsingleton.elim r 0, Subsingleton.elim c 0]
    rw [e]
    exact haut
  · rw [hout, hG']
    fin_cases j
    · funext r c
      show w.w_4_0 0 0 * w.w_1_0 r c + ((matrixMulScalarLeft (matrixNeg w.w_4_0) w.w_1_0 +
          matrixMulScalarLeft (matrixMulScalarLeft (matrixScale
            1356938545745524308187737599098762797340022013559604731140326430414605958745 w.w_9_0)
            inputs.2.1) w.w_12_0) r c + 0) = _
      simp only [matrixMulScalarLeft, matrixNeg, matrixScale, unitPair, Matrix.add_apply,
        Matrix.smul_apply, Matrix.neg_apply, smul_eq_mul, Fin.zero_eta, Matrix.cons_val_zero]
      ring
    · funext r c
      show w.w_4_0 0 0 * w.w_2_0 r c + ((matrixMulScalarLeft (matrixNeg w.w_4_0) w.w_2_0 +
          matrixMulScalarLeft (matrixScale
            1356938545745524308187737599098762797340022013559604731140326430414605958745 w.w_9_0)
            w.w_12_0) r c + 0) = _
      simp only [matrixMulScalarLeft, matrixNeg, matrixScale, unitPair, Matrix.add_apply,
        Matrix.smul_apply, Matrix.neg_apply, smul_eq_mul, Fin.mk_one, Matrix.cons_val_one,
        Matrix.cons_val_fin_one]
      ring

/-- One iteration of the coefficient loop of the refresh transition LUT `r7` (`scope_1189`): term `j` adds
`X^(2 T_j) σ(X^(2 (16 - j)))`. -/
theorem coef_step_r7 {backend : MxxRuntime.BackendContext} {params : Params} {hashModel : MxxRuntime.HashModel}
    {i_0 i_1 j : Nat} {tab : Fin 4 → Int} {cur next : ExactMatrix modulus_0 8 1 1}
    (h : scope_1189 backend hashModel params i_0 i_1 j (cur, (tab, ())) next) :
    ∃ (hj : j < 4) (σm : ExactMatrix modulus_0 8 1 1),
      ringAutomorphismRuns (MxxIR.selectInt (Int.ofNat i_1) [1, 3, 5, 15])
        (multiplyMonomial (1 : ExactMatrix modulus_0 8 1 1) ((16 - (j : Int)) * 2)) σm ∧
      next = cur + matrixMulScalarLeft
        (multiplyMonomial (1 : ExactMatrix modulus_0 8 1 1) (tab ⟨j, hj⟩ * 2)) σm := by
  obtain ⟨t, σm, hc⟩ := h
  obtain ⟨-, hlt, hget, -, -, haut, rfl⟩ := hc
  have hj : j < 4 := by simp at hlt; omega
  refine ⟨hj, σm, ?_, ?_⟩
  · simpa using haut
  · obtain ⟨p, hp, rfl⟩ := hget
    have e : p = ⟨j, hj⟩ := Fin.ext (by simp at hp; omega)
    subst e
    rfl

/-- The coefficient sum of the refresh transition LUT `r7`'s branch `k`: the loop adds
`X^(2 T_j) σ_k(X^(2 (16 - j)))`, which is `X^(2 T_j) (X^2)^(k (8 - j))`. -/
theorem coef_value_r7 {backend : MxxRuntime.BackendContext} {params : Params}
    {hashModel : MxxRuntime.HashModel} {i_0 i_1 : Nat} (hi : i_1 < 4) {tab : Fin 4 → Int}
    (htab : ∀ j, 0 ≤ tab j ∧ tab j < 8) {w9 : ExactMatrix modulus_0 8 1 1}
    (hloop : MxxIR.IterRuns (fun (i : Nat) (current next : ExactMatrix modulus_0 8 1 1) ↦
      scope_1189 backend hashModel params i_0 i_1 i (current, (tab, ())) next) (Int.toNat 4) 0 w9) :
    w9 0 0 = ∑ j : Fin 4, X modulus_0 ^ (2 * (tab j).toNat) *
      (X modulus_0 ^ 2) ^ ((MxxIR.selectInt (Int.ofNat i_1) [1, 3, 5, 15]).toNat * (2 * 4 - j)) := by
  set k := (MxxIR.selectInt (Int.ofNat i_1) [1, 3, 5, 15]).toNat with hk
  let f : Nat → ExactMatrix modulus_0 8 1 1 := fun j ↦
    if hj : j < 4 then matrixMulScalarLeft
      (multiplyMonomial (1 : ExactMatrix modulus_0 8 1 1) (tab ⟨j, hj⟩ * 2))
      (ringAutomorphism k (multiplyMonomial (1 : ExactMatrix modulus_0 8 1 1) ((16 - (j : Int)) * 2)))
    else 0
  have hsum := RefreshTopProof.Gen.iter_sum_gen f (fun j cur next h ↦ by
    obtain ⟨hj, σm, haut, hnext⟩ := coef_step_r7 h
    obtain ⟨-, -, -, hσ⟩ := haut
    rw [hnext, hσ]
    simp only [f, dif_pos hj, hk]) hloop
  rw [hsum]
  rw [show Int.toNat 4 = 4 from rfl, zero_add, Finset.sum_range, Matrix.sum_apply]
  apply Finset.sum_congr rfl
  intro j _
  simp only [f, dif_pos j.isLt]
  have hodd : Odd k := by
    rw [hk]
    interval_cases i_1 <;> decide
  rw [matrixMulScalarLeft, ringAutomorphism_eq (by norm_num [modulus_0]) (by norm_num) k hodd]
  simp only [multiplyMonomial, Matrix.one_apply_eq, one_mul, map_pow, substitution_root]
  rw [← pow_mul, ← pow_mul]
  show (X modulus_0 : ExactPoly modulus_0 8) ^ ((tab ⟨j, j.isLt⟩ * 2 % (2 * ((8 : Nat) : Int)))).toNat *
      (X modulus_0 : ExactPoly modulus_0 8) ^ (k * (((16 - ((j : Nat) : Int)) * 2 % (2 * ((8 : Nat) : Int)))).toNat) = _
  rw [X_pow_mod (k * _), X_pow_mod (2 * (k * (2 * 4 - (j : Nat))))]
  obtain ⟨h0, h1⟩ := htab j
  have e1 : ((tab ⟨j, j.isLt⟩ * 2 % (2 * ((8 : Nat) : Int)))).toNat = 2 * (tab j).toNat := by
    have : (⟨j, j.isLt⟩ : Fin 4) = j := rfl
    rw [this]
    omega
  rw [e1]
  congr 2
  fin_cases j <;> simp <;> omega

/-- **The refresh transition LUT `r7`'s Walsh identity** at the obfuscation's coefficients: for the input
`X^(2 e)` the branches sum to `(-1)^(e / 4) X^(2 T(e mod 4))`. -/
theorem walsh_r7 {backend : MxxRuntime.BackendContext} {params : Params}
    {hashModel : MxxRuntime.HashModel} {i_0 : Nat} {tab : Fin 4 → Int}
    (htab : ∀ j, 0 ≤ tab j ∧ tab j < 8) {C : Fin 4 → ExactPoly modulus_0 8}
    {w9 : Fin 4 → ExactMatrix modulus_0 8 1 1}
    (hloop : ∀ i : Fin 4, MxxIR.IterRuns (fun (k : Nat) (current next : ExactMatrix modulus_0 8 1 1) ↦
      scope_1189 backend hashModel params i_0 i k (current, (tab, ())) next) (Int.toNat 4) 0 (w9 i))
    (hC : ∀ i, C i = (1356938545745524308187737599098762797340022013559604731140326430414605958745 :
      ExactPoly modulus_0 8) * w9 i 0 0)
    (hodd : ∀ i : Fin 4, Odd (MxxIR.selectInt (Int.ofNat i) [1, 3, 5, 15]).toNat) (e : Nat) :
    ∑ i : Fin 4, reducePoly modulus_0 8 (substitution (MxxIR.selectInt (Int.ofNat i) [1, 3, 5, 15]).toNat
        (hodd i) (Xe (n := 8) (2 * e))) * C i =
      reducePoly modulus_0 8 ((((-1 : Int) ^ (e / 2 ^ 2) : Int) : ErrorPoly 8) *
        Xe (n := 8) (2 * (tab ⟨e % 2 ^ 2, Nat.mod_lt _ (by positivity)⟩).toNat)) := by
  have h := RefreshTopProof.Gen.lut_gen_value (q := modulus_0) (s := 2) (log := 2) (by norm_num)
    (by norm_num) (fun k ↦ Xe (n := 8) (2 * (tab k).toNat)) inverse_four
    (fun i ↦ (MxxIR.selectInt (Int.ofNat i) [1, 3, 5, 15]).toNat) hodd (Equiv.refl _)
    (by intro i; fin_cases i <;> decide) e
  rw [← h]
  apply Finset.sum_congr rfl
  intro i _
  congr 1
  rw [hC i, coef_value_r7 i.isLt htab (hloop i), lutFourierCoefficient, Nat.cast_ofNat]
  congr 1
  apply Finset.sum_congr rfl
  intro j _
  rw [reducePoly_Xe]
  ring

end Stage_obfuscate
