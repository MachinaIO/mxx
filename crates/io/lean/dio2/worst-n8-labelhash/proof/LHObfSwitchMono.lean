import LHObfLut1
import LHReadout
import LHLast

/-!
# The obfuscation's switching ciphertexts of the monomial refresh LUTs

The refreshing loop's monomial LUTs (eight branches, table entries used as exponents: the
coefficient loop adds `X^(T_j) σ_i(X^(-j))`) publish branches with
`σ_i(t) b₀ + b₁ = C_i (t, 1) G`, `C_i = 8⁻¹ Σ_k X^(T_k) σ_i(X^(-k))` for their table `T`; the
gadget matrix is rebased to its own modulus. In the evaluation's terms `C_i` is
`lutCoef (fun k ↦ X^(T_k)) i` (`monoCoef_eq`).

`LHObfSwitchMonoStep` instantiates this module's proofs (`r9`, branch
`parallel_parallel_generatedRoot_103_9`) for the other monomial LUTs.
-/

set_option maxHeartbeats 4000000
set_option autoImplicit false

namespace Stage_obfuscate

open Mxx.Primitives MxxRuntime MxxExponentLut LHProof

/-- The table of LUT `r9`. -/
def table_r9 : Fin 8 → Nat := ![1, 1, 3, 3, 5, 5, 7, 7]

/-- **One switching ciphertext branch of LUT `r9`.** -/
theorem switch_branch_r9 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 : Nat}
    {inputs : ByteArray × ExactMatrix modulus_0 8 1 1 × Unit}
    {outputs : ExactMatrix modulus_0 8 1 25 × ExactMatrix modulus_0 8 1 25 ×
      ExactMatrix modulus_0 8 1 25 × ExactMatrix modulus_0 8 1 25 × Unit}
    (h : parallel_parallel_generatedRoot_100_9 backend hashModel params i_0 i_1 inputs outputs) :
    ∃ (σt C : ExactPoly modulus_0 8) (G : ExactMatrix modulus_0 8 1 25),
      ringAutomorphismRuns (MxxIR.selectInt (Int.ofNat i_1) [1, 3, 5, 7, 9, 11, 13, 15]) inputs.2.1
        (fun _ _ ↦ σt) ∧ gadgetMatrixRuns backend 4096 25 G ∧
      (∀ j : Fin 2, σt • ![outputs.1, outputs.2.1] j + ![outputs.2.2.1, outputs.2.2.2.1] j =
        (C * unitPair (inputs.2.1 0 0) j) • G) ∧
      ∃ (tab : Fin 8 → Int) (w11 : ExactMatrix modulus_0 8 1 1),
        (∀ k : Fin 8, scope_584 backend hashModel params i_0 i_1 k () (tab k)) ∧
        MxxIR.IterRuns (fun (i : Nat) (current next : ExactMatrix modulus_0 8 1 1) ↦
          scope_1191 backend hashModel params i_0 i_1 i
            (current, ((matrixPolynomial [1] : ExactMatrix modulus_0 8 1 1), (-1, (tab, ()))))
            next) (Int.toNat 8) 0 w11 ∧
        C = ((inv8 : Nat) : ExactPoly modulus_0 8) * w11 0 0 := by
  obtain ⟨w, hb⟩ := h
  obtain ⟨-, -, -, -, -, -, -, -, -, -, -, -, haut, -, htab, -, hloop, hG, hreb, hout⟩ := hb
  have e15 : w.w_15_0 = w.w_14_0 := centeredRebase_self (by norm_num [modulus_0]) (by norm_num) hreb
  refine ⟨w.w_4_0 0 0, ((inv8 : Nat) : ExactPoly modulus_0 8) * w.w_11_0 0 0, w.w_14_0, ?_, hG,
    fun j ↦ ?_, w.w_10_0, w.w_11_0, htab, hloop, rfl⟩
  · have e : (fun _ _ ↦ w.w_4_0 0 0 : ExactMatrix modulus_0 8 1 1) = w.w_4_0 := by
      funext r c
      rw [Subsingleton.elim r 0, Subsingleton.elim c 0]
    rw [e]
    exact haut
  · rw [hout]
    fin_cases j
    · funext r c
      show w.w_4_0 0 0 * w.w_1_0 r c + ((matrixMulScalarLeft (matrixNeg w.w_4_0) w.w_1_0 +
          matrixMulScalarLeft (matrixMulScalarLeft (matrixScale inv8 w.w_11_0) inputs.2.1)
            w.w_15_0) r c + 0) = _
      rw [e15]
      simp only [matrixMulScalarLeft, matrixNeg, matrixScale, unitPair, Matrix.add_apply,
        Matrix.smul_apply, Matrix.neg_apply, smul_eq_mul, Fin.zero_eta, Matrix.cons_val_zero]
      ring
    · funext r c
      show w.w_4_0 0 0 * w.w_2_0 r c + ((matrixMulScalarLeft (matrixNeg w.w_4_0) w.w_2_0 +
          matrixMulScalarLeft (matrixScale inv8 w.w_11_0) w.w_15_0) r c + 0) = _
      rw [e15]
      simp only [matrixMulScalarLeft, matrixNeg, matrixScale, unitPair, Matrix.add_apply,
        Matrix.smul_apply, Matrix.neg_apply, smul_eq_mul, Fin.mk_one, Matrix.cons_val_one,
        Matrix.cons_val_fin_one]
      ring

/-- The table of the exported loop of LUT `r9`. -/
theorem tab_r9_eq {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 : Nat} {tab : Fin 8 → Int}
    (h : ∀ k : Fin 8, scope_584 backend hashModel params i_0 i_1 k () (tab k)) :
    tab = fun k ↦ (table_r9 k : Int) := by
  funext k
  obtain ⟨-, -, hk⟩ := h k
  rw [hk]
  fin_cases k <;> rfl

/-- One iteration of the coefficient loop of LUT `r9`: term `j` adds `X^(T_j) σ(X^(-j))`. -/
theorem coef_step_r9 {backend : MxxRuntime.BackendContext} {params : Params}
    {hashModel : MxxRuntime.HashModel} {i_0 i_1 j : Nat} {tab : Fin 8 → Int}
    {cur next : ExactMatrix modulus_0 8 1 1}
    (h : scope_1191 backend hashModel params i_0 i_1 j
      (cur, ((matrixPolynomial [1] : ExactMatrix modulus_0 8 1 1), (-1, (tab, ())))) next) :
    ∃ (hj : j < 8) (σm : ExactMatrix modulus_0 8 1 1),
      ringAutomorphismRuns (MxxIR.selectInt (Int.ofNat i_1) [1, 3, 5, 7, 9, 11, 13, 15])
        (multiplyMonomial (matrixPolynomial [1] : ExactMatrix modulus_0 8 1 1) ((j : Int) * -1)) σm ∧
      next = cur + multiplyMonomial σm (tab ⟨j, hj⟩ * 1) := by
  obtain ⟨σm, t, hc⟩ := h
  obtain ⟨-, -, haut, -, hlt, hget, rfl⟩ := hc
  have hj : j < 8 := by simp at hlt; omega
  refine ⟨hj, σm, ?_, ?_⟩
  · simpa using haut
  · obtain ⟨p, hp, rfl⟩ := hget
    have e : p = ⟨j, hj⟩ := Fin.ext (by simp at hp; omega)
    subst e
    rfl

/-- The coefficient sum of branch `i` of LUT `r9`: `Σ_k X^(T_k) X^(idx (16 - k))`. -/
theorem coef_value_r9 {backend : MxxRuntime.BackendContext} {params : Params}
    {hashModel : MxxRuntime.HashModel} {i_0 i_1 : Nat} (hi : i_1 < 8) {tab : Fin 8 → Int}
    (htab : tab = fun k ↦ (table_r9 k : Int)) {w11 : ExactMatrix modulus_0 8 1 1}
    (hloop : MxxIR.IterRuns (fun (i : Nat) (current next : ExactMatrix modulus_0 8 1 1) ↦
      scope_1191 backend hashModel params i_0 i_1 i
        (current, ((matrixPolynomial [1] : ExactMatrix modulus_0 8 1 1), (-1, (tab, ())))) next)
      (Int.toNat 8) 0 w11) :
    w11 0 0 = ∑ k : Fin 8, X modulus_0 ^ table_r9 k *
      X modulus_0 ^ ((MxxIR.selectInt (Int.ofNat i_1) [1, 3, 5, 7, 9, 11, 13, 15]).toNat * (2 * 8 - k)) := by
  set idx := (MxxIR.selectInt (Int.ofNat i_1) [1, 3, 5, 7, 9, 11, 13, 15]).toNat with hidx
  let f : Nat → ExactMatrix modulus_0 8 1 1 := fun j ↦
    if hj : j < 8 then multiplyMonomial
      (ringAutomorphism idx (multiplyMonomial (matrixPolynomial [1] : ExactMatrix modulus_0 8 1 1)
        ((j : Int) * -1))) (tab ⟨j, hj⟩ * 1)
    else 0
  have hsum := RefreshTopProof.Gen.iter_sum_gen f (fun j cur next h ↦ by
    obtain ⟨hj, σm, haut, hnext⟩ := coef_step_r9 h
    obtain ⟨-, -, -, hσ⟩ := haut
    rw [hnext, hσ]
    simp only [f, dif_pos hj, hidx]) hloop
  rw [hsum]
  rw [show Int.toNat 8 = 8 from rfl, zero_add, Finset.sum_range, Matrix.sum_apply]
  apply Finset.sum_congr rfl
  intro j _
  simp only [f, dif_pos j.isLt]
  have hodd : Odd idx := by
    rw [hidx]
    interval_cases i_1 <;> decide
  rw [ringAutomorphism_eq (by norm_num [modulus_0]) (by norm_num) idx hodd, matrixPolynomial_one]
  subst htab
  simp only [multiplyMonomial, Matrix.one_apply_eq, one_mul, map_pow, substitution_root, mul_one]
  rw [← pow_mul, mul_comm]
  congr 1
  · fin_cases j <;> rfl
  · rw [X_pow_mod (idx * _), X_pow_mod (idx * (2 * 8 - (j : Nat)))]
    congr 1
    fin_cases j <;> simp <;> omega

/-- The coefficient of branch `i` of LUT `r9` (the obfuscation's `8⁻¹ w11`). -/
noncomputable def coef_r9 (i : Nat) : ExactPoly modulus_0 8 :=
  ((inv8 : Nat) : ExactPoly modulus_0 8) * ∑ k : Fin 8, X modulus_0 ^ table_r9 k *
    X modulus_0 ^ ((MxxIR.selectInt (Int.ofNat i) [1, 3, 5, 7, 9, 11, 13, 15]).toNat * (2 * 8 - k))

/-- **The switching ciphertexts of LUT `r9`**: branch `i` satisfies
`σ_i(t) b₀ + b₁ = C_i (t, 1) G` for the payload secret `t = tp`. -/
theorem switching_r9 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} (ctx : generatedRoot.Ctx backend hashModel params) (x : Fin 2)
    (c : parallel_generatedRoot_100.Ctx backend hashModel params x)
    {outs : parallel_generatedRoot_100.OutputType}
    (hc : parallel_generatedRoot_100.body backend hashModel params x c.inputs outs c.witness)
    (hc1 : c.inputs.2.1 = generatedRoot.w_38_0 ctx) {tp : ErrorPoly 8}
    (htp : generatedRoot.w_38_0 ctx = fun _ _ ↦ reducePoly modulus_0 8 tp)
    {G : ExactMatrix modulus_0 8 1 25} (hG : gadgetMatrixRuns backend 4096 25 G) (i : Fin 8)
    (hodd : Odd (MxxIR.selectInt (Int.ofNat i) [1, 3, 5, 7, 9, 11, 13, 15]).toNat) (j : Fin 2) :
    reducePoly modulus_0 8 (substitution
        (MxxIR.selectInt (Int.ofNat i) [1, 3, 5, 7, 9, 11, 13, 15]).toNat hodd tp) •
        ![parallel_generatedRoot_100.w_9_0 c i, parallel_generatedRoot_100.w_9_1 c i] j +
      ![parallel_generatedRoot_100.w_9_2 c i, parallel_generatedRoot_100.w_9_3 c i] j =
      coef_r9 i • (reducePoly modulus_0 8 (unitPair tp j) • G) := by
  have C0 := (parallel_generatedRoot_100.facts c hc).c0
  obtain ⟨σt, C, G', haut, hG', hrel, tab, w11, htab, hloop, hC⟩ := switch_branch_r9 (C0.h9_3 i)
  have e1 : parallel_generatedRoot_100.w_1_0 c = fun _ _ ↦ reducePoly modulus_0 8 tp := by
    rw [← htp, ← hc1]
    rfl
  simp only [e1] at haut hrel
  have hσ := RefreshTopProof.Gen.ringAutomorphism_poly (by norm_num [modulus_0]) (by norm_num) hodd haut
  have hσ' : σt = reducePoly modulus_0 8
      (substitution (MxxIR.selectInt (Int.ofNat i) [1, 3, 5, 7, 9, 11, 13, 15]).toNat hodd tp) :=
    congrFun (congrFun hσ 0) 0
  rw [MxxExponentLut.gadgetMatrixRuns_unique hG' hG, hσ'] at hrel
  have hw := coef_value_r9 i.isLt (tab_r9_eq htab) hloop
  have hC' : C = coef_r9 i := by
    rw [hC, hw, coef_r9]
  have h := hrel j
  rw [hC'] at h
  rw [h, smul_smul]
  congr 1
  fin_cases j <;> simp [unitPair]

end Stage_obfuscate
