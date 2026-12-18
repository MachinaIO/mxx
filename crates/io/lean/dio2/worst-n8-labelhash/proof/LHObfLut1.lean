import LHObfLast
import GenEnc
import ExponentGadget

/-!
# The obfuscation's switching ciphertexts of the decoder readout LUT

The smudge PRF's terminal LUT (`LutId(1)`, eight branches, coefficient representation) of the
last step. Branch `i` of chunk `x` (`parallel_parallel_generatedRoot_23_6`) is
`σ_i(t) b₀ + b₁ = C_i (t, 1) G` with `C_i = 8⁻¹ Σ_k T_k σ_i(X^(-k))` for the readout table
`T = [1, 1, 3, 3, 5, 5, 7, 7]` (`scope_116`), so on `X^z` the branches sum to
`(-1)^(z / 8) T(z mod 8)`, an odd constant of magnitude below `8`.
-/

set_option maxHeartbeats 4000000
set_option autoImplicit false

namespace Stage_obfuscate

open Mxx.Primitives MxxRuntime MxxExponentLut LHProof

/-- The inverse of the readout width `8`. -/
abbrev inv8 : Nat := 1583094970036445026219027198948556596896692349152872186330380835483706951869

theorem inverse_eight : ((inv8 : Nat) : ExactPoly modulus_0 8) * ((2 ^ 3 : Nat) : ExactPoly modulus_0 8) = 1 := by
  have h : inv8 * 2 ^ 3 = 1 + 7 * modulus_0 := by norm_num [inv8, modulus_0]
  rw [← Nat.cast_mul, h, Nat.cast_add, Nat.cast_mul]
  have hq : ((modulus_0 : Nat) : ExactPoly modulus_0 8) = 0 := by
    rw [← map_natCast (algebraMap (ZMod modulus_0) (ExactPoly modulus_0 8)), ZMod.natCast_self,
      map_zero]
  rw [hq]
  simp

/-- The readout table. -/
def readoutTable : Fin 8 → Int := ![1, 1, 3, 3, 5, 5, 7, 7]

/-- **One switching ciphertext branch of the readout LUT.** -/
theorem switch_branch1 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 : Nat}
    {inputs : ByteArray × ExactMatrix modulus_0 8 1 1 × Unit}
    {outputs : ExactMatrix modulus_0 8 1 25 × ExactMatrix modulus_0 8 1 25 ×
      ExactMatrix modulus_0 8 1 25 × ExactMatrix modulus_0 8 1 25 × Unit}
    (h : parallel_parallel_generatedRoot_58_6 backend hashModel params i_0 i_1 inputs outputs) :
    ∃ (σt C : ExactPoly modulus_0 8) (G : ExactMatrix modulus_0 8 1 25),
      ringAutomorphismRuns (MxxIR.selectInt (Int.ofNat i_1) [1, 3, 5, 7, 9, 11, 13, 15]) inputs.2.1
        (fun _ _ ↦ σt) ∧ gadgetMatrixRuns backend 4096 25 G ∧
      (∀ j : Fin 2, σt • ![outputs.1, outputs.2.1] j + ![outputs.2.2.1, outputs.2.2.2.1] j =
        (C * unitPair (inputs.2.1 0 0) j) • G) ∧
      ∃ (tab : Fin 8 → Int) (w11 : ExactMatrix modulus_0 8 1 1),
        (∀ k : Fin 8, scope_582 backend hashModel params i_0 i_1 k () (tab k)) ∧
        MxxIR.IterRuns (fun (i : Nat) (current next : ExactMatrix modulus_0 8 1 1) ↦
          scope_1187 backend hashModel params i_0 i_1 i
            (current, (tab, ((matrixPolynomial [1] : ExactMatrix modulus_0 8 1 1), (-1, ()))))
            next) (Int.toNat 8) 0 w11 ∧
        C = ((inv8 : Nat) : ExactPoly modulus_0 8) * w11 0 0 := by
  obtain ⟨w, hb⟩ := h
  obtain ⟨-, -, -, -, -, -, -, -, haut, -, htab, -, hloop, hG, hout⟩ := hb
  refine ⟨w.w_4_0 0 0, ((inv8 : Nat) : ExactPoly modulus_0 8) * w.w_11_0 0 0, w.w_14_0, ?_, hG,
    fun j ↦ ?_, w.w_8_0, w.w_11_0, htab, hloop, rfl⟩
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
            w.w_14_0) r c + 0) = _
      simp only [matrixMulScalarLeft, matrixNeg, matrixScale, unitPair, Matrix.add_apply,
        Matrix.smul_apply, Matrix.neg_apply, smul_eq_mul, Fin.zero_eta, Matrix.cons_val_zero]
      ring
    · funext r c
      show w.w_4_0 0 0 * w.w_2_0 r c + ((matrixMulScalarLeft (matrixNeg w.w_4_0) w.w_2_0 +
          matrixMulScalarLeft (matrixScale inv8 w.w_11_0) w.w_14_0) r c + 0) = _
      simp only [matrixMulScalarLeft, matrixNeg, matrixScale, unitPair, Matrix.add_apply,
        Matrix.smul_apply, Matrix.neg_apply, smul_eq_mul, Fin.mk_one, Matrix.cons_val_one,
        Matrix.cons_val_fin_one]
      ring

/-- The readout table of the exported loop (`scope_582`). -/
theorem readout_tab {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 : Nat} {tab : Fin 8 → Int}
    (h : ∀ k : Fin 8, scope_582 backend hashModel params i_0 i_1 k () (tab k)) :
    tab = readoutTable := by
  funext k
  obtain ⟨-, -, hk⟩ := h k
  rw [hk]
  fin_cases k <;> rfl

/-- One iteration of the readout coefficient loop (`scope_1187`): term `j` adds
`T_j σ(X^(-j))`. -/
theorem coef_step1 {backend : MxxRuntime.BackendContext} {params : Params}
    {hashModel : MxxRuntime.HashModel} {i_0 i_1 j : Nat} {tab : Fin 8 → Int}
    {cur next : ExactMatrix modulus_0 8 1 1}
    (h : scope_1187 backend hashModel params i_0 i_1 j
      (cur, (tab, ((matrixPolynomial [1] : ExactMatrix modulus_0 8 1 1), (-1, ())))) next) :
    ∃ (hj : j < 8) (σm : ExactMatrix modulus_0 8 1 1),
      ringAutomorphismRuns (MxxIR.selectInt (Int.ofNat i_1) [1, 3, 5, 7, 9, 11, 13, 15])
        (multiplyMonomial (matrixPolynomial [1] : ExactMatrix modulus_0 8 1 1) ((j : Int) * -1)) σm ∧
      next = cur + matrixMulScalarLeft (liftInteger (tab ⟨j, hj⟩)) σm := by
  obtain ⟨t, σm, hc⟩ := h
  obtain ⟨-, hlt, hget, -, -, haut, rfl⟩ := hc
  have hj : j < 8 := by simp at hlt; omega
  refine ⟨hj, σm, ?_, ?_⟩
  · simpa using haut
  · obtain ⟨p, hp, rfl⟩ := hget
    have e : p = ⟨j, hj⟩ := Fin.ext (by simp at hp; omega)
    subst e
    rfl

theorem matrixPolynomial_one :
    (matrixPolynomial [1] : ExactMatrix modulus_0 8 1 1) = 1 := by
  funext r c
  rw [Subsingleton.elim r 0, Subsingleton.elim c 0]
  simp [matrixPolynomial]

/-- The readout coefficient sum of branch `i`: `Σ_k T_k X^(idx (16 - k))`. -/
theorem coef_value1 {backend : MxxRuntime.BackendContext} {params : Params}
    {hashModel : MxxRuntime.HashModel} {i_0 i_1 : Nat} (hi : i_1 < 8) {tab : Fin 8 → Int}
    {w11 : ExactMatrix modulus_0 8 1 1}
    (hloop : MxxIR.IterRuns (fun (i : Nat) (current next : ExactMatrix modulus_0 8 1 1) ↦
      scope_1187 backend hashModel params i_0 i_1 i
        (current, (tab, ((matrixPolynomial [1] : ExactMatrix modulus_0 8 1 1), (-1, ())))) next)
      (Int.toNat 8) 0 w11) :
    w11 0 0 = ∑ k : Fin 8, ((tab k : Int) : ExactPoly modulus_0 8) *
      X modulus_0 ^ ((MxxIR.selectInt (Int.ofNat i_1) [1, 3, 5, 7, 9, 11, 13, 15]).toNat * (2 * 8 - k)) := by
  set idx := (MxxIR.selectInt (Int.ofNat i_1) [1, 3, 5, 7, 9, 11, 13, 15]).toNat with hidx
  let f : Nat → ExactMatrix modulus_0 8 1 1 := fun j ↦
    if hj : j < 8 then matrixMulScalarLeft (liftInteger (tab ⟨j, hj⟩))
      (ringAutomorphism idx (multiplyMonomial (matrixPolynomial [1] : ExactMatrix modulus_0 8 1 1)
        ((j : Int) * -1)))
    else 0
  have hsum := RefreshTopProof.Gen.iter_sum_gen f (fun j cur next h ↦ by
    obtain ⟨hj, σm, haut, hnext⟩ := coef_step1 h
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
  rw [matrixMulScalarLeft, ringAutomorphism_eq (by norm_num [modulus_0]) (by norm_num) idx hodd,
    matrixPolynomial_one]
  simp only [multiplyMonomial, liftInteger, Matrix.one_apply_eq, one_mul, map_pow, substitution_root]
  rw [← pow_mul]
  congr 1
  rw [X_pow_mod (idx * _), X_pow_mod (idx * (2 * 8 - (j : Nat)))]
  congr 1
  fin_cases j <;> simp <;> omega

/-- **The readout LUT's Walsh identity** at the obfuscation's coefficients: on the input `X^z`
the branches sum to `(-1)^(z / 8) T(z mod 8)`. -/
theorem walsh1 {C : Fin 8 → ExactPoly modulus_0 8}
    (hC : ∀ i : Fin 8, C i = ((inv8 : Nat) : ExactPoly modulus_0 8) *
      ∑ k : Fin 8, ((readoutTable k : Int) : ExactPoly modulus_0 8) *
        X modulus_0 ^ ((MxxIR.selectInt (Int.ofNat i) [1, 3, 5, 7, 9, 11, 13, 15]).toNat * (2 * 8 - k)))
    (hodd : ∀ i : Fin 8, Odd (MxxIR.selectInt (Int.ofNat i) [1, 3, 5, 7, 9, 11, 13, 15]).toNat)
    (z : Nat) :
    ∑ i : Fin 8, reducePoly modulus_0 8 (substitution
        (MxxIR.selectInt (Int.ofNat i) [1, 3, 5, 7, 9, 11, 13, 15]).toNat (hodd i) (Xe (n := 8) z)) *
        C i =
      reducePoly modulus_0 8 ((((-1 : Int) ^ (z / 2 ^ 3) : Int) : ErrorPoly 8) *
        ((readoutTable ⟨z % 2 ^ 3, Nat.mod_lt _ (by positivity)⟩ : Int) : ErrorPoly 8)) := by
  have h := RefreshTopProof.Gen.lut_gen_value (q := modulus_0) (s := 1) (log := 3) (by norm_num)
    (by norm_num) (fun k ↦ ((readoutTable k : Int) : ErrorPoly 8)) inverse_eight
    (fun i ↦ (MxxIR.selectInt (Int.ofNat i) [1, 3, 5, 7, 9, 11, 13, 15]).toNat) hodd (Equiv.refl _)
    (by intro i; fin_cases i <;> decide) z
  simp only [one_mul] at h
  rw [← h]
  apply Finset.sum_congr rfl
  intro i _
  congr 1
  rw [hC i, lutFourierCoefficient, pow_one]
  congr 1
  apply Finset.sum_congr rfl
  intro k _
  rw [map_intCast]
  rfl

/-- The readout LUT's coefficient of branch `i` (the obfuscation's `8⁻¹ w11`). -/
noncomputable def readoutCoef (i : Nat) : ExactPoly modulus_0 8 :=
  ((inv8 : Nat) : ExactPoly modulus_0 8) * ∑ k : Fin 8, ((readoutTable k : Int) : ExactPoly modulus_0 8) *
    X modulus_0 ^ ((MxxIR.selectInt (Int.ofNat i) [1, 3, 5, 7, 9, 11, 13, 15]).toNat * (2 * 8 - k))

/-- **The readout LUT's switching ciphertexts of chunk `x`**: branch `i` satisfies
`σ_i(t) b₀ + b₁ = C_i (t, 1) G` for the last secret `t = tp`. -/
theorem lut1_switching {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} (ctx : generatedRoot.Ctx backend hashModel params) (x : Fin 2)
    (c : parallel_generatedRoot_58.Ctx backend hashModel params x)
    {outs : parallel_generatedRoot_58.OutputType}
    (hc : parallel_generatedRoot_58.body backend hashModel params x c.inputs outs c.witness)
    (hc1 : c.inputs.2.1 = generatedRoot.w_38_0 ctx) {tp : ErrorPoly 8}
    (htp : generatedRoot.w_38_0 ctx = fun _ _ ↦ reducePoly modulus_0 8 tp)
    {G : ExactMatrix modulus_0 8 1 25} (hG : gadgetMatrixRuns backend 4096 25 G) (i : Fin 8)
    (hodd : Odd (MxxIR.selectInt (Int.ofNat i) [1, 3, 5, 7, 9, 11, 13, 15]).toNat) (j : Fin 2) :
    reducePoly modulus_0 8 (substitution
        (MxxIR.selectInt (Int.ofNat i) [1, 3, 5, 7, 9, 11, 13, 15]).toNat hodd tp) •
        ![parallel_generatedRoot_58.w_6_0 c i, parallel_generatedRoot_58.w_6_1 c i] j +
      ![parallel_generatedRoot_58.w_6_2 c i, parallel_generatedRoot_58.w_6_3 c i] j =
      readoutCoef i • (reducePoly modulus_0 8 (unitPair tp j) • G) := by
  have C0 := (parallel_generatedRoot_58.facts c hc).c0
  obtain ⟨σt, C, G', haut, hG', hrel, tab, w11, htab, hloop, hC⟩ := switch_branch1 (C0.h6_3 i)
  have e1 : parallel_generatedRoot_58.w_1_0 c = fun _ _ ↦ reducePoly modulus_0 8 tp := by
    rw [← htp, ← hc1]
    rfl
  simp only [e1] at haut hrel
  have hσ := RefreshTopProof.Gen.ringAutomorphism_poly (by norm_num [modulus_0]) (by norm_num) hodd haut
  have hσ' : σt = reducePoly modulus_0 8
      (substitution (MxxIR.selectInt (Int.ofNat i) [1, 3, 5, 7, 9, 11, 13, 15]).toNat hodd tp) :=
    congrFun (congrFun hσ 0) 0
  rw [MxxExponentLut.gadgetMatrixRuns_unique hG' hG, hσ'] at hrel
  rw [readout_tab htab] at hloop
  have hw := coef_value1 i.isLt hloop
  have hC' : C = readoutCoef i := by
    rw [hC, hw, readoutCoef]
  have h := hrel j
  rw [hC'] at h
  rw [h, smul_smul]
  congr 1
  fin_cases j <;> simp [unitPair]

end Stage_obfuscate
