import LHSmudgeLast

/-!
# The readout LUT, generically

`readout_finish`: the summed branches of a readout LUT (index `2 i + 1`, switching ciphertexts
with the obfuscation's readout coefficients `readoutCoef i`) on an encoding of `X^z` under
`(t, 1)` encode the odd digit `readoutDigit z`.
-/

set_option autoImplicit false
set_option maxHeartbeats 4000000

namespace Stage_evaluate

open Mxx.Primitives MxxRuntime MxxExponentLut LHProof
open scoped BigOperators

theorem readout_finish {sm tp : ErrorPoly 8} {z : Nat} {G : ExactMatrix modulus_0 8 1 25}
    (index : Nat → Int)
    (hindex : ∀ i : Nat, index i = MxxIR.selectInt (Int.ofNat i) [1, 3, 5, 7, 9, 11, 13, 15])
    (bAt : Nat → Fin 2 → Fin 2 → ExactMatrix modulus_0 8 1 25)
    {K : Fin 2 → Fin 2 → ExactMatrix modulus_0 8 1 25} {R : Fin 2 → ExactMatrix modulus_0 8 1 25} {Bs : Nat}
    (hsum : Rel sm K (∑ i : Fin 8, branchTarget (index i) tp (Xe z) (bAt i)) R Bs)
    (hswitch : ∀ (i : Fin 8) j, reducePoly modulus_0 8 (substT (index i).toNat tp) • bAt i 0 j +
      bAt i 1 j = Stage_obfuscate.readoutCoef i • (reducePoly modulus_0 8 (unitPair tp j) • G)) :
    Rel sm K (fun j ↦ reducePoly modulus_0 8 (((readoutDigit z : Int) : ErrorPoly 8) * unitPair tp j) • G)
      R (Bs + 8 * (8 * 1 * 0)) := by
  have hodd : ∀ i : Nat, i < 8 → Odd (index i).toNat := by
    intro i hi
    rw [hindex]
    interval_cases i <;> decide
  have hodd' : ∀ i : Fin 8, Odd (MxxIR.selectInt (Int.ofNat i) [1, 3, 5, 7, 9, 11, 13, 15]).toNat :=
    fun i ↦ by rw [← hindex]; exact hodd i i.isLt
  have hwalsh : ∑ i : Fin 8, reducePoly modulus_0 8 (substT (index i).toNat (Xe (n := 8) z)) *
      Stage_obfuscate.readoutCoef i = reducePoly modulus_0 8 ((readoutDigit z : Int) : ErrorPoly 8) := by
    have h := Stage_obfuscate.walsh1 (fun _ ↦ rfl) hodd' z
    refine (Finset.sum_congr rfl (fun i _ ↦ ?_)).trans (h.trans ?_)
    · rw [hindex, substT_eq (hodd' i)]
      rfl
    · rw [readoutDigit]
      push_cast
      rfl
  have hF := lut_finish_branches (q := modulus_0) (n := 8) (W := 8) (by norm_num) index (sp := tp)
    (μ := Xe z) (ν := ((readoutDigit z : Int) : ErrorPoly 8)) (Δ := 1)
    (fun i ↦ polyNorm_substT_Xe _ _) bAt hsum (eB := fun _ _ ↦ 0) (BB := 0)
    (fun i j ↦ by rw [hswitch i j, reduceMatrix_zero', add_zero, one_mul, smul_smul])
    (fun _ _ ↦ coeffBound_zero') hwalsh
  refine Rel.target_eq hF (funext fun j ↦ ?_)
  rw [one_mul]

/-- The switching coefficient of branch `i` of an 8-branch LUT with table `T`. -/
noncomputable def lutCoef (T : Fin 8 → ErrorPoly 8) (i : Nat) : ExactPoly modulus_0 8 :=
  ((Stage_obfuscate.inv8 : Nat) : ExactPoly modulus_0 8) * ∑ k : Fin 8, reducePoly modulus_0 8 (T k) *
    X modulus_0 ^ ((MxxIR.selectInt (Int.ofNat i) [1, 3, 5, 7, 9, 11, 13, 15]).toNat * (2 * 8 - k))

/-- The value of an 8-branch LUT with table `T` on `X^z`. -/
noncomputable def lutVal (T : Fin 8 → ErrorPoly 8) (z : Nat) : ErrorPoly 8 :=
  (((-1 : Int) ^ (z / 2 ^ 3) : Int) : ErrorPoly 8) * T ⟨z % 2 ^ 3, Nat.mod_lt _ (by positivity)⟩

/-- **The Walsh identity of an 8-branch LUT** with table `T`. -/
theorem walsh_gen (T : Fin 8 → ErrorPoly 8) (index : Nat → Int)
    (hindex : ∀ i : Nat, index i = MxxIR.selectInt (Int.ofNat i) [1, 3, 5, 7, 9, 11, 13, 15]) (z : Nat) :
    ∑ i : Fin 8, reducePoly modulus_0 8 (substT (index i).toNat (Xe (n := 8) z)) * lutCoef T i =
      reducePoly modulus_0 8 (lutVal T z) := by
  have hodd' : ∀ i : Fin 8, Odd (MxxIR.selectInt (Int.ofNat i) [1, 3, 5, 7, 9, 11, 13, 15]).toNat := by
    intro i; fin_cases i <;> decide
  have h := RefreshTopProof.Gen.lut_gen_value (q := modulus_0) (s := 1) (log := 3) (by norm_num)
    (by norm_num) T Stage_obfuscate.inverse_eight
    (fun i ↦ (MxxIR.selectInt (Int.ofNat i) [1, 3, 5, 7, 9, 11, 13, 15]).toNat) hodd' (Equiv.refl _)
    (by intro i; fin_cases i <;> decide) z
  simp only [one_mul] at h
  rw [lutVal, ← h]
  apply Finset.sum_congr rfl
  intro i _
  rw [hindex, substT_eq (hodd' i)]
  congr 1
  rw [lutCoef, lutFourierCoefficient, pow_one]
  rfl

/-- **An 8-branch LUT, generically**: on `X^z` the branches with coefficients `lutCoef T i`
encode `lutVal T z`. -/
theorem lut_finish_gen (T : Fin 8 → ErrorPoly 8) {sm tp : ErrorPoly 8} {z : Nat}
    {G : ExactMatrix modulus_0 8 1 25} (index : Nat → Int)
    (hindex : ∀ i : Nat, index i = MxxIR.selectInt (Int.ofNat i) [1, 3, 5, 7, 9, 11, 13, 15])
    (bAt : Nat → Fin 2 → Fin 2 → ExactMatrix modulus_0 8 1 25)
    {K : Fin 2 → Fin 2 → ExactMatrix modulus_0 8 1 25} {R : Fin 2 → ExactMatrix modulus_0 8 1 25} {Bs : Nat}
    (hsum : Rel sm K (∑ i : Fin 8, branchTarget (index i) tp (Xe z) (bAt i)) R Bs)
    (hswitch : ∀ (i : Fin 8) j, reducePoly modulus_0 8 (substT (index i).toNat tp) • bAt i 0 j +
      bAt i 1 j = lutCoef T i • (reducePoly modulus_0 8 (unitPair tp j) • G)) :
    Rel sm K (fun j ↦ reducePoly modulus_0 8 (lutVal T z * unitPair tp j) • G) R (Bs + 8 * (8 * 1 * 0)) := by
  have hF := lut_finish_branches (q := modulus_0) (n := 8) (W := 8) (by norm_num) index (sp := tp)
    (μ := Xe z) (ν := lutVal T z) (Δ := 1)
    (fun i ↦ polyNorm_substT_Xe _ _) bAt hsum (eB := fun _ _ ↦ 0) (BB := 0)
    (fun i j ↦ by rw [hswitch i j, reduceMatrix_zero', add_zero, one_mul, smul_smul])
    (fun _ _ ↦ coeffBound_zero') (walsh_gen T index hindex z)
  refine Rel.target_eq hF (funext fun j ↦ ?_)
  rw [one_mul]

/-- A LUT whose table entries are monomials `X^(t k)` returns a monomial. -/
theorem lutVal_monomial (t : Fin 8 → Nat) (z : Nat) :
    lutVal (fun k ↦ Xe (t k)) z = Xe (t ⟨z % 2 ^ 3, Nat.mod_lt _ (by positivity)⟩ + 8 * ((z / 2 ^ 3) % 2)) := by
  unfold lutVal
  simp only [Xe]
  rw [pow_add, pow_mul, Negacyclic.root_pow_n]
  have h : ((-1 : Int) ^ (z / 2 ^ 3) : Int) = (-1) ^ ((z / 2 ^ 3) % 2) := by
    rw [← Nat.mod_add_div (z / 2 ^ 3) 2, pow_add, pow_mul]
    simp
  rw [h]
  push_cast
  ring

end Stage_evaluate
