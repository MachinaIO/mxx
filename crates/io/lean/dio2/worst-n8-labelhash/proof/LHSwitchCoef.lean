import LHObfSwitchStep
import LHObfSwitchMonoStep
import LHReadout

/-!
# The refresh LUTs' switching coefficients in the evaluation's terms

The obfuscation's coefficient of branch `i` of each refresh LUT is the evaluation's generic
`lutCoef T i` for the LUT's table: the integer tables of `r10`, `r11`, `r13` as constants, the
monomial tables of `r8`, `r9` as exponents.
-/

set_option autoImplicit false

namespace Stage_evaluate

open Mxx.Primitives MxxRuntime MxxExponentLut LHProof

theorem coef_int_eq (tab : Fin 8 → Int) (i : Nat) :
    ((Stage_obfuscate.inv8 : Nat) : ExactPoly modulus_0 8) * ∑ k : Fin 8, ((tab k : Int) : ExactPoly modulus_0 8) *
      X modulus_0 ^ ((MxxIR.selectInt (Int.ofNat i) [1, 3, 5, 7, 9, 11, 13, 15]).toNat * (2 * 8 - k)) =
    lutCoef (fun k ↦ ((tab k : Int) : ErrorPoly 8)) i := by
  unfold lutCoef
  simp only [map_intCast]

theorem coef_mono_eq (tab : Fin 8 → Nat) (i : Nat) :
    ((Stage_obfuscate.inv8 : Nat) : ExactPoly modulus_0 8) * ∑ k : Fin 8, X modulus_0 ^ tab k *
      X modulus_0 ^ ((MxxIR.selectInt (Int.ofNat i) [1, 3, 5, 7, 9, 11, 13, 15]).toNat * (2 * 8 - k)) =
    lutCoef (fun k ↦ Xe (tab k)) i := by
  unfold lutCoef
  simp only [reducePoly_Xe]

theorem coef_r8_eq (i : Nat) : Stage_obfuscate.coef_r8 i = lutCoef (fun k ↦ Xe (Stage_obfuscate.table_r8 k)) i :=
  coef_mono_eq _ i
theorem coef_r9_eq (i : Nat) : Stage_obfuscate.coef_r9 i = lutCoef (fun k ↦ Xe (Stage_obfuscate.table_r9 k)) i :=
  coef_mono_eq _ i
theorem coef_r10_eq (i : Nat) :
    Stage_obfuscate.coef_r10 i = lutCoef (fun k ↦ ((Stage_obfuscate.table_r10 k : Int) : ErrorPoly 8)) i :=
  coef_int_eq _ i
theorem coef_r11_eq (i : Nat) :
    Stage_obfuscate.coef_r11 i = lutCoef (fun k ↦ ((Stage_obfuscate.table_r11 k : Int) : ErrorPoly 8)) i :=
  coef_int_eq _ i
theorem coef_r13_eq (i : Nat) :
    Stage_obfuscate.coef_r13 i = lutCoef (fun k ↦ ((Stage_obfuscate.table_r13 k : Int) : ErrorPoly 8)) i :=
  coef_int_eq _ i

end Stage_evaluate
