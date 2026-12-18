import LHFreshError
import LHNoiseTarget

/-!
# The secret sampler's target and source-row errors

The sampler uses table `r11`, whereas the refreshed object errors use table `r13`.
Both are binary, but they are distinct tables. The sampler's actual LUT digits
define the next integer mask, with coefficient bound one. Its ciphertext relation
then supplies a single bounded error witness for the decoder combination rows.
-/

set_option autoImplicit false
set_option maxHeartbeats 4000000

namespace Stage_evaluate

open Mxx.Primitives MxxRuntime MxxExponentLut LHProof Mxx.ExponentLut.Refresh
open scoped BigOperators

/-- The integer digit selected by the secret sampler's signed LUT. -/
def samplerDigit (z : Nat) : Int :=
  (-1) ^ (z / 2 ^ 3) * Stage_obfuscate.table_r11
    ⟨z % 2 ^ 3, Nat.mod_lt _ (by positivity)⟩

/-- The new integer mask, defined by the sampler's actual PRF indices. -/
noncomputable def samplerMask (z : Fin 8 → Nat) : ErrorPoly 8 :=
  ∑ m : Fin 8, (samplerDigit (z m) : ErrorPoly 8) * Xe (m : Nat)

/-- The signed sampler LUT is precisely its integer digit. -/
theorem lutVal_samplerDigit (z : Nat) :
    lutVal (fun k ↦ (Stage_obfuscate.table_r11 k : ErrorPoly 8)) z =
      (samplerDigit z : ErrorPoly 8) := by
  simp [lutVal, samplerDigit]

/-- Every sampler digit has absolute value at most one. -/
theorem samplerDigit_bound (z : Nat) : (samplerDigit z).natAbs ≤ 1 := by
  have ht : ∀ k : Fin 8, (Stage_obfuscate.table_r11 k).natAbs ≤ 1 := by
    intro k
    fin_cases k <;> decide
  unfold samplerDigit
  rw [Int.natAbs_mul, Int.natAbs_pow]
  simpa using ht ⟨z % 2 ^ 3, Nat.mod_lt _ (by positivity)⟩

/-- The sampler mask has sharp coefficient bound one, for every PRF index family. -/
theorem samplerMask_bound (z : Fin 8 → Nat) : polyNorm (samplerMask z) ≤ 1 := by
  apply polyNorm_le_of_coeff
  intro i
  rw [samplerMask, placed_digits_coeff]
  exact samplerDigit_bound _

/-- The sampler chain's sum target is the new mask times the payload pair. -/
theorem sampler_target {q m : Nat} (G : ExactMatrix q 8 1 m) (tp : ErrorPoly 8)
    (z : Fin 8 → Nat) :
    (∑ k : Fin 8, fun j ↦ reducePoly q 8
      (lutVal (fun a ↦ (Stage_obfuscate.table_r11 a : ErrorPoly 8)) (z k) *
        Xe (k : Nat) * unitPair tp j) • G) =
      fun j ↦ reducePoly q 8 (samplerMask z * unitPair tp j) • G := by
  rw [fresh_target]
  simp only [lutVal_samplerDigit, samplerMask]

/-- One error family supplies both source-row equations; it does not depend on decoder calls. -/
theorem sampler_source_rows {q m : Nat} {G : ExactMatrix q 8 1 m} {sm tp : ErrorPoly 8}
    {A : Fin 2 → Fin 2 → ExactMatrix q 8 1 m} {c : Fin 2 → ExactMatrix q 8 1 m}
    {B : Nat} {z : Fin 8 → Nat}
    (h : Rel sm A (∑ k : Fin 8, fun j ↦ reducePoly q 8
      (lutVal (fun a ↦ (Stage_obfuscate.table_r11 a : ErrorPoly 8)) (z k) *
        Xe (k : Nat) * unitPair tp j) • G) c B) :
    ∃ e : Fin 2 → ErrorMatrix 8 1 m, (∀ j, CoeffBound (e j) B) ∧
      ∀ j, c j = maskPart (reducePoly q 8 sm) (fun a ↦ A a j) -
        reducePoly q 8 (samplerMask z * unitPair tp j) • G + reduceMatrix q 8 1 m (e j) := by
  rw [sampler_target] at h
  obtain ⟨e, he, hc⟩ := h
  exact ⟨e, he, hc⟩

/-- The sampler's second row targets the new mask, as required by every refresh decoder. -/
theorem sampler_second_row {q m : Nat} {G : ExactMatrix q 8 1 m} {sm tp : ErrorPoly 8}
    {A : Fin 2 → Fin 2 → ExactMatrix q 8 1 m} {c : Fin 2 → ExactMatrix q 8 1 m}
    {B : Nat} {z : Fin 8 → Nat}
    (h : Rel sm A (∑ k : Fin 8, fun j ↦ reducePoly q 8
      (lutVal (fun a ↦ (Stage_obfuscate.table_r11 a : ErrorPoly 8)) (z k) *
        Xe (k : Nat) * unitPair tp j) • G) c B) :
    ∃ e : ErrorMatrix 8 1 m, CoeffBound e B ∧
      c 1 = maskPart (reducePoly q 8 sm) (fun a ↦ A a 1) -
        reducePoly q 8 (samplerMask z) • G + reduceMatrix q 8 1 m e := by
  obtain ⟨e, he, hc⟩ := sampler_source_rows h
  refine ⟨e 1, he 1, ?_⟩
  simpa [unitPair] using hc 1

end Stage_evaluate
