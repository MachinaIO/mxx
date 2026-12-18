import LHReadout
import LHSmudgeLast

/-!
# The readout chain's member sum as a smudge

A decoder's smudge chain (`chain_<D>_544`) concludes with the member sum
`Σ_m lutVal T (δ_m) X^m (t, 1) G` for the readout table `T`; `smudgeout_<D>` reads the smudge
`smudgePoly δ'` with odd digits `δ'`. For the readout table the two agree with
`δ' = readoutDigit ∘ δ` (`readout_sum`).
-/

set_option autoImplicit false

namespace Stage_evaluate

open Mxx.Primitives MxxRuntime MxxExponentLut LHProof
open scoped BigOperators

/-- The readout table as LUT entries. -/
noncomputable def readoutT : Fin 8 → ErrorPoly 8 := fun k ↦ ((Stage_obfuscate.readoutTable k : Int) : ErrorPoly 8)

theorem lutVal_readout (z : Nat) : lutVal readoutT z = ((readoutDigit z : Int) : ErrorPoly 8) := by
  unfold lutVal readoutT readoutDigit
  push_cast
  rfl

/-- **The readout member sum is a smudge** with the odd digits `readoutDigit ∘ δ`. -/
theorem readout_sum {sm tp : ErrorPoly 8} {G : ExactMatrix modulus_0 8 1 25}
    {K : Fin 2 → Fin 2 → ExactMatrix modulus_0 8 1 25} {R : Fin 2 → ExactMatrix modulus_0 8 1 25} {B : Nat}
    (δ : Fin 8 → Nat)
    (h : Rel sm K (∑ m : Fin 8, fun j ↦ reducePoly modulus_0 8 (lutVal readoutT (δ m) * Xe (m : Nat) *
      unitPair tp j) • G) R B) :
    Rel sm K (fun j ↦ reducePoly modulus_0 8 (smudgePoly (fun m ↦ readoutDigit (δ m)) * unitPair tp j) • G)
      R B := by
  refine Rel.target_eq h (funext fun j ↦ ?_)
  rw [Finset.sum_apply]
  simp only [smudgePoly, lutVal_readout, Finset.sum_mul, map_sum, Finset.sum_smul]

/-- **A member sum as one polynomial**: `Σ_m lutVal T (δ_m) X^m (t, 1) G = σ (t, 1) G` for
`σ = Σ_m lutVal T (δ_m) X^m` (the fresh CBD error `freshout_<D>` reads). -/
theorem member_sum (T : Fin 8 → ErrorPoly 8) {sm tp : ErrorPoly 8} {G : ExactMatrix modulus_0 8 1 25}
    {K : Fin 2 → Fin 2 → ExactMatrix modulus_0 8 1 25} {R : Fin 2 → ExactMatrix modulus_0 8 1 25} {B : Nat}
    (δ : Fin 8 → Nat)
    (h : Rel sm K (∑ m : Fin 8, fun j ↦ reducePoly modulus_0 8 (lutVal T (δ m) * Xe (m : Nat) *
      unitPair tp j) • G) R B) :
    Rel sm K (fun j ↦ reducePoly modulus_0 8 ((∑ m : Fin 8, lutVal T (δ m) * Xe (m : Nat)) * unitPair tp j) • G)
      R B := by
  refine Rel.target_eq h (funext fun j ↦ ?_)
  rw [Finset.sum_apply]
  simp only [Finset.sum_mul, map_sum, Finset.sum_smul]

/-- The digits of a readout member sum are odd and at most `7`. -/
theorem readout_digits (δ : Fin 8 → Nat) :
    (∀ m, Odd (readoutDigit (δ m))) ∧ ∀ m, |readoutDigit (δ m)| ≤ 7 :=
  ⟨fun _ ↦ (readoutDigit_odd _).1, fun _ ↦ (readoutDigit_odd _).2⟩

end Stage_evaluate
