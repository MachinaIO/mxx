import LHReadout
import LHSmudgeLast

/-!
# The targets of a decoder's noise chains

A PRF chain (`LHChainStep`) ends in a member sum encoding `Σ_m lutVal T (z_m) X^m (t, 1) G`. For the
smudge chain, `T` is the readout table, so the sum is `smudgePoly δ` with the odd readout digits
`δ_m = readoutDigit z_m` (`smudge_target`); for the fresh-noise chain it is `σ = Σ_m lutVal T (z_m)
X^m` for the CBD table `T` (`fresh_target`). These are the targets `smudgeout_*` and `freshout_*`
read.
-/

set_option autoImplicit false

namespace Stage_evaluate

open Mxx.Primitives MxxRuntime MxxExponentLut LHProof
open scoped BigOperators

/-- The member placement exponents `fmod(·, 8)` of a PRF chain's LUTs (`hexp` and the loop's
exponent of `chain_*`): affine in the loop indices with coefficients divisible by `8`, so `0` for
member `0` and `i + 1` for member `i + 1`. -/
macro "exp_tac" : tactic => `(tactic| (
  simp only [Int.ofNat_eq_natCast,
    Int.fdiv_eq_ediv_of_nonneg _ (by norm_num : (0 : Int) ≤ 25),
    Int.fmod_eq_emod_of_nonneg _ (by norm_num : (0 : Int) ≤ 25),
    Int.fmod_eq_emod_of_nonneg _ (by norm_num : (0 : Int) ≤ 8),
    show Int.fdiv 44000 5500 = 8 by decide, show Int.fdiv 8800 1100 = 8 by decide]
  omega))

/-- The readout table as an 8-branch LUT table. -/
noncomputable def readoutT : Fin 8 → ErrorPoly 8 :=
  fun k ↦ ((Stage_obfuscate.readoutTable k : Int) : ErrorPoly 8)

theorem lutVal_readout (z : Nat) :
    lutVal readoutT z = ((readoutDigit z : Int) : ErrorPoly 8) := by
  simp [lutVal, readoutT, readoutDigit]

/-- **The smudge chain's target** is `smudgePoly` of the readout digits. -/
theorem smudge_target {q : Nat} {m : Nat} (G : ExactMatrix q 8 1 m) (tp : ErrorPoly 8)
    (δ : Fin 8 → Nat) :
    (∑ k : Fin 8, fun j ↦ reducePoly q 8 (lutVal readoutT (δ k) * Xe (k : Nat) * unitPair tp j) • G) =
      fun j ↦ reducePoly q 8
        (smudgePoly (fun k ↦ readoutDigit (δ k)) * unitPair tp j) • G := by
  funext j
  rw [Finset.sum_apply]
  simp only [smudgePoly, lutVal_readout, Finset.sum_mul, map_sum, Finset.sum_smul]

/-- **The fresh-noise chain's target** is `σ (t, 1) G` for `σ = Σ_k lutVal T (z_k) X^k`. -/
theorem fresh_target {q : Nat} {m : Nat} (G : ExactMatrix q 8 1 m) (T : Fin 8 → ErrorPoly 8)
    (tp : ErrorPoly 8) (z : Fin 8 → Nat) :
    (∑ k : Fin 8, fun j ↦ reducePoly q 8 (lutVal T (z k) * Xe (k : Nat) * unitPair tp j) • G) =
      fun j ↦ reducePoly q 8 ((∑ k : Fin 8, lutVal T (z k) * Xe (k : Nat)) * unitPair tp j) • G := by
  funext j
  rw [Finset.sum_apply]
  simp only [Finset.sum_mul, map_sum, Finset.sum_smul]

/-- The readout digits are odd and at most `7` in absolute value. -/
theorem readout_digits (δ : Fin 8 → Nat) :
    (∀ k, Odd (readoutDigit (δ k))) ∧ ∀ k, |readoutDigit (δ k)| ≤ 7 :=
  ⟨fun k ↦ (readoutDigit_odd _).1, fun k ↦ (readoutDigit_odd _).2⟩

end Stage_evaluate
