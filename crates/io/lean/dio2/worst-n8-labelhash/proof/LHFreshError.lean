import LHCbdIndex
import LHObfSwitchStep

/-!
# Sharp coefficient bounds for refreshed rows

The toy CBD value table contains only zero and one. Its signed LUT output is an integer
of absolute value at most one, for every PRF index. Placing one such integer at each distinct
monomial `X^m`, `m < 8`, preserves this bound coefficient by coefficient. These facts are
independent of the PRF selectors and apply to every refreshed object and the secret sampler.
-/

set_option autoImplicit false
set_option maxHeartbeats 4000000

namespace Stage_evaluate

open Mxx.Primitives MxxRuntime MxxExponentLut LHProof
open scoped BigOperators

/-- The signed integer read from the toy CBD value table. -/
def freshDigit (z : Nat) : Int :=
  (-1) ^ (z / 2 ^ 3) * Stage_obfuscate.table_r13
    ⟨z % 2 ^ 3, Nat.mod_lt _ (by positivity)⟩

/-- The polynomial LUT value is the integer CBD digit. -/
theorem lutVal_freshDigit (z : Nat) :
    lutVal (fun k ↦ (Stage_obfuscate.table_r13 k : ErrorPoly 8)) z =
      (freshDigit z : ErrorPoly 8) := by
  simp [lutVal, freshDigit]

/-- Every signed CBD table value is bounded by one. -/
theorem freshDigit_bound (z : Nat) : (freshDigit z).natAbs ≤ 1 := by
  have htab : ∀ k : Fin 8, (Stage_obfuscate.table_r13 k).natAbs ≤ 1 := by
    intro k
    fin_cases k <;> decide
  unfold freshDigit
  rw [Int.natAbs_mul, Int.natAbs_pow]
  simpa using htab ⟨z % 2 ^ 3, Nat.mod_lt _ (by positivity)⟩

/-- Distinct in-range monomials carry their own integer coefficients. -/
theorem placed_digits_coeff (v : Fin 8 → Int) (i : Fin 8) :
    (∑ m : Fin 8, (v m : ErrorPoly 8) * Xe (m : Nat)).coeff i = v i := by
  rw [Negacyclic.coeff_sum]
  have hterm : ∀ m : Fin 8,
      Negacyclic.coeff ((v m : ErrorPoly 8) * Xe (m : Nat)) i =
        if i.val = m.val then v m else 0 := by
    intro m
    rw [show (v m : ErrorPoly 8) = algebraMap ℤ (ErrorPoly 8) (v m) from
      (eq_intCast _ _).symm,
      Negacyclic.coeff_smul, Xe, coeff_root_pow_lt (by norm_num) m.isLt]
    split_ifs <;> simp
  rw [Finset.sum_congr rfl (fun m _ ↦ hterm m)]
  simp only [Fin.val_inj, Finset.sum_ite_eq, Finset.mem_univ, if_true]

/-- The fresh error has coefficient bound one for arbitrary PRF indices. -/
theorem fresh_error_bound (z : Fin 8 → Nat) (i : Fin 8) :
    ((∑ m : Fin 8,
      lutVal (fun k ↦ (Stage_obfuscate.table_r13 k : ErrorPoly 8)) (z m) *
        Xe (m : Nat)).coeff i).natAbs ≤ 1 := by
  simp only [lutVal_freshDigit, placed_digits_coeff]
  exact freshDigit_bound _

end Stage_evaluate
