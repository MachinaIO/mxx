import MxxImplFHETfhe.Machines
import SigabaNeoStd.Machines.Prog.LeadingDegree

/-!
# Tight Polynomial Cost Proofs for Bootstrapped CGGI TFHE (`MxxImplFHETfhe.Cost`)

Proves `CostRate.Matches` for all four TFHE algorithms (`KeyGen`, `Enc`, `Eval`, `Dec`)
using the full-clock `padClock` machine packages in `MxxImplFHETfhe.Machines`.

The tight degree `4e + 1` measures the padded `padClock` TM family. It does not bound
the optimal degree of the underlying arithmetic or describe native execution time.
-/

namespace MxxImplFHETfhe

open MxxFHEPrimitive SigabaNeo SigabaNeo.Lattices LatticeIR

/-- Claimed tight polynomial growth rate for each TFHE algorithm. -/
noncomputable def tfheCostGrowth : SecretKeyFHE.Alg → Growth
  | .KeyGen => .polynomial ((4 * keyGenPkg.e + 1 : ℕ) : ℚ) (by exact_mod_cast Nat.succ_pos _)
  | .Enc    => .polynomial ((4 * encPkg.e    + 1 : ℕ) : ℚ) (by exact_mod_cast Nat.succ_pos _)
  | .Eval   => .polynomial ((4 * evalPkg.e   + 1 : ℕ) : ℚ) (by exact_mod_cast Nat.succ_pos _)
  | .Dec    => .polynomial ((4 * decPkg.e    + 1 : ℕ) : ℚ) (by exact_mod_cast Nat.succ_pos _)

/-- Claimed tight polynomial cost rate for each TFHE algorithm. -/
noncomputable def tfheClaimedCost (a : SecretKeyFHE.Alg) : CostRate :=
  some (tfheCostGrowth a)

private theorem polyCost_tfheClock_add (c e desc : ℕ) :
    PolyCost (fun κ => tfheClock c e κ + desc) (4 * e + 1) := by
  refine ⟨c * (10 ^ 7 + 1) ^ e + 1 + desc, fun κ => ?_⟩
  unfold tfheClock tfheInputBound
  have h1 : 1 ≤ (κ + 1) ^ 4 := Nat.one_le_pow 4 (κ + 1) (Nat.succ_pos κ)
  have h2 : 10 ^ 7 * (κ + 1) ^ 4 + 1 ≤ (10 ^ 7 + 1) * (κ + 1) ^ 4 := by omega
  have hpow : (10 ^ 7 * (κ + 1) ^ 4 + 1) ^ e ≤ (10 ^ 7 + 1) ^ e * (κ + 1) ^ (4 * e) := by
    calc (10 ^ 7 * (κ + 1) ^ 4 + 1) ^ e
        ≤ ((10 ^ 7 + 1) * (κ + 1) ^ 4) ^ e := Nat.pow_le_pow_left h2 e
      _ = (10 ^ 7 + 1) ^ e * ((κ + 1) ^ 4) ^ e := mul_pow _ _ _
      _ = (10 ^ 7 + 1) ^ e * (κ + 1) ^ (4 * e) := by rw [← pow_mul]
  have h4e : (κ + 1) ^ (4 * e) ≤ (κ + 1) ^ (4 * e + 1) :=
    Nat.pow_le_pow_right (Nat.succ_pos κ) (Nat.le_succ _)
  have hterm1 : c * (10 ^ 7 * (κ + 1) ^ 4 + 1) ^ e ≤ c * (10 ^ 7 + 1) ^ e * (κ + 1) ^ (4 * e + 1) := by
    calc c * (10 ^ 7 * (κ + 1) ^ 4 + 1) ^ e
        ≤ c * ((10 ^ 7 + 1) ^ e * (κ + 1) ^ (4 * e)) := Nat.mul_le_mul_left c hpow
      _ = c * (10 ^ 7 + 1) ^ e * (κ + 1) ^ (4 * e) := by ring
      _ ≤ c * (10 ^ 7 + 1) ^ e * (κ + 1) ^ (4 * e + 1) := Nat.mul_le_mul_left _ h4e
  have hdesc : desc ≤ desc * (κ + 1) ^ (4 * e + 1) :=
    Nat.le_mul_of_pos_right desc (Nat.pow_pos (Nat.succ_pos κ))
  calc c * (10 ^ 7 * (κ + 1) ^ 4 + 1) ^ e + (κ + 1) ^ (4 * e + 1) + desc
      ≤ c * (10 ^ 7 + 1) ^ e * (κ + 1) ^ (4 * e + 1) + 1 * (κ + 1) ^ (4 * e + 1) +
          desc * (κ + 1) ^ (4 * e + 1) := by
        simpa [one_mul] using Nat.add_le_add (Nat.add_le_add hterm1 le_rfl) hdesc
    _ = (c * (10 ^ 7 + 1) ^ e + 1 + desc) * (κ + 1) ^ (4 * e + 1) := by ring

private theorem tightCost_of_tfheClock
    (costFn : ℕ → ℕ) (c e desc : ℕ)
    (heq : ∀ κ, costFn κ = tfheClock c e κ + desc) :
    CostRate.Matches costFn (some (.polynomial ((4 * e + 1 : ℕ) : ℚ) (by exact_mod_cast Nat.succ_pos _))) := by
  have hupper : LeadingDegree costFn (4 * e + 1) := by
    have hfun : costFn = fun κ => tfheClock c e κ + desc := funext heq
    rw [hfun]
    exact LeadingDegree.of_polyCost (polyCost_tfheClock_add c e desc)
  apply TightCost.of_polynomial _ (hupper.costLe (Nat.succ_pos _)) 1
  exact Filter.Eventually.of_forall fun κ => by
    rw [Rat.cast_natCast, Real.rpow_natCast, heq κ, one_mul]
    have h1 : κ ^ (4 * e + 1) ≤ (κ + 1) ^ (4 * e + 1) :=
      Nat.pow_le_pow_left (Nat.le_succ κ) _
    have h2 : (κ + 1) ^ (4 * e + 1) ≤ tfheClock c e κ + desc :=
      (Nat.le_add_left _ _).trans (Nat.le_add_right _ _)
    exact_mod_cast h1.trans h2

theorem tfhe_cost_matches (a : SecretKeyFHE.Alg) :
    CostRate.Matches
      (fun κ => ((tfheImpl κ).machine a).executionCost (fun q => q.1.elim0))
      (tfheClaimedCost a) := by
  cases a with
  | KeyGen => exact tightCost_of_tfheClock _ keyGenPkg.c keyGenPkg.e _ fun κ => keyGenPkg.execCost _
  | Enc    => exact tightCost_of_tfheClock _ encPkg.c    encPkg.e    _ fun κ => encPkg.execCost _
  | Eval   => exact tightCost_of_tfheClock _ evalPkg.c   evalPkg.e   _ fun κ => evalPkg.execCost _
  | Dec    => exact tightCost_of_tfheClock _ decPkg.c    decPkg.e    _ fun κ => decPkg.execCost _

end MxxImplFHETfhe
