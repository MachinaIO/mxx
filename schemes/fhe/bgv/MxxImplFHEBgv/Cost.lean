import MxxImplFHEBgv.Machines
import SigabaNeoStd.Machines.Prog.LeadingDegree

/-!
# Tight Polynomial Cost Proofs for Leveled RNS-BGV (`MxxImplFHEBgv.Cost`)

Proves `CostRate.Matches` for all four BGV algorithms (`KeyGen`, `Enc`, `Eval`, `Dec`)
using the full-clock `padClock` machine packages in `MxxImplFHEBgv.Machines`.

The tight degree `3e + 1` measures the padded `padClock` TM family. It does not bound
the optimal degree of the underlying arithmetic or describe native execution time.
-/

namespace MxxImplFHEBgv

open MxxFHEPrimitive SigabaNeo SigabaNeo.Lattices LatticeIR

/-- Claimed tight polynomial growth rate for each BGV algorithm. -/
noncomputable def bgvCostGrowth : PublicKeyFHE.Alg → Growth
  | .KeyGen => .polynomial ((3 * keyGenPkg.e + 1 : ℕ) : ℚ) (by exact_mod_cast Nat.succ_pos _)
  | .Enc    => .polynomial ((3 * encPkg.e    + 1 : ℕ) : ℚ) (by exact_mod_cast Nat.succ_pos _)
  | .Eval   => .polynomial ((3 * evalPkg.e   + 1 : ℕ) : ℚ) (by exact_mod_cast Nat.succ_pos _)
  | .Dec    => .polynomial ((3 * decPkg.e    + 1 : ℕ) : ℚ) (by exact_mod_cast Nat.succ_pos _)

/-- Claimed tight polynomial cost rate for each BGV algorithm. -/
noncomputable def bgvClaimedCost (a : PublicKeyFHE.Alg) : CostRate :=
  some (bgvCostGrowth a)

private theorem polyCost_bgvClock_add (c e desc : ℕ) :
    PolyCost (fun κ => bgvClock c e κ + desc) (3 * e + 1) := by
  refine ⟨c * 60001 ^ e + 1 + desc, fun κ => ?_⟩
  unfold bgvClock bgvInputBound
  have h1 : 1 ≤ (κ + 1) ^ 3 := Nat.one_le_pow 3 (κ + 1) (Nat.succ_pos κ)
  have h2 : 60000 * (κ + 1) ^ 3 + 1 ≤ 60001 * (κ + 1) ^ 3 := by omega
  have hpow : (60000 * (κ + 1) ^ 3 + 1) ^ e ≤ 60001 ^ e * (κ + 1) ^ (3 * e) := by
    calc (60000 * (κ + 1) ^ 3 + 1) ^ e
        ≤ (60001 * (κ + 1) ^ 3) ^ e := Nat.pow_le_pow_left h2 e
      _ = 60001 ^ e * ((κ + 1) ^ 3) ^ e := mul_pow _ _ _
      _ = 60001 ^ e * (κ + 1) ^ (3 * e) := by rw [← pow_mul]
  have h3e : (κ + 1) ^ (3 * e) ≤ (κ + 1) ^ (3 * e + 1) :=
    Nat.pow_le_pow_right (Nat.succ_pos κ) (Nat.le_succ _)
  have hterm1 : c * (60000 * (κ + 1) ^ 3 + 1) ^ e ≤ c * 60001 ^ e * (κ + 1) ^ (3 * e + 1) := by
    calc c * (60000 * (κ + 1) ^ 3 + 1) ^ e
        ≤ c * (60001 ^ e * (κ + 1) ^ (3 * e)) := Nat.mul_le_mul_left c hpow
      _ = c * 60001 ^ e * (κ + 1) ^ (3 * e) := by ring
      _ ≤ c * 60001 ^ e * (κ + 1) ^ (3 * e + 1) := Nat.mul_le_mul_left _ h3e
  have hdesc : desc ≤ desc * (κ + 1) ^ (3 * e + 1) :=
    Nat.le_mul_of_pos_right desc (Nat.pow_pos (Nat.succ_pos κ))
  calc c * (60000 * (κ + 1) ^ 3 + 1) ^ e + (κ + 1) ^ (3 * e + 1) + desc
      ≤ c * 60001 ^ e * (κ + 1) ^ (3 * e + 1) + 1 * (κ + 1) ^ (3 * e + 1) +
          desc * (κ + 1) ^ (3 * e + 1) := by
        simpa [one_mul] using Nat.add_le_add (Nat.add_le_add hterm1 le_rfl) hdesc
    _ = (c * 60001 ^ e + 1 + desc) * (κ + 1) ^ (3 * e + 1) := by ring

private theorem tightCost_of_bgvClock
    (costFn : ℕ → ℕ) (c e desc : ℕ)
    (heq : ∀ κ, costFn κ = bgvClock c e κ + desc) :
    CostRate.Matches costFn (some (.polynomial ((3 * e + 1 : ℕ) : ℚ) (by exact_mod_cast Nat.succ_pos _))) := by
  have hupper : LeadingDegree costFn (3 * e + 1) := by
    have hfun : costFn = fun κ => bgvClock c e κ + desc := funext heq
    rw [hfun]
    exact LeadingDegree.of_polyCost (polyCost_bgvClock_add c e desc)
  apply TightCost.of_polynomial _ (hupper.costLe (Nat.succ_pos _)) 1
  exact Filter.Eventually.of_forall fun κ => by
    rw [Rat.cast_natCast, Real.rpow_natCast, heq κ, one_mul]
    have h1 : κ ^ (3 * e + 1) ≤ (κ + 1) ^ (3 * e + 1) :=
      Nat.pow_le_pow_left (Nat.le_succ κ) _
    have h2 : (κ + 1) ^ (3 * e + 1) ≤ bgvClock c e κ + desc :=
      (Nat.le_add_left _ _).trans (Nat.le_add_right _ _)
    exact_mod_cast h1.trans h2

theorem bgv_cost_matches (a : PublicKeyFHE.Alg) :
    CostRate.Matches
      (fun κ => ((bgvImpl κ).machine a).executionCost (fun q => q.1.elim0))
      (bgvClaimedCost a) := by
  cases a with
  | KeyGen => exact tightCost_of_bgvClock _ keyGenPkg.c keyGenPkg.e _ fun κ => keyGenPkg.execCost _
  | Enc    => exact tightCost_of_bgvClock _ encPkg.c    encPkg.e    _ fun κ => encPkg.execCost _
  | Eval   => exact tightCost_of_bgvClock _ evalPkg.c   evalPkg.e   _ fun κ => evalPkg.execCost _
  | Dec    => exact tightCost_of_bgvClock _ decPkg.c    decPkg.e    _ fun κ => decPkg.execCost _

end MxxImplFHEBgv
