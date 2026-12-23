import MxxStd.Examples.RegevPKE.Prepare
import MxxStd.Examples.RegevPKE.Inline
import MxxStd.Examples.RegevPKE.Reduction
import MxxStd.Machines.Inline.Output
import MxxStd.Machines.Compose.LinCost

/-!
# The closed decision machine

Initialize the table from an encoded decision instance, run the adversary
with the five inlined handlers, then discard the encoded private state.
The transition table of this machine does not depend on the instance.
-/

namespace SigabaNeo.Examples.RegevPKE
open SigabaNeo.Lattices Cslib Cslib.Probability Matrix
open SigabaNeo.DSL SigabaNeo.Foundations
open ROM
noncomputable section
namespace CPA
open SigabaNeo.Inline

def pairBound (κ : ℕ) := budget κ + 2 + 2 * Handler.stateBound κ

def simulator (κ : ℕ) (M : Machine 5) (b : Bool) : Machine :=
  (Loader.prepare κ).andThenLin
    ((Handler.inline κ b M).andThenLin (outputMachine (pairBound κ)))

set_option maxHeartbeats 650000 in
theorem realizes (κ : ℕ) (M : Machine 5) (hm : M.cost ≤ budget κ) (b : Bool) :
    Realizes κ M b (simulator κ M b) := by
  have ht : M.time ≤ budget κ := (Nat.le_add_right _ M.descLen).trans hm
  intro p
  rw [simulator,Machine.run_andThenLin_andThenLin,Loader.run_prepare,PMF.bind_map,PMF.bind_bind]
  unfold simulate
  congr 1
  funext ρ
  rw [Function.comp_apply, Handler.run_inline M ht, PMF.bind_map]
  rw [interaction,← run_limited _ _ _ _ ht, PMF.map]
  apply PMF.bind_congr_support
  intro z hz
  obtain ⟨ho,hu⟩ := Handler.final_bounds M ht ρ p b z hz
  exact run_outputMachine (n := pairBound κ) z.1 (Handler.encode ρ p z.2) (by
    rw [length_pairOut,pairBound]
    omega)

/-- The multiplicative overhead is uniform in the adversary. -/
def factor (κ : ℕ) (b : Bool) :=
  (Loader.prepare κ).andThenLinFactor *
    (500000 * initFactor (Handler.routines κ b) (Handler.stepTime κ b) (answerBound κ)
      (input κ).length (Handler.stateBound κ) * (outputMachine (pairBound κ)).cost)

theorem cost_simulator (κ : ℕ) (M : Machine 5) (b : Bool) :
    (simulator κ M b).cost ≤ factor κ b * M.cost := by
  apply (Machine.cost_andThenLin_andThenLin_le_mul (Loader.prepare κ) (Handler.inline κ b M)
    (outputMachine (pairBound κ))).trans
  have h := M.cost_inlineOracleInit_le (Handler.routines κ b) (input κ)
    (Handler.stateBound κ) (Handler.stepTime κ b) (answerBound κ)
  unfold Handler.inline factor
  exact (Nat.mul_le_mul_left _ (Nat.mul_le_mul_right _ (Nat.mul_le_mul_left 500000 h))).trans
    (le_of_eq (by ring))

end CPA
end

end SigabaNeo.Examples.RegevPKE
