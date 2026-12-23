import MxxStd.Foundations.MerklePuzzle.CorrectGlue
import MxxStd.Foundations.MerklePuzzle.SecureGlue
import MxxStd.Foundations.MerklePuzzle.AliceOne
import MxxStd.Foundations.MerklePuzzle.AliceTwo
import MxxStd.Foundations.MerklePuzzle.BobOne

/-! # The `MerklePuzzle` submission

The submission of docs/DSL.md, §9.6, assembled from the three machines and the two glue theorems.

* `implOf bobM`: the implementation with the machines `alice₁Machine`, `bobM` and `alice₂Machine`.
  `Alice₁` and `Bob` are `randomized`; `Alice₂` is not, and its machine is deterministic
  (`alice₂Machine_deterministic`).
* `hasLaws_implOf`: the machine laws (`MachineSpec.HasLaws`), from the laws of each machine.
* `spec_implOf`: `Spec P R (sub (implOf bobM) (costOf d hd))` through `Interface.spec_of_lazy`,
  with the costs `Alice₁ = growth(κ ^ 3)`, `Bob = growth(κ ^ d)`, `Alice₂ = growth(κ ^ 3)`, the
  queries charged `O.queryCost κ q = κ + |q.2|`.
* `impl := implOf bobMachine`, `cost := costOf 4 _`, and `spec : Spec P R (sub impl cost)`.
* `MerklePuzzle` proves the full DSL target, including initial validity.

The assembly is first stated for any Bob machine family `bobM` given with its law (`BobLaw`) and a
tight cost, then instantiated with `bobMachine` (degree `4`).
-/

namespace SigabaNeo.MerklePuzzle.Submission

open Cslib SigabaNeo SigabaNeo.DSL SigabaNeo.Foundations
open SigabaNeo.MerklePuzzle.Interface (ImplFam O P R sub spec_of_lazy)
open SigabaNeo.MerklePuzzle.MachineSpec (HasLaws Realizes bob msg₁ pw N₀ alice₁Machine
  alice₁Machine_realizes alice₁_tightCost alice₂Machine alice₂Machine_realizes
  alice₂Machine_deterministic alice₂_tightCost bobMachine bobMachine_realizes bob_tightCost)

/-- The queries of both channels cost `κ + |x|`. -/
theorem queryCost_eq (κ : ℕ) (q : Fin O.ops × List Bool) : O.queryCost κ q = κ + q.2.length := by
  rcases q with ⟨i, x⟩
  fin_cases i <;> rfl

/-- The law Bob's machine must have: the Bob conjunct of `HasLaws`. -/
def BobLaw (bobM : ℕ → Machine 2) : Prop :=
  ∀ κ (a : Fin κ → List Bool), (∀ i, (a i).length ≤ quadraticTagLen κ) →
    Realizes (bobM κ) (encodeTuple [pw κ, if κ < N₀ then [] else msg₁ a]) (bob κ a)

/-- The implementation from the three machines. -/
noncomputable def implOf (bobM : ℕ → Machine 2) : ImplFam := fun κ =>
  { machine := fun a => match a with
      | .Alice₁ => alice₁Machine κ
      | .Bob => bobM κ
      | .Alice₂ => alice₂Machine κ
    deterministic := fun a h => by
      cases a
      · exact absurd h (by decide)
      · exact absurd h (by decide)
      · exact alice₂Machine_deterministic κ }

/-- The machine laws of `implOf bobM`. -/
theorem hasLaws_implOf (bobM : ℕ → Machine 2) (hB : BobLaw bobM) : HasLaws (implOf bobM) :=
  ⟨alice₁Machine_realizes, hB, alice₂Machine_realizes⟩

/-- The claimed costs: `Alice₁` and `Alice₂` cubic, `Bob` of degree `d`. -/
def costOf (d : ℚ) (hd : 0 < d) : KeyAgreement.Alg → CostRate
  | .Alice₁ => ((.polynomial 3 (by norm_num) : Growth) : CostRate)
  | .Bob => ((.polynomial d hd : Growth) : CostRate)
  | .Alice₂ => ((.polynomial 3 (by norm_num) : Growth) : CostRate)

/-- The tight costs of the three machines, queries charged by `O.queryCost`. -/
theorem costs_implOf (bobM : ℕ → Machine 2) (d : ℚ) (hd : 0 < d)
    (hBc : TightCost (fun κ => (bobM κ).executionCost (O.queryCost κ)) (.polynomial d hd)) :
    ∀ a, CostRate.Matches (fun κ => ((implOf bobM κ).machine a).executionCost (O.queryCost κ))
      (costOf d hd a) := by
  intro a
  cases a
  · exact alice₁_tightCost (fun κ => O.queryCost κ) fun κ q => (queryCost_eq κ q).le
  · exact hBc
  · exact alice₂_tightCost (fun κ => O.queryCost κ)

/-- **The submission's `Spec`**, for any Bob machine with its law and a tight cost. -/
theorem spec_implOf (bobM : ℕ → Machine 2) (hB : BobLaw bobM) (d : ℚ) (hd : 0 < d)
    (hBc : TightCost (fun κ => (bobM κ).executionCost (O.queryCost κ)) (.polynomial d hd)) :
    SigabaNeo.Spec P R (sub (implOf bobM) (costOf d hd)) :=
  spec_of_lazy (implOf bobM) (costOf d hd)
    (CorrectGlue.correctTarget_of_hasLaws _ (hasLaws_implOf bobM hB))
    (SecureGlue.secureTarget_of_hasLaws _ (hasLaws_implOf bobM hB))
    (costs_implOf bobM d hd hBc)

/-! ### The submission -/

/-- The implementation: `alice₁Machine`, `bobMachine`, `alice₂Machine`. -/
noncomputable def impl : ImplFam := implOf bobMachine

/-- The claimed costs: `Alice₁ = growth(κ ^ 3)`, `Bob = growth(κ ^ 4)`, `Alice₂ = growth(κ ^ 3)`. -/
def cost : KeyAgreement.Alg → CostRate := costOf 4 (by norm_num)

/-- **The submission's `Spec`.** -/
theorem spec : SigabaNeo.Spec P R (sub impl cost) :=
  spec_implOf bobMachine bobMachine_realizes 4 (by norm_num)
    (bob_tightCost (fun κ => O.queryCost κ) fun κ q => (queryCost_eq κ q).le)

/-! ### The DSL block -/

set_option linter.dupNamespace false in
/-- **Merkle's puzzle** (docs/DSL.md, §9.6): key agreement with a quadratic gap in the
random-oracle model, with no assumption. -/
sigaba submission MerklePuzzle : QuadraticKeyAgreement where
  M₁ M₂ St Key := Bits
  implementation := impl
  cost
    Alice₁ := growth(κ ^ 3)
    Bob    := growth(κ ^ 4)
    Alice₂ := growth(κ ^ 3)
  oracles := [RO]
  Correct assumes nothing
  Secure  assumes nothing
  proof
    Correct := spec.1 .Correct
    Secure := spec.1 .Secure
    cost Alice₁ := spec.2 .Alice₁
    cost Bob := spec.2 .Bob
    cost Alice₂ := spec.2 .Alice₂

end SigabaNeo.MerklePuzzle.Submission
