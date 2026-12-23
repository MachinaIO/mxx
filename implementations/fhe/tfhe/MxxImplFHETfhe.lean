import MxxImplFHETfhe.NativeProfile
import MxxPrimitives.FHE
import MxxImplFHETfhe.Cost
import MxxImplFHETfhe.Correct
import MxxImplFHETfhe.Security

/-!
# Bootstrapped CGGI TFHE Submission (`implementations/fhe/tfhe/`)

Closed `sigaba submission` of bootstrapped symmetric-key CGGI TFHE over `Bool` with universal
`NAND` gate targeting `MxxPrimitives.TfheFHE`, built over the shared `LatticeIR`
(`irs/lattice-ir/`) plus ONLY the TFHE-local `tfhe.blind_rotation` opcode, and independently
verifiable against `approved/fhe-tfhe.problem.json`.
-/

namespace MxxImplFHETfhe

open MxxPrimitives SigabaNeo SigabaNeo.DSL SigabaNeo.Lattices LatticeIR

private theorem tfhe_cost_of (a : SecretKeyFHE.Alg) (qcost : ℕ → Fin 0 × List Bool → ℕ) :
    CostRate.Matches
      (fun κ => ((compiledImpl κ).machine a).executionCost (qcost κ))
      (tfheClaimedCost a) := by
  convert tfhe_cost_matches a using 1
  funext κ
  change ((tfheImpl κ).machine a).executionCost (qcost κ) = _
  congr 1; funext q; exact q.1.elim0

/-- Complete, closed `sigaba submission` of bootstrapped CGGI TFHE:
1. Exact homomorphic `NAND` evaluation (`Pr[EvalError] = 0 ≤ 1 / 2^κ`).
2. Exponential IND-CPA security (`growth(2 ^ κ)`) with `κ` encryption oracle queries from
   `CircularTfhe`.
3. Tight polynomial executed cost rates for `KeyGen`, `Enc`, `Eval`, and `Dec`. -/
sigaba submission Tfhe : TfheFHE where
  SK := TfheSK κ
  Evk := TfheEvk κ
  CT := TfheCT κ
  implementation := compiledImpl
  cost
    KeyGen := tfheCostGrowth .KeyGen
    Enc    := tfheCostGrowth .Enc
    Eval   := tfheCostGrowth .Eval
    Dec    := tfheCostGrowth .Dec
  Correct assumes nothing
  IndCPASecure assumes CircTFHE
  proof
    Correct := by
      intro _ I _
      exact tfhe_correct I
    IndCPASecure := by
      intro hdeps I _
      have hCirc : Hard (fun κ => (CircularTfhe.Game (tfheCircParams κ)).problem)
          (TfheFHE.strength.CircTFHE ()) := by
        have h := hdeps _ (List.Mem.head _)
        simpa [Premise.Holds, TfheFHE.registry, Registry.of, TfheFHE.assumptions,
          TfheFHE.premise.CircTFHE, DSL.register, Subst.eval_identity] using h
      exact tfhe_indcpa hCirc I
    cost KeyGen := tfhe_cost_of .KeyGen _
    cost Enc    := tfhe_cost_of .Enc    _
    cost Eval   := tfhe_cost_of .Eval   _
    cost Dec    := tfhe_cost_of .Dec    _

end MxxImplFHETfhe
