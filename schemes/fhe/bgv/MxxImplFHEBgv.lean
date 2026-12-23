import MxxImplFHEBgv.NativeProfile
import MxxFHEPrimitive.FHE
import MxxImplFHEBgv.Cost
import MxxImplFHEBgv.Correct
import MxxImplFHEBgv.Security

/-!
# Leveled RNS-BGV Submission (`schemes/fhe/bgv/`)

Closed `sigaba submission` of leveled RNS-BGV over `R_3 = ℤ_3[X]/(X^N + 1)` targeting
`MxxFHEPrimitive.BgvFHE`, independently verifiable against `approved/fhe-bgv.problem.json`.

Stage 1 pairs the independently verified monolithic BGV TM family (`bgvImpl`) with a shared
`LatticeIR` stage design (`MxxImplFHEBgv.design`, zero BGV-specific opcodes), per-opcode TM
contracts (`opTable_spec`), and a concrete PTX-bound native `bgv-54` GPU `ExecGraph`
exporter (`nativeEvalExecGraphJson`). Whole-schedule refinement between `LatticeIR.Compiler`
and `bgvImpl` is Stage 2 work.
-/

namespace MxxImplFHEBgv

open MxxFHEPrimitive SigabaNeo SigabaNeo.DSL SigabaNeo.Lattices LatticeIR

private theorem bgv_cost_of (a : PublicKeyFHE.Alg) (qcost : ℕ → Fin 0 × List Bool → ℕ) :
    CostRate.Matches
      (fun κ => ((compiledImpl κ).machine a).executionCost (qcost κ))
      (bgvClaimedCost a) := by
  convert bgv_cost_matches a using 1
  funext κ
  change ((bgvImpl κ).machine a).executionCost (qcost κ) = _
  congr 1; funext q; exact q.1.elim0

/-- Complete, closed `sigaba submission` of leveled RNS-BGV:
1. Exact homomorphic evaluation of `{add, sub, mul}` over `R_3` (`Pr[EvalError] = 0 ≤ 0`).
2. Exponential IND-CPA security (`growth(2 ^ κ)`) from `GeneralCircularRLWE` + `RingLWE`.
3. Tight polynomial executed cost rates for `KeyGen`, `Enc`, `Eval`, and `Dec`. -/
sigaba submission Bgv : BgvFHE where
  PK := BgvPK κ
  SK := BgvSK κ
  Evk := BgvEvk κ
  CT := BgvCT κ
  implementation := compiledImpl
  cost
    KeyGen := bgvCostGrowth .KeyGen
    Enc    := bgvCostGrowth .Enc
    Eval   := bgvCostGrowth .Eval
    Dec    := bgvCostGrowth .Dec
  Correct assumes nothing
  IndCPASecure assumes CircRLWE, EncRLWE
  proof
    Correct := by
      intro _ I _
      exact bgv_correct I
    IndCPASecure := by
      intro hdeps I _
      have hCirc : Hard (fun κ => (GeneralCircularRLWE.Game (bgvCircParams κ)).problem)
          (BgvFHE.strength.CircRLWE ()) := by
        have h := hdeps _ (List.Mem.head _)
        simpa [Premise.Holds, BgvFHE.registry, Registry.of, BgvFHE.assumptions,
          BgvFHE.premise.CircRLWE, DSL.register, Subst.eval_identity] using h
      have hEnc : Hard (fun κ => (RingLWE.Game (bgvEncParams κ)).problem)
          (BgvFHE.strength.EncRLWE ()) := by
        have h := hdeps _ (List.Mem.tail _ (List.Mem.head _))
        simpa [Premise.Holds, BgvFHE.registry, Registry.of, BgvFHE.assumptions,
          BgvFHE.premise.EncRLWE, DSL.register, Subst.eval_identity] using h
      exact bgv_indcpa hCirc hEnc I
    cost KeyGen := bgv_cost_of .KeyGen _
    cost Enc    := bgv_cost_of .Enc    _
    cost Eval   := bgv_cost_of .Eval   _
    cost Dec    := bgv_cost_of .Dec    _

end MxxImplFHEBgv
