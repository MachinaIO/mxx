import MxxPrimitives.FHE
import MxxImplFHEBgv.Cost
import MxxImplFHEBgv.Correct
import MxxImplFHEBgv.Security

/-!
# Leveled RNS-BGV Submission (`implementations/fhe/bgv/`)

Closed `SigabaNeo` submission of leveled RNS-BGV over `R_3 = ℤ_3[X]/(X^N + 1)` targeting
`MxxPrimitives.BgvFHE`, built directly over the shared `LatticeIR` (`irs/lattice-ir/`) with
**zero** implementation-specific IR opcodes, and independently verifiable against
`approved/fhe-bgv.problem.json`.
-/

namespace MxxImplFHEBgv

open MxxPrimitives SigabaNeo SigabaNeo.DSL SigabaNeo.Lattices LatticeIR

private def bgvStrength : Growth :=
  { c := 32, d := 1, e := 0, c_pos := by decide, growing := Or.inl (by decide) }

/-- Premises required for each requirement of `MxxPrimitives.BgvFHE`:
- `Correct`: unconditional (`[]`),
- `IndCPASecure`: `CircRLWE` (`CircularBgvRLWE.Game`) and `EncRLWE` (`RingLWE.Game`) at
  identity substitution and `growth(2 ^ (32 * κ))`. -/
def bgvDeps : PublicKeyFHE.Req → List (Premise MxxPrimitives.BgvFHE.registry)
  | .Correct => []
  | .IndCPASecure =>
    [ ⟨(0 : Fin 2), (), Subst.identity, bgvStrength⟩,
      ⟨(1 : Fin 2), (), Subst.identity, bgvStrength⟩ ]

/-- Closed submission data owned by `MxxImplFHEBgv`, targeting `MxxPrimitives.BgvFHE`. -/
noncomputable def Bgv.data :
    SigabaNeo.Submission
      (MxxPrimitives.BgvFHE BgvPK BgvSK BgvEvk BgvCT)
      MxxPrimitives.BgvFHE.registry :=
  SigabaNeo.Submission.mk
    []
    compiledImpl
    bgvDeps
    bgvClaimedCost

/-- Closed submission goal owned by `MxxImplFHEBgv`. -/
def Bgv.target : Prop :=
  SigabaNeo.Submission.Goal
    (MxxPrimitives.BgvFHE BgvPK BgvSK BgvEvk BgvCT)
    MxxPrimitives.BgvFHE.assumptions
    Bgv.data

/-- Complete, closed proof of leveled RNS-BGV:
1. Exact homomorphic evaluation of `{add, sub, mul}` over `R_3` (`Pr[EvalError] = 0 ≤ 0`).
2. Exponential IND-CPA security (`growth(2 ^ κ)`) from `CircularBgvRLWE` + `RingLWE`.
3. Tight polynomial executed cost rates for `KeyGen`, `Enc`, `Eval`, and `Dec`. -/
theorem Bgv : Bgv.target := by
  refine ⟨⟨?_, ?_⟩, ?_⟩
  · intro req hdeps I _
    cases req with
    | Correct =>
      exact bgv_correct I
    | IndCPASecure =>
      have hCirc : Hard (fun κ => (CircularBgvRLWE.Game (bgvCircParams κ)).problem) bgvStrength := by
        have h := hdeps ⟨(0 : Fin 2), (), Subst.identity, bgvStrength⟩ (List.Mem.head _)
        simpa [Premise.Holds, BgvFHE.registry, Registry.of, BgvFHE.assumptions, DSL.register] using h
      have hEnc : Hard (fun κ => (RingLWE.Game (bgvEncParams κ)).problem) bgvStrength := by
        have h := hdeps ⟨(1 : Fin 2), (), Subst.identity, bgvStrength⟩ (List.Mem.tail _ (List.Mem.head _))
        simpa [Premise.Holds, BgvFHE.registry, Registry.of, BgvFHE.assumptions, DSL.register] using h
      exact bgv_indcpa hCirc hEnc I
  · intro a
    convert bgv_cost_matches a using 1
    · funext κ
      change ((bgvImpl κ).machine a).executionCost (Bgv.data.oracle.queryCost κ) = _
      congr 1; funext q; exact q.1.elim0
    · rfl
  · intro req d hd
    cases req with
    | Correct => cases hd
    | IndCPASecure =>
      cases hd with
      | head =>
        simp [Premise.Valid, Registry.initial, BgvFHE.assumptions, DSL.register, bgvStrength,
          Subst.identity, Growth.covers, Growth.coeffLe]
      | tail _ hd =>
        cases hd with
        | head =>
          simp [Premise.Valid, Registry.initial, BgvFHE.assumptions, DSL.register, bgvStrength,
            Subst.identity, Growth.covers, Growth.coeffLe]
        | tail _ hd => cases hd

end MxxImplFHEBgv
