import MxxPrimitives.FHE
import MxxImplFHETfhe.Cost
import MxxImplFHETfhe.Correct
import MxxImplFHETfhe.Security

/-!
# Bootstrapped CGGI TFHE Submission (`implementations/fhe/tfhe/`)

Closed `SigabaNeo` submission of bootstrapped symmetric-key CGGI TFHE over `Bool` with universal
`NAND` gate targeting `MxxPrimitives.TfheFHE`, built over the shared `LatticeIR`
(`irs/lattice-ir/`) plus ONLY the TFHE-local `tfhe.blind_rotation` opcode, and independently
verifiable against `approved/fhe-tfhe.problem.json`.
-/

namespace MxxImplFHETfhe

open MxxPrimitives SigabaNeo SigabaNeo.DSL SigabaNeo.Lattices LatticeIR

private def tfheStrength : Growth :=
  { c := 32, d := 1, e := 0, c_pos := by decide, growing := Or.inl (by decide) }

/-- Premises required for each requirement of `MxxPrimitives.TfheFHE`:
- `Correct`: unconditional (`[]`),
- `IndCPASecure`: `CircTFHE` (`CircularTfhe.Game`) at identity substitution and
  `growth(2 ^ (32 * κ))`. -/
def tfheDeps : SecretKeyFHE.Req → List (Premise MxxPrimitives.TfheFHE.registry)
  | .Correct => []
  | .IndCPASecure =>
    [ ⟨(0 : Fin 1), (), Subst.identity, tfheStrength⟩ ]

/-- Closed submission data owned by `MxxImplFHETfhe`, targeting `MxxPrimitives.TfheFHE`. -/
noncomputable def Tfhe.data :
    SigabaNeo.Submission
      (MxxPrimitives.TfheFHE TfheSK TfheEvk TfheCT)
      MxxPrimitives.TfheFHE.registry :=
  SigabaNeo.Submission.mk
    []
    compiledImpl
    tfheDeps
    tfheClaimedCost

/-- Closed submission goal owned by `MxxImplFHETfhe`. -/
def Tfhe.target : Prop :=
  SigabaNeo.Submission.Goal
    (MxxPrimitives.TfheFHE TfheSK TfheEvk TfheCT)
    MxxPrimitives.TfheFHE.assumptions
    Tfhe.data

/-- Complete, closed proof of bootstrapped CGGI TFHE:
1. Exact homomorphic `NAND` evaluation (`Pr[EvalError] = 0 ≤ 1 / 2^κ`).
2. Exponential IND-CPA security (`growth(2 ^ κ)`) with `κ` encryption oracle queries from
   `CircularTfhe`.
3. Tight polynomial executed cost rates for `KeyGen`, `Enc`, `Eval`, and `Dec`. -/
theorem Tfhe : Tfhe.target := by
  refine ⟨⟨?_, ?_⟩, ?_⟩
  · intro req hdeps I _
    cases req with
    | Correct =>
      exact tfhe_correct I
    | IndCPASecure =>
      have hCirc : Hard (fun κ => (CircularTfhe.Game (tfheCircParams κ)).problem) tfheStrength := by
        have h := hdeps ⟨(0 : Fin 1), (), Subst.identity, tfheStrength⟩ (List.Mem.head _)
        simpa [Premise.Holds, TfheFHE.registry, Registry.of, TfheFHE.assumptions, DSL.register] using h
      exact tfhe_indcpa hCirc I
  · intro a
    convert tfhe_cost_matches a using 1
    · funext κ
      change ((tfheImpl κ).machine a).executionCost (Tfhe.data.oracle.queryCost κ) = _
      congr 1; funext q; exact q.1.elim0
    · rfl
  · intro req d hd
    cases req with
    | Correct => cases hd
    | IndCPASecure =>
      cases hd with
      | head =>
        simp [Premise.Valid, Registry.initial, TfheFHE.assumptions, DSL.register, tfheStrength,
          Subst.identity, Growth.covers, Growth.coeffLe]
      | tail _ hd => cases hd

end MxxImplFHETfhe
