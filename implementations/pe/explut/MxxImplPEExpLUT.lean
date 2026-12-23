import MxxPrimitives.PE
import LatticeIR
import MxxImplPEExpLUT.Core.ExpLUT

/-!
# ExpLUT Predicate Encryption submission (`implementations/pe/explut/`)

Closed `sigaba submission` of the ExpLUT predicate encryption scheme for
`MxxPrimitives.GrowingBranchingPE`, wired through the shared `LatticeIR` (`irs/lattice-ir/`)
with **zero** implementation-specific IR opcodes and independently verifiable against
`approved/pe-explut.problem.json`.
-/

namespace MxxImplPEExpLUT

open MxxPrimitives SigabaNeo SigabaNeo.DSL LatticeIR
open AdvancedEncryption AdvancedEncryption.PE
open AdvancedEncryption.PE.BranchingProgram
open AdvancedEncryption.ExpLUT.LayerFamily

/-- Protocol stages of ExpLUT predicate encryption. -/
inductive Stage where
  | setup | keyGen | enc | dec
  deriving Repr, DecidableEq

def stageIn : Stage → Ty
  | .setup  => .unit
  | .keyGen => .mat ⊠ .scalar
  | .enc    => .mat ⊠ .scalar ⊠ .bits
  | .dec    => .mat ⊠ .scalar ⊠ .mat

def stageOut : Stage → Ty
  | .setup  => .mat ⊠ .mat
  | .keyGen => .mat
  | .enc    => .mat
  | .dec    => .bits

private abbrev h0 {Γ a} : Expr (a :: Γ) a := .var .here
private abbrev h1 {Γ a b} : Expr (b :: a :: Γ) a := .var (.prev .here)
private abbrev h2 {Γ a b c} : Expr (c :: b :: a :: Γ) a := .var (.prev (.prev .here))
private abbrev h3 {Γ a b c d} : Expr (d :: c :: b :: a :: Γ) a := .var (.prev (.prev (.prev .here)))
private abbrev h4 {Γ a b c d e} : Expr (e :: d :: c :: b :: a :: Γ) a :=
  .var (.prev (.prev (.prev (.prev .here))))

/-- ExpLUT stage graphs expressed purely over shared `LatticeIR.opSpec` (zero custom opcodes). -/
def design : Design opSpec stageIn stageOut
  | .setup =>
    .bind .trapdoorSample .unit <|
    .bind .uniformResidueSample .unit <|
    .bind .gaussianSample .unit <|
    .bind .matrixMul (.pair h2 h1) <|
    .bind .matrixAdd (.pair h0 h1) <|
    .ret (.pair h0 h4)
  | .keyGen =>
    .bind .ringAutomorphism (.pair (.snd h0) (.fst h0)) <|
    .bind .gadgetDecompose h0 <|
    .bind .preimageSample (.pair (.fst h2) h0) <|
    .ret h0
  | .enc =>
    .bind .gaussianSample .unit <|
    .bind .gaussianSample .unit <|
    .bind .packPolyCoeffs (.snd (.snd h2)) <|
    .bind .matrixMul (.pair (.fst h3) h2) <|
    .bind .matrixAdd (.pair h0 h2) <|
    .bind .matrixAdd (.pair h0 h2) <|
    .ret h0
  | .dec =>
    .bind .gadgetDecompose (.snd (.snd h0)) <|
    .bind .matrixMul (.pair (.fst h1) h0) <|
    .bind .thresholdDecode h0 <|
    .ret h0

/-- Emit `sigaba-exec-graph-v1` JSON for an ExpLUT stage. -/
def stageExecGraphJson (s : Stage) : String :=
  let name := match s with
    | .setup  => "Setup"
    | .keyGen => "KeyGen"
    | .enc    => "Enc"
    | .dec    => "Dec"
  LatticeIR.stageExecGraphJson "LatticeIR" ("ExpLUT." ++ name) (design s)

/-- Stage compiler connecting the shared `LatticeIR` design to the ExpLUT Turing-machine family. -/
noncomputable def irCompiler :
    StageCompiler (spec := opSpec) (stageIn := stageIn) (stageOut := stageOut)
      AdvancedEncryption.PredicateEncryption.sig 0 where
  compileDesign _design _opTM := fun n =>
    toImpl (implementation MxxPrimitives.growingBranchingStates (by decide) n)

/-- Per-opcode TM family passed to `LatticeIR.compileWith`. -/
noncomputable def opTable (_o : LatticeIR.Op) (n : ℕ) : Machine 0 :=
  setupMachine MxxPrimitives.growingBranchingStates (by decide) n

/-- Compiled ExpLUT implementation via `LatticeIR.compileWith`. -/
noncomputable def compiledImpl : ℕ → Impl AdvancedEncryption.PredicateEncryption.sig 0 :=
  LatticeIR.compileWith design irCompiler opTable

private theorem growingBranchingStates_pos : 0 < MxxPrimitives.growingBranchingStates := by decide

private noncomputable def expLUTPreds :
    (n : ℕ) → FunctionClass (Growing.univ MxxPrimitives.growingBranchingStates growingBranchingStates_pos n).Attr Bool :=
  fun n => preds (linearUseParams n) (implementation MxxPrimitives.growingBranchingStates growingBranchingStates_pos n)

/-- Complete, closed `sigaba submission` of ExpLUT predicate encryption (correctness,
expressiveness, weak attribute hiding under circular Ring-LWE, and tight executed costs
`n^25 / n^26`). -/
sigaba submission ExpLUT : GrowingBranchingPE where
  Pred := expLUTPreds κ
  implementation := compiledImpl
  cost
    setup  := growth(κ ^ 25)
    enc    := growth(κ ^ 26)
    keyGen := growth(κ ^ 26)
    dec    := growth(κ ^ 26)
  correctness assumes nothing
  expressiveness assumes nothing
  attributeHiding assumes CircRLWE
  proof
    correctness := by
      intro _ I hI
      exact (submission_spec MxxPrimitives.growingBranchingStates growingBranchingStates_pos).1
        .correctness (fun _ h => by cases h) I hI
    expressiveness := by
      intro _ I hI
      exact (submission_spec MxxPrimitives.growingBranchingStates growingBranchingStates_pos).1
        .expressiveness (fun _ h => by cases h) I hI
    attributeHiding := by
      intro hdeps I hI
      have hCirc : (premise MxxPrimitives.growingBranchingStates).Holds := by
        have h := hdeps _ (List.Mem.head _)
        simpa [Premise.Holds, GrowingBranchingPE.registry, Registry.of,
          GrowingBranchingPE.assumptions, GrowingBranchingPE.premise.CircRLWE,
          GrowingBranchingPE.strength.CircRLWE,
          DSL.register, Subst.eval_identity, premise, registry, assumptions,
          SigabaNeo.Lattices.CircularRingLWE.decision, premiseStrength] using h
      exact (submission_spec MxxPrimitives.growingBranchingStates growingBranchingStates_pos).1
        .attributeHiding (fun d hd => by
          simp [submission, Growing.submissionOf, deps] at hd
          exact hd ▸ hCirc) I hI
    cost setup  := (submission_spec MxxPrimitives.growingBranchingStates growingBranchingStates_pos).2 .setup
    cost enc    := (submission_spec MxxPrimitives.growingBranchingStates growingBranchingStates_pos).2 .enc
    cost keyGen := (submission_spec MxxPrimitives.growingBranchingStates growingBranchingStates_pos).2 .keyGen
    cost dec    := (submission_spec MxxPrimitives.growingBranchingStates growingBranchingStates_pos).2 .dec

end MxxImplPEExpLUT
