import MxxPrimitives.PECore.GrowingBranchingProgram
import MxxPrimitives.PECore.ExpLUT.Family.LayerRegistry

/-!
# Predicate Encryption (`PE`) problem for growing read-once branching programs

Defines the closed SigabaNeo problem `MxxPrimitives.GrowingBranchingPE` for
BTVW weakly attribute-hiding predicate encryption over growing read-once branching
programs (`S = 4` states, one fresh byte per layer), backed by the circular Ring-LWE
assumption with automorphism keys (`MxxStd.Lattices.CircularRingLWE`).
-/

namespace MxxPrimitives

open SigabaNeo SigabaNeo.DSL
open AdvancedEncryption.PE.BranchingProgram

/-- Number of states fixed for the growing branching-program PE problem. -/
abbrev growingBranchingStates : ℕ := 4

/-- Closed SigabaNeo problem for weakly attribute-hiding predicate encryption over
growing read-once branching programs, with predicate encoding left as a hole for
each submission. -/
noncomputable def GrowingBranchingPE
    (Pred : (n : ℕ) → FunctionClass (Growing.univ growingBranchingStates (by decide) n).Attr Bool) :
    SigabaNeo.Primitive :=
  Growing.primitive growingBranchingStates (by decide) Pred

/-- Assumption family owned by `MxxPrimitives.PE`: circular Ring-LWE with automorphism keys. -/
noncomputable def GrowingBranchingPE.assumptions : Unit → SigabaNeo.Assumption :=
  AdvancedEncryption.ExpLUT.LayerFamily.assumptions

/-- Registry owned by `MxxPrimitives.PE`. -/
noncomputable def GrowingBranchingPE.registry : SigabaNeo.Registry :=
  SigabaNeo.Registry.of GrowingBranchingPE.assumptions

end MxxPrimitives
