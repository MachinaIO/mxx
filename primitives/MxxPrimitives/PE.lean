import MxxPrimitives.PECore.GrowingBranchingProgram
import MxxPrimitives.PECore.ExpLUT.Family.LayerRegistry

/-!
# Predicate Encryption (`PE`) problem for growing read-once branching programs

Defines the closed SigabaNeo problem `MxxPrimitives.GrowingBranchingPE` using
`sigaba problem` over `AdvancedEncryption.PredicateEncryption` (`sigaba primitive`) for
weakly attribute-hiding predicate encryption over growing read-once branching programs
(`S = 4` states, one fresh byte per layer), backed by circular Ring-LWE with automorphism
keys (`SigabaNeo.Lattices.CircularRingLWE.Game`).
-/

namespace MxxPrimitives

open SigabaNeo SigabaNeo.DSL SigabaNeo.Lattices
open AdvancedEncryption AdvancedEncryption.PE.BranchingProgram

/-- Number of states fixed for the growing branching-program PE problem. -/
abbrev growingBranchingStates : ℕ := 4

/-- Closed SigabaNeo problem for weakly attribute-hiding predicate encryption over
growing read-once branching programs, with predicate encoding left as a hole for
each submission. -/
sigaba problem GrowingBranchingPE : PredicateEncryption where
  U := Growing.univ growingBranchingStates (by decide)
  p := linearUseParams
  target := growth(2 ^ κ)
  Pred := ?
  implementation := ?
  cost setup enc keyGen dec := ?
  assumptions
    CircRLWE := CircularRingLWE.Game
      p := AdvancedEncryption.ExpLUT.LayerFamily.latticeParameters growingBranchingStates κ
      strength growth(2 ^ (7 * κ))

end MxxPrimitives
