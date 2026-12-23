import MxxPEPrimitive.PECore.GrowingBranchingProgram
import SigabaNeoStd.Lattices.Estimator.CircularMersenne
import SigabaNeoStd.Lattices.Automorphism.Basis

/-!
# Predicate Encryption (`PE`) problem for growing read-once branching programs

Defines the closed SigabaNeo problem `MxxPEPrimitive.GrowingBranchingPE` using
`sigaba problem` over `AdvancedEncryption.PredicateEncryption` (`sigaba primitive`) for
weakly attribute-hiding predicate encryption over growing read-once branching programs
(`S = 4` states, one fresh byte per layer), backed by circular Ring-LWE with automorphism
keys (`SigabaNeo.Lattices.CircularRingLWE.Game`).
-/

namespace MxxPEPrimitive

open SigabaNeo SigabaNeo.DSL SigabaNeo.Lattices
open AdvancedEncryption AdvancedEncryption.PE.BranchingProgram

/-- Number of states fixed for the growing branching-program PE problem. -/
abbrev growingBranchingStates : ℕ := 4

/-- Circular Ring-LWE parameter schedule for growing read-once branching programs with `S`
states and `κ` security layers (definitionally identical to
`AdvancedEncryption.ExpLUT.LayerFamily.latticeParameters S κ`). -/
noncomputable def growingBranchingLatticeParams (S n : ℕ) : CircularRingLWE.Params :=
  let b := Nat.clog 2 (S * 256)
  let u := (b + 16) * (n + 1)
  let e := b + 1 + 2 * (n + 1).log2
  let N := 2 ^ e
  let K := 1024 * u ^ 2
  let mb := 3 * (N * K) + 408 * u
  let mCirc := mb + K + 1 + K * (b * 2)
  let jList := List.ofFn fun j : Fin (b * 2) =>
    let k : Fin b × Fin 2 := finProdFinEquiv.symm j
    let exp := if k.2 = 0 then 2 ^ (k.1 : ℕ) else 2 ^ b - 2 ^ (k.1 : ℕ)
    gGen N (2 ^ b) ^ exp
  Estimator.CircularMersenne.circParams N K mCirc (by
    have hu : 1 ≤ u := Nat.mul_pos (by omega) (Nat.succ_pos _)
    have : 1 ≤ u ^ 2 := Nat.one_le_pow 2 u hu
    omega) jList K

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
      p := growingBranchingLatticeParams growingBranchingStates κ
      strength growth(2 ^ (7 * κ))

end MxxPEPrimitive
