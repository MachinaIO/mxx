import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerReductionTest
import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerSecurity
import SigabaNeoStd.Machines.Inline.InitStructCost

namespace AdvancedEncryption.ExpLUT.LayerFamily.ReductionSetup
open SigabaNeo SigabaNeo.Tape SigabaNeo.Inline PE.Generic PE.BranchingProgram AdvancedEncryption.ExpLUT.Prog
open Cslib

variable (S t : ℕ) (hS : 0 < S)
local notation "layers" => (t+1)
local notation "dims" => dimensions (address S) layers
local notation "univ" => Growing.univ S hS layers
local notation "cd" => layerCodes (n := t+1) hS (wordEnc dims layers)
local notation "pw" => PE.paramsWord univ (linearUseParams layers)
local notation "K" => queryWidth S t
local notation "W" => decodedWidth dims
local notation "cap" => stateBound cd W
local notation "ref" => instR dims []

/-- The overhead for one security index is independent of both adversarial machines. -/
noncomputable def testFactor : ℕ :=
  let hs := handlersP cd (boundedComponents S t hS ref) K [] W
  let cb := componentBounds S t hS ref
  chainConst (decoder S layers) (Post 0 cap (8*layers) 1) hs (handlerQ0 cb [] + handlerQ1 cd K []*3)
    (answerWidth dims layers) cap (postA cap (8*layers) 1 + postB cap (8*layers) 1) (pw).length


private theorem cost_compiled_test {m : ℕ} (P : Machine) (H : Fin 3 → Routine (m+3))
    (input : List Bool) (E Q L nA : ℕ) (A : Machine 3) (D : Machine) :
    (P.andThenLin (((A.inlineOracleInit H input E Q L).andThenLin (Post A.time E nA 1)).andThenGuard D)).cost ≤
      chainConst P (Post 0 E nA 1) H Q L E (postA E nA 1+postB E nA 1) input.length * A.cost * D.cost := by
  have h := Machine.cost_chain_le P (Post A.time E nA 1) D A H input E Q L _
    (RingBTVW.time_post_le_cost A E nA 1)
  unfold chainConst chainStates chainTapes at h ⊢
  rw [states_post A.time 0 E E,tapes_post A.time 0 E E] at h
  exact h

theorem registryTest_cost (A : Machine 3) (D : Machine) :
    ((decoder S (t+1)).andThenLin ((challenger S t hS A).andThenGuard D)).cost ≤ testFactor S t hS*A.cost*D.cost :=
  cost_compiled_test (decoder S layers) (handlersP cd (boundedComponents S t hS ref) K [] W) pw cap
    (handlerQ0 (componentBounds S t hS ref) [] + handlerQ1 cd K []*3) (answerWidth dims layers) (8*layers) A D

attribute [local irreducible] challenger decoder game Machine.andThenGuard Machine.andThenLin

private theorem compose_accept (size n : ℕ) (M : Machine) (i : CInst (dimensions (address size) n))
    {p : ENNReal} (ok : M.run (dwR (dimensions (address size) n) (enc (dimensions (address size) n) i)) [true] = p) :
    ((decoder size n).andThenLin M).run (enc (dimensions (address size) n) i) [true] = p := by
  rw [compose_run]; exact ok

theorem registryTest_law (A : Machine 3) (D : Machine) (i : CInst dims) :
    ((decoder S (t+1)).andThenLin ((challenger S t hS A).andThenGuard D)).run (enc dims i) [true] =
      ((game S t hS A i).bind (guardedOutput (U := univ) D)) true := by
  apply compose_accept S layers _ i
  exact decoded_test_law S t hS A D i

attribute [local irreducible] testFactor

/-- An actual test machine witnesses the registry test for every pair of adversaries. -/
theorem instance_tests (S : ℕ) (hS : 0 < S) :
    InstanceTests S hS (fun n => testFactor S (n-1) hS) := by
  apply Filter.Eventually.of_forall
  intro t A D _
  refine ⟨(decoder S (t+1)).andThenLin ((challenger S t hS A).andThenGuard D),?_,registryTest_law S t hS A D⟩
  have h := registryTest_cost S t hS A D
  have prod : A.cost*D.cost ≤ (A.cost+D.cost)^2 := by
    rw [pow_two]
    exact Nat.mul_le_mul (Nat.le_add_right ..) (Nat.le_add_left ..)
  have bound := h.trans ((Nat.mul_assoc ..).le.trans (Nat.mul_le_mul_left _ prod))
  change (((decoder S (t+1)).andThenLin ((challenger S t hS A).andThenGuard D)).cost : ℝ) ≤ (testFactor S t hS : ℝ)*((A.cost+D.cost : ℕ) : ℝ)^2
  exact_mod_cast bound

end AdvancedEncryption.ExpLUT.LayerFamily.ReductionSetup
