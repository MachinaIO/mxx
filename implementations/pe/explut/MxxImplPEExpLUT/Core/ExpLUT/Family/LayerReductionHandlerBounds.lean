import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerReductionComponents
import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerReductionSetupCost
import MxxImplPEExpLUT.Core.Utils.Game.HandlersPCost

namespace AdvancedEncryption.ExpLUT.LayerFamily.ReductionSetup
open SigabaNeo SigabaNeo.Tape PE.Generic PE.BranchingProgram AdvancedEncryption.ExpLUT.Prog

set_option maxRecDepth 12000
set_option backward.isDefEq.respectTransparency false

private def clearWork : Tape.Prog 472 :=
  setTapes (fun _ => []) ((List.finRange 472).filter (· ≠ 0))

private def finish (p : XProg 472) : XProg 472 := p.seq (.prog clearWork)

private theorem finish_width (p : XProg 472) (l : Fin 472 → ℕ) :
    (finish p).lenBoundT l ≤ io2 (R := 470) (p.lenBoundT l 0) 0 0 := by
  intro j
  change clearWork.lenBoundT (p.lenBoundT l) j ≤ _
  rw [clearWork,setTapes_lengths]
  by_cases h : j = 0
  · subst j; simp [io2]
  · simp [io2,h,show j.val ≠ 0 from fun e => h (Fin.ext e)]

private theorem clear_output (w : List Bool) :
    (XProg.prog clearWork).law (io2 (R := 470) w [] []) = PMF.pure (io2 (R := 470) w [] []) := by
  rw [clearWork,XProg.law_prog,Tape.Prog.law_eq_run_of_coinFree _ (setTapes_det ..),setTapes_run]
  congr 1
  funext j
  by_cases h : j = 0
  · simp [h]
  · simp [io2,h,show j.val ≠ 0 from fun e => h (Fin.ext e)]

private theorem finish_pure {p : XProg 472} {s w} (law : p.law s = PMF.pure (io2 (R := 470) w [] [])) :
    (finish p).law s = PMF.pure (io2 (R := 470) w [] []) := by
  rw [finish,XProg.law_seq,law,PMF.pure_bind,clear_output]

private theorem finish_map {p : XProg 472} {s} {μ : PMF (List Bool)}
    (law : p.law s = μ.map (fun w => io2 (R := 470) w [] [])) :
    (finish p).law s = μ.map (fun w => io2 (R := 470) w [] []) := by
  rw [finish,XProg.law_seq,law,PMF.bind_map]
  exact congrArg μ.bind (funext clear_output)

variable (S t : ℕ) (hS : 0 < S)
local notation "layers" => (t+1)
local notation "dims" => dimensions (address S) layers
local notation "cd" => layerCodes (n := layers) hS (wordEnc dims layers)

private theorem cleared_width {R : ℕ} (l : Fin (R+2) → ℕ) :
    (setTapes (fun _ => []) ((List.finRange (R+2)).filter (· ≠ 0))).lenBoundT l ≤ io2 (R := R) (l 0) 0 0 := by
  intro j
  rw [setTapes_lengths]
  by_cases h : j = 0
  · simp [h,io2]
  · simp [io2,h,show j.val ≠ 0 from fun e => h (Fin.ext e)]

/-- Public-key and challenge programs clear scratch at the component boundary even for
arbitrary length bounds. Key, authorization and setup already clear their scratch. -/
noncomputable def boundedComponents (i : CInst dims) :
    Comps 470 cd (rawSpec S t hS i) (fun _ => (rawSpec S t hS i).setup) (· = dwR dims (enc dims i)) (fun _ => True) :=
  let cs := components S t hS i
  { cs with
    pubP := finish cs.pubP, chalP := finish cs.chalP
    wf_pub := ⟨cs.wf_pub,setTapes_wf ..⟩, wf_chal := ⟨cs.wf_chal,setTapes_wf ..⟩
    law_pub := fun s h => finish_pure (cs.law_pub s h)
    law_chal := fun s μ h => finish_map (cs.law_chal s μ h) }

private theorem width_after_clear {R : ℕ} (l : Fin (R+2) → ℕ) :
    let last := setTapes (fun _ => []) ((List.finRange (R+2)).filter (· ≠ 0))
    last.lenBoundT l ≤ io2 (R := R) (last.lenBoundT l 0) 0 0 := by
  dsimp only
  have e : (setTapes (fun _ => []) ((List.finRange (R+2)).filter (· ≠ 0))).lenBoundT l 0 = l 0 := by
    rw [setTapes_lengths]; simp
  rw [e]
  exact cleared_width l

private theorem auth_width (l : Fin 5 → ℕ) :
    (Authorization.program hS t).lenBoundT l ≤ io2 (R := 3) ((Authorization.program hS t).lenBoundT l 0) 0 0 := by
  exact width_after_clear (R := 3) _

set_option maxHeartbeats 1800000 in
noncomputable def componentBounds (i : CInst dims) :
    CompBoundsP (boundedComponents S t hS i) (queryWidth S t) (decodedWidth dims) := by
  let cs := components S t hS i
  let secret := 8*(workspaceSize dims layers + handlerInput dims layers + 1)
  let key := io2 (R := 470) (sigBound cd (decodedWidth dims)) (queryWidth S t) 0
  let auth := io2 (R := 3) (queryWidth S t) (8*layers) 0
  let chal := io2 (R := 470) (sigBound cd (decodedWidth dims)) 1 0
  refine ⟨secret,cs.pubP.lenBoundT (io2 (R := 470) secret 0 0) 0,cs.keyP.lenBoundT key 0,
    (Authorization.program hS t).lenBoundT auth 0,cs.chalP.lenBoundT chal 0,?_,?_,?_,?_,?_⟩
  · exact (setupHandler_resources S t (by decide : 38 ≤ 470)).2
  · exact finish_width cs.pubP _
  · change (KeyOracle.handler hS t).lenBoundT key ≤ io2 (R := 470) ((KeyOracle.handler hS t).lenBoundT key 0) 0 0
    exact KeyOracle.handler_width hS t key
  · apply RingBTVW.Prog.lenBoundT_liftP_le (by decide : 3 ≤ 470) (.prog (Authorization.program hS t))
    exact auth_width S t hS auth
  · exact finish_width cs.chalP chal

theorem publicHandler_loops (i : CInst dims) : (boundedComponents S t hS i).pubP.flat.BoundedLoops matrixDepth :=
  ⟨.map _ _ (publicProgram_loops ..),.straight (setTapes_loopFree ..)⟩

theorem challengeHandler_loops (i : CInst dims) : (boundedComponents S t hS i).chalP.flat.BoundedLoops cipherDepth := by
  refine ⟨.map _ _ ?_,.straight (setTapes_loopFree ..)⟩
  exact ⟨⟨trivial,challengeProgram_loops ..⟩,trivial,challengeProgram_loops ..⟩

theorem component_output {p : XProg 472} (l : Fin 472 → ℕ) :
    p.lenBoundT l 0 = (finish p).lenBoundT l 0 := by
  change _ = clearWork.lenBoundT _ 0
  rw [clearWork,setTapes_lengths]
  simp

end AdvancedEncryption.ExpLUT.LayerFamily.ReductionSetup
