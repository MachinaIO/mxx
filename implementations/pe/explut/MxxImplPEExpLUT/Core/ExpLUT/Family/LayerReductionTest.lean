import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerReductionHandlerBounds
import MxxImplPEExpLUT.Core.Utils.Game.CompiledOracle

namespace AdvancedEncryption.ExpLUT.LayerFamily.ReductionSetup
open SigabaNeo SigabaNeo.Tape SigabaNeo.Inline PE.Generic PE.BranchingProgram AdvancedEncryption.ExpLUT.Prog
open Cslib Cslib.Probability

set_option maxRecDepth 14000
set_option maxHeartbeats 1600000
set_option backward.isDefEq.respectTransparency false

variable (S t : ℕ) (hS : 0 < S)
local notation "layers" => (t+1)
local notation "dims" => dimensions (address S) layers
local notation "univ" => Growing.univ S hS layers
local notation "cd" => layerCodes (n := t+1) hS (wordEnc dims layers)
local notation "pw" => PE.paramsWord univ (linearUseParams layers)
local notation "K" => queryWidth S t
local notation "W" => decodedWidth dims
local notation "cap" => stateBound cd W

noncomputable def answerWidth (D : Dims) (n : ℕ) :=
  EncW.fixedSize (mpkEncAt D n) + EncW.fixedSize (keyEnc D) + EncW.fixedSize (ctEncAt D n)

private theorem same_handlers (ref i : CInst dims) :
    handlersP cd (boundedComponents S t hS ref) K [] W = handlersP cd (boundedComponents S t hS i) K [] W := by
  let cs := boundedComponents S t hS
  have a : (cs ref).setupP = (cs i).setupP := rfl
  have b : (cs ref).pubP = (cs i).pubP := rfl
  have c : (cs ref).keyP = (cs i).keyP := rfl
  have d : (cs ref).authP = (cs i).authP := rfl
  have e : (cs ref).chalP = (cs i).chalP := rfl
  funext o
  apply congrArg (fun p => Routine.ofXProg p (startBound cd 0 W))
  change handlerProgP cd (cs ref) K [] o = handlerProgP cd (cs i) K [] o
  simp only [handlerProgP,a,b,c,d,e]

private theorem same_budget (ref i : CInst dims) :
    handlerQ0 (componentBounds S t hS ref) [] = handlerQ0 (componentBounds S t hS i) [] := by
  dsimp only [handlerQ0,glueMP,compTimeP,componentBounds,boundedComponents,components]

private theorem serves (ref i : CInst dims) (A : Machine 3) :
    let cb := componentBounds S t hS i
    HandlesP A (handlersP cd (boundedComponents S t hS ref) K [] W)
      (oracleW (rawSpec S t hS i) (fun _ => (rawSpec S t hS i).setup)) (cd).encState
      (InvS (· = dwR dims (enc dims i)) W (fun _ => True))
      (handlerQ0 cb []) (handlerQ1 cd K []) (answerWidth dims layers) := by
  classical
  intro cb
  rw [same_handlers S t hS ref i]
  refine handlesP (boundedComponents S t hS i) K [] (long_keys S t hS i) cb A (answerWidth dims layers) ?_ ?_ ?_ ?_
  · intro s _
    change ((mpkEncAt dims layers).enc _).length ≤ _
    rw [(mpkEncAt dims layers).length]
    exact (Nat.le_add_right ..).trans (Nat.le_add_right ..)
  · intro s w _ _ sk hs
    change sk ∈ (if h : ∃ F, predicateWord hS layers F = w then _ else PMF.pure []).support at hs
    split at hs
    · rw [PMF.mem_support_map_iff] at hs
      obtain ⟨o,_,rfl⟩ := hs
      rw [List.length_append,(mpkEncAt dims layers).length,(keyEnc dims).length]
      exact Nat.le_add_right ..
    · rw [PMF.mem_support_pure_iff] at hs
      subst sk
      exact Nat.zero_le _
  · exact Nat.zero_le _
  · intro s μ _ ct hs
    change ct ∈ (PMF.pure ((ctEncAt dims layers).enc _)).support at hs
    rw [PMF.mem_support_pure_iff] at hs
    subst ct
    change ((ctEncAt dims layers).enc _).length ≤ _
    rw [(ctEncAt dims layers).length]
    exact Nat.le_add_left ..

/-- One decoded-instance challenger for every circular instance at this index. -/
noncomputable def challenger (A : Machine 3) : Machine :=
  let ref := instR dims []
  let hs := handlersP cd (boundedComponents S t hS ref) K [] W
  let cb := componentBounds S t hS ref
  (A.inlineOracleInit hs pw cap (handlerQ0 cb [] + handlerQ1 cd K []*3) (answerWidth dims layers)).andThenLin
    (Post A.time cap (8*layers) 1)

theorem challenger_law (A : Machine 3) (i : CInst dims) :
    (challenger S t hS A).run (dwR dims (enc dims i)) =
      (game S t hS A i).map (postG (U := univ)) := by
  let w := dwR dims (enc dims i)
  let sp := rawSpec S t hS i
  let inv := InvS (U := univ) (Sig := Raw dims layers) (· = w) W (fun _ => True)
  have init : inv (w,{}) :=
    ⟨rfl,(length_dwR_enc dims i).le,by change (dwR dims (enc dims i)).head? ≠ some false; rw [head_dwR_enc]; decide,Or.inl rfl⟩
  let ref := instR dims []
  have hh := serves S t hS ref i A
  dsimp only at hh
  rw [← same_budget S t hS ref i] at hh
  unfold challenger
  refine runCompiledOracle sp A _ w pw (cd).encState inv cap (handlerQ0 (componentBounds S t hS ref) [])
    (handlerQ1 cd K []) (answerWidth dims layers) (Post A.time cap (8*layers) 1) init rfl
    (fun _ h => length_encState_le h) hh ?_
  intro o st ho hi
  exact run_post cd _ _ o st ho (postOK_of_invS cd hi (length_encState_le hi))

/-- Appending the final distinguisher gives the exact guarded acceptance probability. -/
theorem decoded_test_law (A : Machine 3) (D : Machine) (i : CInst dims) :
    ((challenger S t hS A).andThenGuard D).run (dwR dims (enc dims i)) [true] =
      ((game S t hS A i).bind (guardedOutput (U := univ) D)) true := by
  rw [Machine.run_andThenGuard,challenger_law,PMF.bind_map,PMF.bind_apply,PMF.bind_apply]
  exact tsum_congr fun o => congrArg (_ * ·) (guardedObservation_accept (U := univ) D o)

end AdvancedEncryption.ExpLUT.LayerFamily.ReductionSetup
