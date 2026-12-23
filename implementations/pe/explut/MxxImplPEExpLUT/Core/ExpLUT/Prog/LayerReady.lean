import MxxImplPEExpLUT.Core.ExpLUT.Prog.LayerPrefix
import MxxImplPEExpLUT.Core.ExpLUT.Prog.EncReadyTail

namespace AdvancedEncryption.ExpLUT.Prog.EncW.Layer

open SigabaNeo SigabaNeo.Encode SigabaNeo.Lattices SigabaNeo.Lattices.Algo
  SigabaNeo.Lattices.Algo.NegaG SigabaNeo.Tape SigabaNeo.Tape.Prog Matrix
open PE.BranchingProgram

variable (D : Dims) (states : ℕ) {t : ℕ} (mpk : MPK (setting D) (Wb D) (Jh D) (Fin (t+1))) (x : Growing.Attribute (t+1)) (μ : Bool)
  (r : EncCoins (setting D) (Wb D) (Jh D) (Fin (t+1)))

noncomputable def readyCore : Store 321 := preparedState D (t+1) states mpk x μ r ∘ coreTape



set_option maxRecDepth 100000 in
set_option maxHeartbeats 8000000 in
theorem ready_bOK : BPhaseOK D (readyCore D states mpk x μ r ∘ bSlot) := by
  constructor
  · intro i hi
    fin_cases i <;> simp [readyCore, preparedState, loadedState, initEval, publicWrites, coinWrites, templateInitOps, zeroInit, InitOp.eval, finRange8, bSlot, helperSlot, autSlot, tailSlot, phaseSlot, coreTape, sourceTape, Function.comp_def] at hi ⊢
  all_goals simp [readyCore, preparedState, loadedState, initEval, publicWrites, coinWrites, templateInitOps, zeroInit, InitOp.eval, finRange8, bSlot, helperSlot, autSlot, tailSlot, phaseSlot, coreTape, sourceTape, Function.comp_def]

set_option maxRecDepth 100000 in
set_option maxHeartbeats 8000000 in
theorem ready_helperOK : HelperOK D (readyCore D states mpk x μ r ∘ helperSlot) := by
  constructor
  · intro i hi
    fin_cases i <;> simp [readyCore, preparedState, loadedState, initEval, publicWrites, coinWrites, templateInitOps, zeroInit, InitOp.eval, finRange8, bSlot, helperSlot, autSlot, tailSlot, phaseSlot, coreTape, sourceTape, Function.comp_def] at hi ⊢
  all_goals simp [readyCore, preparedState, loadedState, initEval, publicWrites, coinWrites, templateInitOps, zeroInit, InitOp.eval, finRange8, bSlot, helperSlot, autSlot, tailSlot, phaseSlot, coreTape, sourceTape, Function.comp_def]

set_option maxRecDepth 100000 in
set_option maxHeartbeats 8000000 in
theorem ready_autOK : AutBlockOK D (readyCore D states mpk x μ r ∘ autSlot) := by
  constructor
  · intro i hi
    fin_cases i <;> simp [readyCore, preparedState, loadedState, initEval, publicWrites, coinWrites, templateInitOps, zeroInit, InitOp.eval, finRange8, bSlot, helperSlot, autSlot, tailSlot, phaseSlot, coreTape, sourceTape, Function.comp_def] at hi ⊢
  all_goals simp [readyCore, preparedState, loadedState, initEval, publicWrites, coinWrites, templateInitOps, zeroInit, InitOp.eval, finRange8, bSlot, helperSlot, autSlot, tailSlot, phaseSlot, coreTape, sourceTape, Function.comp_def]

set_option maxRecDepth 100000 in
set_option maxHeartbeats 8000000 in
theorem ready_tailOK : TailOK D.K D.N (readyCore D states mpk x μ r ∘ tailSlot) := by
  constructor
  · intro i hi
    fin_cases i <;> simp [readyCore, preparedState, loadedState, initEval, publicWrites, coinWrites, templateInitOps, zeroInit, InitOp.eval, finRange8, bSlot, helperSlot, autSlot, tailSlot, phaseSlot, coreTape, sourceTape, Function.comp_def] at hi ⊢
  all_goals simp [readyCore, preparedState, loadedState, initEval, publicWrites, coinWrites, templateInitOps, zeroInit, InitOp.eval, finRange8, bSlot, helperSlot, autSlot, tailSlot, phaseSlot, coreTape, sourceTape, Function.comp_def, FixedEnc.length]

set_option maxRecDepth 100000 in
set_option maxHeartbeats 8000000 in
theorem ready_bData :
    let S := readyCore D states mpk x μ r ∘ bSlot
    S 1 = wd D r.s ∧ (S 2).length = D.N * D.K ∧ S 3 = wd D 0 ∧
    S 4 = (matE D (Fin 2) (BCol (Wb D) D.K)).enc mpk.B ∧
    S 5 = (vecE D (BCol (Wb D) D.K)).enc r.eb := by
  have hz : (rEnc D).enc 0 = List.replicate (D.N * D.K) false := MVM.encRM_zero D.N D.K
  simp [readyCore, preparedState, loadedState, initEval, publicWrites, coinWrites, templateInitOps, zeroInit, InitOp.eval, finRange8, bSlot, helperSlot, autSlot, tailSlot, phaseSlot, coreTape, sourceTape, Function.comp_def, wd, hz]

set_option maxRecDepth 100000 in
set_option maxHeartbeats 8000000 in
theorem ready_helperData :
    let S := readyCore D states mpk x μ r ∘ helperSlot
    S 1 = wd D r.s ∧ S 7 = wd D 1 ∧ (S 4).length = gD D ∧ S 5 = [] ∧ S 6 = [] ∧
    S 2 = (FixedEnc.fun (α := Jh D) (matE D (Fin 2) (Col D.K))).enc mpk.H ∧
    S 3 = (FixedEnc.fun (α := Jh D) (vecE D (Col D.K))).enc r.eh := by
  simp [readyCore, preparedState, loadedState, initEval, publicWrites, coinWrites, templateInitOps, zeroInit, InitOp.eval, finRange8, bSlot, helperSlot, autSlot, tailSlot, phaseSlot, coreTape, sourceTape, Function.comp_def, wd]

set_option maxRecDepth 100000 in
set_option maxHeartbeats 8000000 in
theorem ready_autData :
    let S := readyCore D states mpk x μ r ∘ autSlot
    S 1 = wd D r.s ∧ S 9 = wd D 1 ∧ (S 6).length = gD D ∧ S 7 = [] ∧ S 8 = [] ∧
    S 2 = (FixedEnc.fun (α := Jh D) (matE D (Fin 2) (Col D.K))).enc mpk.H ∧
    S 3 = (FixedEnc.fun (α := Jh D) (vecE D (Col D.K))).enc r.eh ∧
    S 4 = (FixedEnc.fun (α := Fin D.b)
      (FixedEnc.fun (α := Dig D.K) (matE D (Fin 2) (Col D.K)))).enc mpk.Aaut ∧
    S 5 = (FixedEnc.fun (α := Fin D.b)
      (FixedEnc.fun (α := Dig D.K) (vecE D (Col D.K)))).enc r.eaut := by
  simp [readyCore, preparedState, loadedState, initEval, publicWrites, coinWrites, templateInitOps, zeroInit, InitOp.eval, finRange8, bSlot, helperSlot, autSlot, tailSlot, phaseSlot, coreTape, sourceTape, Function.comp_def, wd]


set_option maxRecDepth 100000 in
set_option maxHeartbeats 8000000 in
theorem ready_output : readyCore D states mpk x μ r 0 =
    List.replicate (fixedSize (ctEncAt D (t+1))) false := by
  simp [readyCore, preparedState, loadedState, initEval, publicWrites, coinWrites, templateInitOps, zeroInit, InitOp.eval, finRange8, bSlot, helperSlot, autSlot, tailSlot, phaseSlot, coreTape, sourceTape]


set_option maxRecDepth 100000 in
set_option maxHeartbeats 8000000 in
theorem ready_tailData : TailInput D states (readyCore D states mpk x μ r ∘ tailSlot) mpk x μ r := by
  constructor
  case rotation =>
    intro i hi
    have h := τT_tailSlot (readyCore D states mpk x μ r) (⟨i,hi⟩ : Fin 8)
    rw [h]
    interval_cases i <;> simp [readyCore, preparedState, loadedState, initEval, publicWrites, coinWrites, templateInitOps, zeroInit, InitOp.eval, finRange8, bSlot, helperSlot, autSlot, tailSlot, phaseSlot, coreTape, sourceTape, Function.comp_def, rotationLength_eq]
  all_goals simp [readyCore, preparedState, loadedState, initEval, publicWrites, coinWrites, templateInitOps, zeroInit, InitOp.eval, finRange8, bSlot, helperSlot, autSlot, tailSlot, phaseSlot, coreTape, sourceTape, Function.comp_def, wd]

end AdvancedEncryption.ExpLUT.Prog.EncW.Layer
