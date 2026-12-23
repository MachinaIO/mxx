import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerReductionRowsSetup
import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerReductionKeyEval

namespace AdvancedEncryption.ExpLUT.LayerFamily.ReductionSetup
set_option backward.isDefEq.respectTransparency false
open SigabaNeo SigabaNeo.Tape SigabaNeo.Tape.MVM AdvancedEncryption.ExpLUT.Prog PE.BranchingProgram

/-- Two storage tapes keep the public key and predicate intact across the row evaluation. -/
def rowBank : Fin 105 ↪ Fin 107 := ⟨fun j => ⟨j.val,by omega⟩,fun _ _ h => Fin.ext (congrArg (Fin.val (n := 107)) h)⟩

private abbrev reload (r : Fin 64) (src : Fin 107) : XProg 107 :=
  .prog (.prim (.copy (rowBank (tR r)) src))

noncomputable def packetKey (d : Dims) (S t B r : ℕ) : XProg 107 :=
  .seq (.frame rowBank (compile (simKeyC d t))) <| .seq (reload 14 105) <|
  .seq (.frame rowBank (compile (.seq (setXC d) simXC))) <| .seq (reload 17 105) <|
  .seq (reload rCs 106) (.frame rowBank (evaluatedKey d S t B r))

theorem packetKey_size_eq (d : Dims) (S t B r : ℕ) :
    (packetKey d S t B r).size = (compile (simKeyC d t)).size +
      (36+((compile (.seq (setXC d) simXC)).size + (36+(36+(evaluatedKey d S t B r).size)))) := by
  simp only [packetKey,XProg.size_seq,XProg.size_frame]
  rfl

theorem packetKey_wf (d : Dims) (S t B r : ℕ) : (packetKey d S t B r).WF :=
  ⟨wf_compile _ (wf_simKeyC d t), trivial, wf_compile _ ⟨wf_setXC d,wf_simXC⟩,
    trivial,trivial,evaluatedKey_wf ..⟩

private def Saved (d : Dims) (pk query : List Bool) (w : St) (s : Store 107) : Prop :=
  (fun j => s (rowBank j)) = MVM.enc d.N d.K w ∧ s 105 = pk ∧ s 106 = query

private theorem frame_saved {d : Dims} {pk query : List Bool} {w : St} {s : Store 107}
    (h : Saved d pk query w s) (w' : St) :
    Saved d pk query w' (embedF rowBank s (MVM.enc d.N d.K w')) := by
  have outside (i : Fin 107) (hi : 105 ≤ i.val) : embedF rowBank s (MVM.enc d.N d.K w') i = s i := by
    rcases embedF_cases rowBank s (MVM.enc d.N d.K w') i with h0 | ⟨j,he,_⟩
    · exact h0.2
    · have same : j.val = i.val := congrArg Fin.val he
      omega
  exact ⟨by funext; simp,(outside 105 (by decide)).trans h.2.1,(outside 106 (by decide)).trans h.2.2⟩

private theorem copy_saved {d : Dims} {pk query : List Bool} {w : St} {s : Store 107}
    (h : Saved d pk query w s) (r : Fin 64) (src : Fin 107) :
    Saved d pk query (Function.update w r (s src))
      ((Prim.copy (rowBank (tR r)) src).apply s) := by
  change Saved _ _ _ _ (Function.update s (rowBank (tR r)) (s src))
  refine ⟨?_, ?_, ?_⟩
  · unfold MVM.enc; rw [← update_tR]
    funext j
    by_cases hj : j = tR r
    · subst j; simp
    · simpa [MVM.enc,Function.update_of_ne hj,Function.update_of_ne (rowBank.injective.ne hj)] using congrFun h.1 j
  · rw [Function.update_of_ne (show (105 : Fin 107) ≠ rowBank (tR r) by intro he; have eq := congrArg Fin.val he; change 105 = 41+r.val at eq; omega)]
    exact h.2.1
  · rw [Function.update_of_ne (show (106 : Fin 107) ≠ rowBank (tR r) by intro he; have eq := congrArg Fin.val he; change 106 = 41+r.val at eq; omega)]
    exact h.2.2

/-- The packet stream, public key and predicate suffice to realize the entire valid-query law.
All trapdoor and sampler rows and the candidate coins are computed on the tapes. -/
theorem packetKey_law (S t : ℕ) (hS : 0 < S) (raw : Raw (dimensions (address S) (t+1)) (t+1))
    (i : CInst (dimensions (address S) (t+1))) (F : Growing.Program S (t+1)) :
    let d := dimensions (address S) (t+1)
    let sec := toSecret S t raw
    let x := fun j => (sec.attributeValue j).val
    let v := view2 (helperMap d) S sec.publicData x sec.programming sec.core sec.flood
    let pk := (mpkEncAt d (t+1)).enc v.1
    let C := matrixTableWord hS F
    ∀ (Cf : List Bool) (w : St) (s : Store 107), SimKeyIn d hS F v.1 v.2 x (progOf sec.programming) Cf w →
      (fun j => s (rowBank j)) = MVM.enc d.N d.K w → s 105 = pk → s 106 = C →
      ((packetKey d S t (boxBits (address S) (t+1)) (acceptRadius (address S) (t+1))).law s).map
        (fun out => pk ++ out (rowBank (tR 19))) = (rawSpec S t hS i).key raw (predicateWord hS (t+1) F) := by
  intro d sec x v pk C Cf w s hin hbank hpk hquery
  have h : Saved d pk C w s := ⟨hbank,hpk,hquery⟩
  let w1 := exec d.N d.K (simKeyC d t) w
  have h1 := frame_saved h w1
  have h2 := copy_saved h1 14 105
  rw [h1.2.1] at h2
  let u := Function.update w1 14 pk
  let w3 := exec d.N d.K (.seq (setXC d) simXC) u
  have h3 := frame_saved h2 w3
  have h4 := copy_saved h3 17 105
  rw [h3.2.1] at h4
  have h5 := copy_saved h4 rCs 106
  rw [h4.2.2] at h5
  let w5 := Function.update (Function.update w3 17 pk) rCs C
  have hb : d.b < d.K := by
    have := base_le (address S) (t+1)
    change address S < 1024*(unitSize (address S) (t+1))^2
    nlinarith
  have rows := simulated_rows_run d hS F rfl hb v.1 v.2 x (progOf sec.programming) Cf w hin
  have last := evaluatedKey_law S t hS raw i F w5 (by change w5 17 = pk; simp [w5]) (by change w5 rCs = C; simp [w5])
    (by simp only [w5, Function.update_of_ne (show (16 : Fin 64) ≠ rCs by decide), Function.update_of_ne (show (16 : Fin 64) ≠ 17 by decide)]; exact rows)
  rw [packetKey,XProg.law_seq,XProg.law_frame,h.1,law_compile d.N_pos d.K_pos,PMF.pure_map,PMF.pure_bind,
    XProg.law_seq,XProg.law_prim,PMF.pure_bind,XProg.law_seq,XProg.law_frame,h2.1,
    law_compile d.N_pos d.K_pos,PMF.pure_map,PMF.pure_bind,XProg.law_seq,XProg.law_prim,PMF.pure_bind,
    XProg.law_seq,XProg.law_prim,PMF.pure_bind,XProg.law_frame,h5.1,PMF.map_comp]
  simpa only [Function.comp_def,embedF_apply_self,show w5 17 = pk by simp [w5]] using last

end AdvancedEncryption.ExpLUT.LayerFamily.ReductionSetup
