import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerCipherCoefficient
import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerCipherGadget
import MxxImplPEExpLUT.Core.Utils.TapeBanks

namespace AdvancedEncryption.ExpLUT.LayerFamily.Address

open SigabaNeo SigabaNeo.Tape SigabaNeo.Tape.Prog SigabaNeo.Lattices
  AdvancedEncryption.ExpLUT.Prog AdvancedEncryption.PE.BranchingProgram Matrix
open AdvancedEncryption.PE.TapeBanks
open SigabaNeo.Lattices.Algo

/-- Read the layer's table on register 73 in the ring-word bank. Compute its
coefficient in the matrix VM bank, then pass that word directly to register 142
where the two gadget products consume it. -/
noncomputable def contribution (D : Dims) (bits t i j : ℕ) : Tape.Prog 352 :=
  .seq (cp (Fin.natAdd 247 (MVM.tR rCs)) (Fin.castAdd 105 (RingVM.tWd 73)))
    (.seq (second 247 (coefficientProgram D bits t i j))
      (.seq (cp (Fin.castAdd 105 (RingVM.tWd 142)) (Fin.natAdd 247 (MVM.tR rAl)))
        (first 105 (RingVM.compile accumulate).flat)))

theorem contribution_run (D : Dims) {S t : ℕ} (hS : 0 < S) (F : Growing.Program S (t+1))
    (i j : ℕ) (hi : i ≤ t) (hb : D.b ≤ D.K) (w : RingVM.St) (s : Store 105)
    (predWord : w 73 = matrixTableWord hS F) (consts : EC D w)
    (shift : w 5 = List.replicate (D.K-1) false)
    {A B : Matrix (Fin 2) (Col D.K) (Rg D)} {c d : Col D.K → Rg D}
    {ms vs bs ds : List (List Bool)}
    (pA : RepM D ms A) (pc : RepV D vs c) (hacA : RepM D bs B) (hacC : RepV D ds d)
    (p120 : w 120 = ms.flatten) (p121 : w 121 = vs.flatten)
    (hacA0 : w 162 = bs.flatten) (hacC0 : w 163 = ds.flatten) :
    let α := coefficients D hS F i (basis D j)
    ∃ (w' : RingVM.St) (s' : Store 105), (contribution D (address S) t i j).run (banks (RingVM.enc D.N D.K w) s) =
      banks (RingVM.enc D.N D.K w') s' ∧
      (∃ xs, w' 162 = xs.flatten ∧ RepM D xs (fun a l => B a l + smulPK (setting D) α A a l)) ∧
      (∃ ys, w' 163 = ys.flatten ∧ RepV D ys (fun l => d l + smulCT (setting D) α c l)) ∧
      (∀ k : Fin 200, (k.val < 80 ∨ k.val = 160 ∨ k.val = 161 ∨ 174 ≤ k.val) → w' k = w k) := by
  intro α
  let input := Function.update s (MVM.tR rCs) (w 73)
  let output := (coefficientProgram D (address S) t i j).run input
  have coef : output (MVM.tR rAl) = encRM D.N D.K α :=
    coefficientProgram_run D hS F i j hi hb input (by simpa [input] using predWord)
  let v := Function.update w 142 (encRM D.N D.K α)
  have onLow (k : Fin 200) (hk : k.val < 80) : v k = w k :=
    Function.update_of_ne (by intro e; subst k; norm_num at hk) ..
  obtain ⟨hm,hv,fr⟩ := accumulate_run v (consts.of_agree onLow) ((onLow 5 (by decide)).trans shift)
    (by simp [v,length_encRM]) pA pc hacA hacC
    (by simpa [v] using p120) (by simpa [v] using p121)
    (by simpa [v] using hacA0) (by simpa [v] using hacC0)
  refine ⟨RingVM.exec D.N D.K accumulate v,output,?_,?_,?_,?_⟩
  · simp only [contribution,run_seq,copy_to_second,RingVM.encO_tWd,second_run,copy_to_first,
      first_run]
    change banks ((RingVM.compile accumulate).flat.run (Function.update _ (RingVM.tWd 142)
      (output (MVM.tR rAl)))) output = _
    rw [coef,RingVM.update_tWd,RingVM.run_flat_compile D.N_pos D.K_pos]
  · simpa only [v,Function.update_self,decRM_encRM D.K_pos] using hm
  · simpa only [v,Function.update_self,decRM_encRM D.K_pos] using hv
  · intro k hk
    exact (fr k hk).trans (Function.update_of_ne (by intro e; subst k; norm_num at hk) ..)

end AdvancedEncryption.ExpLUT.LayerFamily.Address
