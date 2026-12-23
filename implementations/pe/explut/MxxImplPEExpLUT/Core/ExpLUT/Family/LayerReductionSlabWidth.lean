import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerReductionSlabStep

namespace AdvancedEncryption.ExpLUT.LayerFamily.ReductionSetup.QueueClock
open SigabaNeo SigabaNeo.Tape SigabaNeo.Tape.MVM AdvancedEncryption.ExpLUT.Prog Majorant
set_option maxRecDepth 8192

private abbrev addInputs := Code.seq (.cp rX0 rZ) <| .seq (.mvR rX0 seQ) <|
  .seq (.cp rX1 rZ) <| .seq (.mvR rX1 seO) (.op .add rX0 rX0 rX1)

private theorem sumEntry_width (v : Widths) : Out seSumE v (tR seAcc) ≤ v (tR seAcc)+v 37 := by
  let x := Out addInputs v
  have a : x (tR seAcc) = v (tR seAcc) := register_width addInputs _ _ (by decide +kernel) v
  have b : x (tR rX0) = v 37 := register_width addInputs _ _ (by decide +kernel) v
  exact (append_register_clock seAcc rX0 x (M := supB x+supB x)
    (fun i => (le_supB _ i).trans (Nat.le_add_right ..)) (Nat.add_le_add (le_supB ..) (le_supB ..))).2.2.trans_eq
    (congrArg₂ Nat.add a b)

private theorem sumLoop_width (v : Widths) : Out (.rep seC seSumE) v (tR seAcc) ≤
    v (tR seAcc)+v (tR seC)*v 37 := by
  let step := XProg.loopStepT (tR seC) (compile seSumE)
  have invariant (j : ℕ) : (step^[j] v) (tR seAcc) ≤ v (tR seAcc)+j*v 37 ∧ (step^[j] v) 37 ≤ v 37 := by
    induction j with
    | zero => simp
    | succ j ih =>
      let u := step^[j] v
      let x := tailB (tR seC) u
      have down := tailB_le (tR seC) u
      rw [Function.iterate_succ_apply']
      exact ⟨(sumEntry_width x).trans ((Nat.add_le_add ((down _).trans ih.1) ((down _).trans ih.2)).trans_eq
        (by rw [Nat.succ_mul,Nat.add_assoc])),
        (XProg.lenBoundT_of_preserves _ _ (compile_preserves_word seSumE) x).le.trans ((down _).trans ih.2)⟩
  change (Finset.range (v (tR seC)+1)).sup _ ≤ _
  exact Finset.sup_le fun j hj => (invariant j).1.trans (Nat.add_le_add_left
    (Nat.mul_le_mul_right _ (Nat.le_of_lt_succ (Finset.mem_range.mp hj))) _)

private theorem sum_width (v : Widths) : Out seSumC v (tR seAcc) ≤ v (tR rTW)*v (tR rT2K)*v 37 := by
  let x := Out seCntC v
  let y := Out (.clr seAcc) x
  have count : y (tR seC) ≤ v (tR rTW)*v (tR rT2K) :=
    (register_width (.clr seAcc) (tR seC) (tR seC) (by decide +kernel) x).le.trans (entry_count v)
  have word : y 37 = v 37 := XProg.lenBoundT_of_preserves _ _ (compile_preserves_word (seCntC.seq (.clr seAcc))) v
  have zero : y (tR seAcc) = 0 := rfl
  exact (sumLoop_width y).trans (by rw [zero,word,Nat.zero_add]; exact Nat.mul_le_mul_right _ count)

private abbrev sumPrefix (k : Code) := Code.seq k <| .seq (.cp seA rB) <|
  .seq (.cp seSl seSc) <| .seq (.op .add seMu rAinS rZ) <| .seq seChainC <| .seq agC <|
  .seq (.cp seY rMA) <| .seq (.cp seQ seSl) <| .seq seMapC (.cp seQ seAcc)
private abbrev sumSuffix := Code.seq (.cp rMA seY) <| .seq (.cp rGX seA) <| .seq ginvMulC <|
  .seq matAddC <| .seq (.op .aut rMu rMu rKc) (.op .add rJ rJ rOne)

set_option maxHeartbeats 800000 in
private theorem entry_output (update : Bool) (v : Widths) :
    Out (seJBody (if update then cfA else cfV)) v (tR seAcc) ≤ v (tR rTW)*v (tR rT2K)*v 37 := by
  let p := sumPrefix (if update then cfA else cfV)
  let x := Out p v
  let y := Out seSumC x
  have fixed (r : Fin 64) (h : p.writes r = false) : x (tR r) = v (tR r) :=
    XProg.lenBoundT_of_preserves _ _ (preserves_compile _ _ h) v
  have rows := fixed rTW (by cases update <;> decide +kernel)
  have cols := fixed rT2K (by cases update <;> decide +kernel)
  have word : x 37 = v 37 := XProg.lenBoundT_of_preserves _ _ (compile_preserves_word p) v
  change Out sumSuffix y (tR seAcc) ≤ _
  exact (XProg.lenBoundT_of_preserves _ _ (preserves_compile sumSuffix seAcc (by decide +kernel)) y).le.trans
    ((sum_width x).trans_eq (by rw [rows,cols,word]))

private abbrev initPrefix := Code.seq sePre1 <| .seq sePre2 <| .seq (.cp rAccL rT4KNK) <|
  .seq (.cp rJ rZ) <| .seq (.cp rMu rMu0) <| .seq (.cp rCj2 rTW) <|
  .seq (.clr seAcc) (.cp seC rTW)

private theorem init_output (v : Widths) : Out seSlabPre v (tR seAcc) ≤ v (tR rTW)*v (tR rT2KNK) := by
  let x := Out initPrefix v
  have zero : x (tR seAcc) = 0 := by
    apply (register_width (.cp seC rTW) (tR seAcc) (tR seAcc) (by decide +kernel) _).trans
    rfl
  have count : x (tR seC) = v (tR rTW) := register_width initPrefix _ _ (by decide +kernel) v
  have width : x (tR rT2KNK) = v (tR rT2KNK) := register_width initPrefix _ _ (by decide +kernel) v
  exact (append_loop_width seC seAcc rT2KNK (by decide) x).trans (by rw [zero,count,width,Nat.zero_add])

private abbrev stepEnd := Code.seq (.cp rA rAccL) <| .seq (.cp seSc seAcc) <|
  .seq (.drop rCs rTtab) (.drop rAinS rZ)

private theorem slab_result_loop (p : Code) (x : Widths) (L : ℕ)
    (start : x (tR seAcc) ≤ L*L+L*L*L) (rows : x (tR rTW) ≤ L)
    (cols : x (tR rT2K) ≤ L) (word : x 37 ≤ L)
    (entry : ∀ y, Out p y (tR seAcc) ≤ y (tR rTW)*y (tR rT2K)*y 37)
    (kr : p.writes rTW = false) (kc : p.writes rT2K = false) :
    Out (.rep rCj2 p) x (tR seAcc) ≤ L*L+L*L*L := by
  let step := XProg.loopStepT (tR rCj2) (compile p)
  have inv (j : ℕ) : let u := step^[j] x
    u (tR seAcc) ≤ L*L+L*L*L ∧ u (tR rTW) ≤ L ∧ u (tR rT2K) ≤ L ∧ u 37 ≤ L := by
    induction j with
    | zero => exact ⟨start,rows,cols,word⟩
    | succ j ih =>
      let u := step^[j] x
      let y := tailB (tR rCj2) u
      have down := tailB_le (tR rCj2) u
      obtain ⟨_,r,c,w⟩ := ih
      rw [Function.iterate_succ_apply']
      exact ⟨(entry y).trans ((Nat.mul_le_mul (Nat.mul_le_mul ((down _).trans r)
        ((down _).trans c)) ((down _).trans w)).trans (Nat.le_add_left ..)),
        (XProg.lenBoundT_of_preserves _ _ (preserves_compile p rTW kr) y).le.trans ((down _).trans r),
        (XProg.lenBoundT_of_preserves _ _ (preserves_compile p rT2K kc) y).le.trans ((down _).trans c),
        (XProg.lenBoundT_of_preserves _ _ (compile_preserves_word p) y).le.trans ((down _).trans w)⟩
  change (Finset.range (x (tR rCj2)+1)).sup _ ≤ _
  exact Finset.sup_le fun j _ => (inv j).1

/-- A completed layer returns one new slab. Its size does not depend on the
old accumulator or the number of previous layers. -/
theorem step_output (update : Bool) (v : Widths) (L : ℕ)
    (rowBound : v (tR rTW) ≤ L) (colsBound : v (tR rT2K) ≤ L)
    (rowSize : v (tR rT2KNK) ≤ L) (wordBound : v 37 ≤ L) :
    Out (seStepK (if update then cfA else cfV)) v (tR seSc) ≤ L*L+L*L*L := by
  let p := seJBody (if update then cfA else cfV)
  let x := Out seSlabPre v
  let y := Out (.rep rCj2 p) x
  change Out stepEnd y (tR seSc) ≤ _
  apply (register_width stepEnd (tR seSc) (tR seAcc) (by decide +kernel) y).le.trans
  exact slab_result_loop p x L ((init_output v).trans ((Nat.mul_le_mul rowBound rowSize).trans (Nat.le_add_right ..)))
    ((XProg.lenBoundT_of_preserves _ _ (preserves_compile seSlabPre rTW (by decide +kernel)) v).le.trans rowBound)
    ((XProg.lenBoundT_of_preserves _ _ (preserves_compile seSlabPre rT2K (by decide +kernel)) v).le.trans colsBound)
    ((XProg.lenBoundT_of_preserves _ _ (compile_preserves_word seSlabPre) v).le.trans wordBound)
    (entry_output update) (by cases update <;> decide +kernel) (by cases update <;> decide +kernel)

end AdvancedEncryption.ExpLUT.LayerFamily.ReductionSetup.QueueClock
