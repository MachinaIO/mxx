import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerReductionReadyKey
import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerKeyDecoderClock

namespace AdvancedEncryption.ExpLUT.LayerFamily.ReductionSetup
open SigabaNeo SigabaNeo.Tape SigabaNeo.Tape.MVM AdvancedEncryption.ExpLUT.Prog

private abbrev Out (p : Code) := (compile p).lenBoundT
private abbrev Time (p : Code) := (compile p).timeBoundT
private abbrev Fits (v : Fin 105 → ℕ) (L : ℕ) := ∀ i, v i ≤ L
private abbrev headRead := Code.seq (.cp rtX rT2KNK) (.mv rtX rtQ rT2KNK)
private abbrev tailRead := Code.seq (.cp rtX rtR) (.mv rtX rtQ rtR)
private abbrev headPart := Code.seq headRead (.app rxRh rtX)

private def readCost (p : Code) (M : ℕ) := (compile p).flat.tbC*(M+1)^(compile p).flat.tbD
private def slabCost (M L : ℕ) :=
  readCost headRead M + (4*L+6)*(2*M+5) + readCost tailRead M + (4*L+6)*(2*M+5)

/-- The two appends in one slab use the fixed row and remainder templates.
The packet queue may already contain many rows. -/
private theorem slab_step (v : Fin 105 → ℕ) (L U M : ℕ) (fit : Fits v U)
    (row : v (tR rT2KNK) ≤ L) (rest : v (tR rtR) ≤ L) (room : U+2*L ≤ M) :
    Time tSlabBody v ≤ slabCost M L ∧ Fits (Out tSlabBody v) (U+2*L) := by
  let x := Out headRead v
  let y := Out (.app rxRh rtX) x
  let z := Out tailRead y
  have run (p : Code) (ng : (compile p).flat.NoGrow) (w : Fin 105 → ℕ) {A : ℕ}
      (ok : Fits w A) (le : A ≤ M) :
      Time p w ≤ readCost p M ∧ Fits (Out p w) A :=
    ⟨(nongrowing_clock p _ ng le_rfl w (fun j => (ok j).trans le)).1,
      (nongrowing_clock p _ ng le_rfl w ok).2⟩
  obtain ⟨th,xfit⟩ := run headRead (by decide +kernel) v fit (by omega)
  have hx : x (tR rtX) ≤ L := (register_width headRead _ _ (by decide +kernel) v).le.trans row
  obtain ⟨ta,yfit,_⟩ := append_register_clock rxRh rtX x
    (M := U+L) (fun j => (xfit j).trans (by omega)) (Nat.add_le_add (xfit _) hx)
  obtain ⟨tt,zfit⟩ := run tailRead (by decide +kernel) y yfit (by omega)
  have hz : z (tR rtX) ≤ L := (register_width tailRead (tR rtX) (tR rtR) (by decide +kernel) y).le.trans
    ((register_width headPart (tR rtR) (tR rtR) (by decide +kernel) v).le.trans rest)
  obtain ⟨tb,out,_⟩ := append_register_clock rtQ rtX z (M := U+2*L)
    (fun j => (zfit j).trans (by omega)) ((Nat.add_le_add (zfit _) hz).trans (by omega))
  refine ⟨?_,out⟩
  have ha : Time (.app rxRh rtX) x ≤ (4*L+6)*(2*M+5) := ta.trans (by gcongr; omega)
  have hb : Time (.app rtQ rtX) z ≤ (4*L+6)*(2*M+5) := tb.trans (by gcongr)
  calc
    _ = Time headRead v + Time (.app rxRh rtX) x + Time tailRead y + Time (.app rtQ rtX) z := by
      simp only [tSlabBody,x,y,z,Time,Out,compile,XProg.timeBoundT,XProg.lenBoundT,Nat.add_assoc]
    _ ≤ _ := Nat.add_le_add (Nat.add_le_add (Nat.add_le_add th ha) tt) hb


private theorem slab_pass (l : Fin 105 → ℕ) (L : ℕ) (hl : Fits l L) :
    let M := L+L*(2*L)
    Time (.rep rtS tSlabBody) l ≤ L*(2*M+3+slabCost M L+1)+2 ∧
      Fits (Out (.rep rtS tSlabBody) l) M := by
  intro M
  let n := l (tR rtS)
  let step := XProg.loopStepT (tR rtS) (compile tSlabBody)
  let state j := step^[j] l
  have bound (j : ℕ) (hj : j ≤ n) : Fits (state j) (L+j*(2*L)) ∧
      state j (tR rT2KNK) ≤ L ∧ state j (tR rtR) ≤ L := by
    induction j with
    | zero => simpa [state] using And.intro hl (And.intro (hl (tR rT2KNK)) (hl (tR rtR)))
    | succ j ih =>
      obtain ⟨fit,row,rest⟩ := ih (by omega)
      let v := tailB (tR rtS) (state j)
      have down := tailB_le (tR rtS) (state j)
      have room : L+j*(2*L)+2*L ≤ M := by
        calc _ = L+(j+1)*(2*L) := by ring
             _ ≤ _ := Nat.add_le_add_left (Nat.mul_le_mul_right _ (hj.trans (hl _))) _
      have h := (slab_step v L _ M (fun i => (down i).trans (fit i))
        ((down _).trans row) ((down _).trans rest) room).2
      change _ ∧ _ ∧ _
      have eq : state (j+1) = Out tSlabBody v := Function.iterate_succ_apply' .. |>.trans rfl
      rw [eq]
      refine ⟨by simpa only [Nat.succ_mul,Nat.add_assoc] using h,?_,?_⟩
      · exact (register_width tSlabBody _ _ (by decide +kernel) v).le.trans ((down _).trans row)
      · exact (register_width tSlabBody _ _ (by decide +kernel) v).le.trans ((down _).trans rest)
  constructor
  · apply (XProg.timeBoundT_loop_le (tR rtS) (compile tSlabBody) l
      (R := 2*M+3+slabCost M L) _).trans (Nat.add_le_add_right (Nat.mul_le_mul_right _ (hl _)) _)
    intro j hj
    obtain ⟨fit,row,rest⟩ := bound j hj.le
    have room : L+j*(2*L)+2*L ≤ M := by
      calc _ = L+(j+1)*(2*L) := by ring
           _ ≤ _ := Nat.add_le_add_left (Nat.mul_le_mul_right _ (hj.trans_le (hl _))) _
    have down := tailB_le (tR rtS) (state j)
    have clock := (slab_step _ L _ M (fun i => (down i).trans (fit i))
      ((down _).trans row) ((down _).trans rest) room).1
    exact Nat.add_le_add (Nat.add_le_add_right (Nat.mul_le_mul_left 2
      ((Tape.Prog.supB_le_of fit).trans (by omega : L+j*(2*L) ≤ M))) _) clock
  · apply Tape.iterSupT_le (g := step)
    intro j hj i
    exact ((bound j hj).1 i).trans (Nat.add_le_add_left (Nat.mul_le_mul_right _ (hj.trans (hl _))) _)

private def passCap (L : ℕ) := L+L*(2*L)

private def passCost (L : ℕ) :=
  let M := passCap L
  readCost (.cp rtS rtN) L + (L*(2*M+3+slabCost M L+1)+2) +
    readCost (.drop rtR rT2KNK) M

private theorem pass_resources (l : Fin 105 → ℕ) (L : ℕ) (fit : Fits l L) :
    Time tPassBody l ≤ passCost L ∧ Fits (Out tPassBody l) (passCap L) := by
  let x := Out (.cp rtS rtN) l
  obtain ⟨copy,xfit⟩ := nongrowing_clock (.cp rtS rtN) _ (by decide +kernel) le_rfl l fit
  obtain ⟨loop,yfit⟩ := slab_pass x L xfit
  obtain ⟨drop,out⟩ := nongrowing_clock (.drop rtR rT2KNK) _ (by decide +kernel) le_rfl _ yfit
  exact ⟨(Nat.add_le_add copy (Nat.add_le_add loop drop)).trans_eq (Nat.add_assoc ..).symm,out⟩

private theorem poly_passCap {f : ℕ → ℕ} {a : ℕ} (h : PolyCost f a) :
    ∃ d, PolyCost (fun t => passCap (f t)) d :=
  ⟨_,h.add (h.mul ((PolyCost.const 2).mul h))⟩

private theorem poly_passCost {f : ℕ → ℕ} {a : ℕ} (h : PolyCost f a) :
    ∃ d, PolyCost (fun t => passCost (f t)) d := by
  obtain ⟨_,cap⟩ := poly_passCap h
  let c := PolyCost.const
  have read (p : Code) {g : ℕ → ℕ} {b : ℕ} (hg : PolyCost g b) :=
    (c (compile p).flat.tbC).mul ((hg.add (c 1)).pow (compile p).flat.tbD)
  let app := (((c 4).mul h).add (c 6)).mul (((c 2).mul cap).add (c 5))
  let slab := (((read headRead cap).add app).add (read tailRead cap)).add app
  let loop := (h.mul (((((c 2).mul cap).add (c 3)).add slab).add (c 1))).add (c 2)
  exact ⟨_,((read (.cp rtS rtN) h).add loop).add (read (.drop rtR rT2KNK) cap)⟩

/-- Each outer pass processes the whole row queue. Its counter is the width of
the constant-state branching program, independent of the security parameter. -/
theorem transpose_resources (W : ℕ) (l : ℕ → Fin 105 → ℕ) {a : ℕ}
    (h : PolyCost (fun t => supB (l t)) a) (width : ∀ t, l t (tR rtW) ≤ W) :
    ∃ d b, PolyCost (fun t => Time transC (l t)) d ∧
      PolyCost (fun t => supB (Out transC (l t))) b := by
  let L t := supB (l t)
  let x t := Out (.cp rtP rtW) (l t)
  let step := XProg.loopStepT (tR rtP) (compile tPassBody)
  let M j t := passCap^[j] (L t)
  have cap_le (v : ℕ) : v ≤ passCap v := Nat.le_add_right ..
  have increasing (t) : Monotone (fun j => M j t) :=
    monotone_nat_of_le_succ fun j => by simpa [M,Function.iterate_succ_apply'] using cap_le (M j t)
  have sizes (j : ℕ) : ∃ d, PolyCost (M j) d := by
    induction j with
    | zero => exact ⟨_,h⟩
    | succ j ih =>
      obtain ⟨_,prev⟩ := ih
      simpa only [M,Function.iterate_succ_apply'] using poly_passCap prev
  have start t := nongrowing_clock (.cp rtP rtW) _ (by decide +kernel) le_rfl (l t) (le_supB _)
  have nBound t : x t (tR rtP) ≤ W :=
    (register_width (.cp rtP rtW) _ _ (by decide +kernel) (l t)).le.trans (width t)
  have fit (j t : ℕ) : Fits (step^[j] (x t)) (M j t) := by
    induction j with
    | zero => exact (start t).2
    | succ j ih =>
      rw [Function.iterate_succ_apply']
      change Fits (Out tPassBody (tailB (tR rtP) (step^[j] (x t)))) (M (j+1) t)
      simpa only [M,Function.iterate_succ_apply'] using
        (pass_resources (tailB (tR rtP) (step^[j] (x t))) (M j t) (fun i => (tailB_le (tR rtP) _ i).trans (ih i))).2
  obtain ⟨_,cap⟩ := sizes W
  obtain ⟨_,time⟩ := poly_passCost cap
  let c := PolyCost.const
  let copy := (c (compile (.cp rtP rtW)).flat.tbC).mul ((h.add (c 1)).pow (compile (.cp rtP rtW)).flat.tbD)
  let loop := ((c W).mul (((((c 2).mul cap).add (c 3)).add time).add (c 1))).add (c 2)
  refine ⟨_,_,(copy.add loop).mono fun t => Nat.add_le_add (start t).1 ?_,cap.mono fun t => ?_⟩
  · apply (XProg.timeBoundT_loop_le (tR rtP) (compile tPassBody) (x t)
      (R := 2*M W t+3+passCost (M W t)) _).trans (Nat.add_le_add_right (Nat.mul_le_mul_right _ (nBound t)) _)
    intro j hj
    have room i := ((fit j t i).trans (increasing t (hj.le.trans (nBound t))))
    exact Nat.add_le_add (Nat.add_le_add_right (Nat.mul_le_mul_left 2 (Tape.Prog.supB_le_of room)) _)
      (pass_resources _ _ (fun i => (tailB_le _ _ i).trans (room i))).1
  · apply Finset.sup_le
    intro i _
    exact Tape.iterSupT_le (g := step) (fun j hj k => ((fit j t k).trans (increasing t (hj.trans (nBound t))))) i

end AdvancedEncryption.ExpLUT.LayerFamily.ReductionSetup
