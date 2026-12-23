import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerReductionSlabWidth

namespace AdvancedEncryption.ExpLUT.LayerFamily.ReductionSetup.QueueClock
open SigabaNeo SigabaNeo.Tape SigabaNeo.Tape.MVM AdvancedEncryption.ExpLUT.Prog Majorant
set_option maxRecDepth 8192


private def slabLoad : Certificate seLoadC := by
  unfold seLoadC sePopsC sePopC
  repeat' first
    | exact Certificate.stable _ (by decide +kernel)
    | exact Certificate.append _ _
    | refine Certificate.seq ?_ ?_ ?_
    | refine Certificate.rep _ ?_ ?_
    | decide +kernel

private theorem eval_output (bits t L : ℕ) (v : Widths) (fit : Operands bits L v) :
    Out (seEvalC t) v (tR seSc) ≤ L*L+L*L*L := by
  let x := Out (natC rCst rBit1 t) v
  let y := Out (.rep rCst (seStepK cfA)) x
  have hx : Operands bits L x := fit.afterConst (fun r hr =>
    natC_writes _ _ _ _ (by intro eq; subst r; contradiction))
  have hy : Operands bits L y := hx.after (by decide +kernel)
  exact step_output false y L (hy.widths _ (by decide +kernel)) (hy.widths _ (by decide +kernel))
    (hy.widths _ (by decide +kernel)) (hy.widths _ (by decide +kernel))

/-- Polynomial time and output widths for the entire growing slab loop.
The number of layers and the installed slab budget may both grow with t. -/
theorem simulateSlabs (bits : ℕ) (l : ℕ → Widths) {a : ℕ}
    (input : PolyCost (fun t => supB (l t)) a)
    (init : ∀ t, Operands bits (supB (l t)+t) (l t)) :
    ∃ d w, PolyCost (fun t => Time (seLoopKC t) (l t)) d ∧
      PolyCost (fun t => supB (Out (seLoopKC t) (l t))) w := by
  obtain ⟨g,c,load⟩ := slabLoad.scan
  obtain ⟨h,d,eval⟩ := evaluateLayers bits
  let row := (arg.mul arg).add ((arg.mul arg).mul arg)
  let grow := (g.add h).add row
  let cap := arg.add grow
  let append := (((lit 4).mul row).add (lit 6)).mul (((lit 2).mul cap).add (lit 5))
  let clk := c.add ((d.comp (arg.add g)).add append)
  let I t L v := t ≤ L ∧ Operands bits L v ∧ v (tR seLoopC) ≤ L
  have body (t) : Rule (seSlabC t) (I t) grow clk := by
    intro L M v hv fit
    let x := Out seLoadC v
    let y := Out (seEvalC t) x
    obtain ⟨tl,space⟩ := load L M v (fun i hi => hv.2.1.widths i
      (of_decide_eq_true (List.all_eq_true.mp
        (show slabLoad.ports.all (· ∈ templates) = true from by decide +kernel) i hi))) fit
    have hx : Operands bits L x := hv.2.1.after (by decide +kernel)
    obtain ⟨te,ys⟩ := eval t L _ x ⟨hv.1,hx⟩ space
    have len : y (tR seSc) ≤ row.eval L := eval_output bits t L x hx
    have room : (M+g.eval L+h.eval L)+row.eval L = M+grow.eval L := by dsimp [grow,Majorant.add]; omega
    have ymax : M+g.eval L+h.eval L ≤ M+grow.eval L := room ▸ Nat.le_add_right ..
    obtain ⟨ta,out,_⟩ := append_register_clock rAinS seSc y (M := M+grow.eval L)
      (fun i => (ys i).trans ymax) ((Nat.add_le_add (ys _) len).trans_eq room)
    have e : M+g.eval L+L ≤ (arg.add g).eval (M+L) := by
      change _ ≤ M+L+g.eval (M+L)
      have := g.mono (show L ≤ M+L by omega); omega
    have maxRoom : M+grow.eval L ≤ cap.eval (M+L) := Nat.add_le_add (Nat.le_add_right ..) (grow.mono (Nat.le_add_left ..))
    have app : Time (.app rAinS seSc) y ≤ append.eval (M+L) :=
      ta.trans (Nat.mul_le_mul (Nat.add_le_add_right (Nat.mul_le_mul_left 4 (len.trans (row.mono (Nat.le_add_left ..)))) _)
        (Nat.add_le_add_right (Nat.mul_le_mul_left 2 maxRoom) _))
    exact ⟨Nat.add_le_add tl (Nat.add_le_add (te.trans (d.mono e)) app),out⟩
  have repeated t := (body t).rep seLoopC arg (fun _ _ hv => hv.2.2)
    (fun _ _ _ le hv => ⟨hv.1,hv.2.1.down le,(le _).trans hv.2.2⟩)
    (fun L v hv => ⟨hv.1,hv.2.1.afterConst (seSlabC_const t),
      (XProg.lenBoundT_of_preserves _ _ (preserves_compile _ _ (seSlabC_writes_loop t)) v).le.trans hv.2.2⟩)
  let size := input.add PolyCost.index
  obtain ⟨_,time⟩ := (repeatTime arg grow clk).poly (input.add size)
  obtain ⟨_,out⟩ := (arg.mul grow).poly size
  have actual t := repeated t (supB (l t)+t) (supB (l t)) (l t)
    ⟨Nat.le_add_left ..,init t,(le_supB _ _).trans (Nat.le_add_right ..)⟩ (le_supB _)
  exact ⟨_,_,time.mono fun t => (actual t).1,(input.add out).mono fun t => Finset.sup_le fun i _ => (actual t).2 i⟩

end AdvancedEncryption.ExpLUT.LayerFamily.ReductionSetup.QueueClock
