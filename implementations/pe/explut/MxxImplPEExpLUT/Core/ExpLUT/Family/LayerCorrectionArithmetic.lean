import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerKeyDecoderClock
import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerKeyWordClock

namespace AdvancedEncryption.ExpLUT.LayerFamily
open SigabaNeo SigabaNeo.Tape SigabaNeo.Tape.MVM AdvancedEncryption.ExpLUT.Prog

set_option maxHeartbeats 900000
set_option maxRecDepth 10000

private abbrev out (p : Code) := (compile p).lenBoundT
private abbrev time (p : Code) := (compile p).timeBoundT
private abbrev bounded (v : Fin 105 → ℕ) (M : ℕ) := ∀ j, v j ≤ M
private abbrev transform := Code.seq (.cp rQx rZ) (.seq (.mvR rQx rQa) (.op .aut rQy rQx rQk))

private theorem remaining_queue (l : Fin 105 → ℕ) : out transform l (tR rQa) ≤ l (tR rQa) := by
  let cp := Code.cp rQx rZ
  let v := out cp l
  let mv := Code.mvR rQx rQa
  let u := out mv v
  have before : v (tR rQa) = l (tR rQa) := register_width cp _ _ (by decide +kernel) l
  have after : out (.op .aut rQy rQx rQk) u (tR rQa) = u (tR rQa) :=
    XProg.lenBoundT_of_preserves _ _ (preserves_compile _ _ (by rfl)) _
  apply after.le.trans
  let e := mkE (fMv rQx rQa 37) (fMv_inj (by decide : rQx ≠ rQa) (Or.inl rfl))
  change (compile (.mvR rQx rQa)).lenBoundT v (e 0) ≤ _
  rw [compile,dite_eq_right (by decide : rQx ≠ rQa)]
  change embedF e v _ (e 0) ≤ _
  rw [embedF_apply_self,←before]
  let z := v ∘ e
  let ρ := supB z :: List.ofFn z
  have h := Tape.Sym.bounds_of_check ValVM.check_mvPc ρ (ℓ := z)
    (fun i => by fin_cases i <;> simp [ρ,Tape.Sym.bnd,Tape.Sym.aGet,ValVM.xs,List.getD_eq_getElem?_getD])
    (le_supB z)
  change ValVM.mvPc.lenBoundT z 0 ≤ z 0
  simpa [ρ,Tape.Sym.aGet,List.ofFn_succ] using h.1 0 (by decide)

def transformClock (M R : ℕ) :=
  (compile transform).flat.tbC*(M+1)^4+(4*R+6)*(2*M+5)

private theorem seq_time (p q : Code) (v) : time (.seq p q) v = time p v + time q (out p v) := rfl
private theorem seq_out (p q : Code) (v) : out (.seq p q) v = out q (out p v) := rfl

private theorem body_clock (v) : time autQBody v = time transform v +
    time (.app rQa rQy) (out transform v) := by
  simp only [autQBody,transform,seq_time,seq_out,Nat.add_assoc]

/-- The actual queue automorphism appends at most one ring word per counter tick. -/
theorem correction_aut_queue (M R : ℕ) (l : Fin 105 → ℕ) (fit : bounded l M)
    (word : l 37 ≤ R) (room : l (tR rQa)+l (tR rQc)*R ≤ M) :
    time autQC l ≤ l (tR rQc)*(2*M+3+transformClock M R+1)+2 ∧ bounded (out autQC l) M := by
  have body (v : Fin 105 → ℕ) (hv : bounded v M) (hw : v 37 ≤ R)
      (hroom : v (tR rQa)+R ≤ M) :
      time autQBody v ≤ transformClock M R ∧ bounded (out autQBody v) M ∧
      out autQBody v 37 ≤ R ∧ out autQBody v (tR rQa) ≤ v (tR rQa)+R := by
    let u := out transform v
    obtain ⟨clock,cap⟩ := nongrowing_clock transform 4 (by decide +kernel) (by decide +kernel) v hv
    have sz : u (tR rQy) ≤ R := (register_width transform _ 37 (by decide +kernel) v).le.trans hw
    have len := remaining_queue v
    obtain ⟨app,afit,alen⟩ := append_register_clock rQa rQy u cap ((Nat.add_le_add len sz).trans hroom)
    have keep := XProg.lenBoundT_of_preserves _ _ (compile_preserves_word autQBody) v
    have tail := app.trans (Nat.mul_le_mul_right _ (Nat.add_le_add_right (Nat.mul_le_mul_left 4 sz) 6))
    rw [body_clock]
    exact ⟨Nat.add_le_add clock tail,afit,keep.le.trans hw,alen.trans (Nat.add_le_add len sz)⟩
  have h := append_loop_clock rQc rQa autQBody M R (transformClock M R)
    (fun v => v 37 ≤ R) (fun h hv => (h 37).trans hv) body l fit word room
  exact ⟨h.1,h.2.1⟩

/-- The inner-product loop consumes its restored column counter. Each round consists
of one word multiplication, one addition and the two row reads. -/
def innerProductClock (M columns : ℕ) :=
  columns*(2*M+3+(compile ipBody).flat.tbC*(M+1)^5+1)+2

private theorem inner_product_clock (M : ℕ) (l : Fin 105 → ℕ) (fit : bounded l M) :
    time ipC l ≤ innerProductClock M (l (tR rQc)) ∧ bounded (out ipC l) M := by
  let cap : Fin 105 → ℕ := fun _ => M
  have step := nongrowing_clock ipBody 5 (by decide +kernel) (by decide +kernel) cap (fun _ => le_rfl)
  have inv : XProg.loopStepT (tR rQc) (compile ipBody) cap ≤ cap :=
    ((compile ipBody).lenBoundT_mono (tailB_le _ cap)).trans step.2
  have bound := XProg.timeBoundT_loop_le_of_inv (tR rQc) (compile ipBody) fit inv
  have round := XProg.roundTimeT_le (compile ipBody) (tR rQc) cap
  have peak : supB cap ≤ M := Tape.Prog.supB_le_of (fun _ => le_rfl)
  have each := round.trans (Nat.add_le_add (Nat.add_le_add_right (Nat.mul_le_mul_left 2 peak) 3) step.1)
  exact ⟨bound.trans (Nat.add_le_add_right (Nat.mul_le_mul_left _ (Nat.add_le_add_right each 1)) 2),
    XProg.lenBoundT_loop_le_of_inv (tR rQc) (compile ipBody) fit inv⟩

/-- After the automorphisms the counter is restored and the inner product consumes
the two rows. Its code does not increase the tape capacity. -/
theorem correction_aut_dot (M R : ℕ) (l : Fin 105 → ℕ) (fit : bounded l M)
    (word : l 37 ≤ R) (room : l (tR rQa)+l (tR rQc)*R ≤ M) :
    time autDotC l ≤
      (compile (.cp 56 rQc)).flat.tbC*(M+1) +
      (l (tR rQc)*(2*M+3+transformClock M R+1)+2 +
        ((compile (.cp rQc 56)).flat.tbC*(M+1)+innerProductClock M (l (tR rQc)))) ∧
      bounded (out autDotC l) M := by
  let save := Code.cp 56 rQc
  let restore := Code.cp rQc 56
  let v := out save l
  obtain ⟨start,cap⟩ := nongrowing_clock save 1 (by decide +kernel) (by decide +kernel) l fit
  have count : v (tR rQc) = l (tR rQc) := register_width save _ _ (by decide +kernel) l
  have queue : v (tR rQa) = l (tR rQa) := register_width save _ _ (by decide +kernel) l
  have bits : v 37 = l 37 := register_width save _ _ (by decide +kernel) l
  obtain ⟨loop,loopCap⟩ := correction_aut_queue M R v cap (bits.le.trans word) (by rw [count,queue]; exact room)
  obtain ⟨copy,copyCap⟩ := nongrowing_clock restore 1 (by decide +kernel) (by decide +kernel) _ loopCap
  let x := out autQC v
  have saved : x (tR 56) = l (tR rQc) :=
    (XProg.lenBoundT_of_preserves _ _ (preserves_compile autQC 56 (by decide +kernel)) v).trans
      (register_width save _ _ (by decide +kernel) l)
  have restored := (register_width restore (tR rQc) (tR 56) (by decide +kernel) x).trans saved
  obtain ⟨dot,dotCap⟩ := inner_product_clock M (out restore x) copyCap
  change out restore x (tR rQc) = l (tR rQc) at restored
  rw [restored] at dot
  rw [count] at loop
  rw [pow_one] at start copy
  exact ⟨Nat.add_le_add start (Nat.add_le_add loop (Nat.add_le_add copy dot)),dotCap⟩

/-- The inner product keeps its accumulator within one word even when the counter is zero. -/
theorem correction_inner_width (l : Fin 105 → ℕ) (R : ℕ)
    (start : l (tR rIa) ≤ R) (word : l 37 ≤ R) : out ipC l (tR rIa) ≤ R := by
  let step := XProg.loopStepT (tR rQc) (compile ipBody)
  have inv (j : ℕ) : (step^[j] l) (tR rIa) ≤ R ∧ (step^[j] l) 37 ≤ R := by
    induction j with
    | zero => exact ⟨start,word⟩
    | succ j ih =>
      let v := step^[j] l
      let u := tailB (tR rQc) v
      have hw : u 37 ≤ R := (tailB_le _ v 37).trans ih.2
      rw [Function.iterate_succ_apply']
      exact ⟨(register_width ipBody _ 37 (by decide +kernel) u).le.trans hw,
        (XProg.lenBoundT_of_preserves _ _ (compile_preserves_word ipBody) u).le.trans hw⟩
  change (Finset.range (_+1)).sup (fun j => (step^[j] l) (tR rIa)) ≤ R
  exact Finset.sup_le fun j _ => (inv j).1

/-- The complete queue automorphism and dot product return at most one accumulator word. -/
theorem correction_aut_dot_width (l : Fin 105 → ℕ) (R : ℕ)
    (start : l (tR rIa) ≤ R) (word : l 37 ≤ R) : out autDotC l (tR rIa) ≤ R := by
  let pre := Code.seq (.cp 56 rQc) (.seq autQC (.cp rQc 56))
  have keep := XProg.lenBoundT_of_preserves _ _ (preserves_compile pre rIa (by decide +kernel)) l
  have bits := XProg.lenBoundT_of_preserves _ _ (compile_preserves_word pre) l
  exact correction_inner_width (out pre l) R (keep.le.trans start) (bits.le.trans word)

attribute [local irreducible] PolyCost XProg.timeBoundT XProg.lenBoundT MVM.compile

/-- A correction dot product with K automorphisms and K multiply-accumulates,
charged at the physical template widths and the saved queue counter. -/
theorem correction_aut_dot_degree {v : ℕ → Fin 105 → ℕ} {M R : ℕ → ℕ}
    (widths : WordClock.Widths v) (cap : PolyCost M 11)
    (fit : ∀ t j, v t j ≤ M t) (word : ∀ t, v t 37 ≤ R t)
    (room : ∀ t, v t (tR rQa) + v t (tR rQc)*R t ≤ M t)
    (count : PolyCost (fun t => v t (tR rQc)) 2)
    (exponent : PolyCost (fun t => v t (tR rQk)) 2) :
    PolyCost (fun t => time autDotC (v t)) 21 := by
  let save := Code.cp 56 rQc
  let restore := Code.cp rQc 56
  let a t := out save (v t)
  let b t := out autQC (a t)
  let c t := out restore (b t)
  have copied (p : Code) (h : (compile p).flat.NoGrow) (d : (compile p).flat.tbD ≤ 1)
      (l : ℕ → Fin 105 → ℕ) (hl : ∀ t j, l t j ≤ M t) :
      PolyCost (fun t => time p (l t)) 11 ∧ ∀ t j, out p (l t) j ≤ M t := by
    have e t := nongrowing_clock p 1 h d (l t) (hl t)
    refine ⟨((PolyCost.const (compile p).flat.tbC).mul (cap.add (PolyCost.const 1))).mono
      (fun t => by simpa only [pow_one] using (e t).1),fun t => (e t).2⟩
  have space {l : ℕ → Fin 105 → ℕ} (h : ∀ t j, l t j ≤ M t) :
      PolyCost (fun t => supB (l t)) 11 := cap.mono fun t => Tape.Prog.supB_le_of (h t)
  obtain ⟨cs,sa⟩ := copied save (by decide +kernel) (by decide +kernel) v fit
  have keep (p : Code) (r : Fin 64) (h : p.writes r = false) (l : Fin 105 → ℕ) :=
    XProg.lenBoundT_of_preserves _ _ (preserves_compile p r h) l
  have ba t := correction_aut_queue (M t) (R t) (a t) (sa t)
    ((register_width save 37 37 (by decide +kernel) _).le.trans (word t))
    (by simpa only [a,register_width save (tR rQa) (tR rQa) (by decide +kernel),
          register_width save (tR rQc) (tR rQc) (by decide +kernel)] using room t)
  have aw := WordClock.after (fun _ => save) widths (space sa) (fun _ => by decide)
  have sb := space (fun t => (ba t).2)
  have ct := WordClock.autQueue (l := a) aw (count.mono fun t => (keep save rQc (by decide) _).le)
    (exponent.mono fun t => (keep save rQk (by decide) _).le) sb
  obtain ⟨cr,sc⟩ := copied restore (by decide +kernel) (by decide +kernel) b (fun t => (ba t).2)
  have bw := WordClock.after (l := a) (fun _ => autQC) aw sb (fun _ => by decide)
  have cw := WordClock.after (l := b) (fun _ => restore) bw (space sc) (fun _ => by decide)
  have restored t : c t (tR rQc) = v t (tR rQc) :=
    (register_width restore (tR rQc) (tR 56) (by decide +kernel) _).trans
      ((keep autQC 56 (by decide) (a t)).trans (register_width save (tR 56) (tR rQc) (by decide +kernel) _))
  have ip := WordClock.innerProduct (l := c) cw (count.mono fun t => (restored t).le)
    (space (l := fun t => out ipC (c t)) fun t => (inner_product_clock (M t) (c t) (sc t)).2)
  have seq (p q : Code) (u : Fin 105 → ℕ) : time (.seq p q) u =
      time p u + time q (out p u) := seq_time p q u
  simp only [autDotC,seq]
  exact cs.add (ct.add (cr.add ip))

end AdvancedEncryption.ExpLUT.LayerFamily
