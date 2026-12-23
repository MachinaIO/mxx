import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerReductionRowDrivers

namespace AdvancedEncryption.ExpLUT.LayerFamily.ReductionSetup.QueueClock
open SigabaNeo SigabaNeo.Tape SigabaNeo.Tape.MVM AdvancedEncryption.ExpLUT.Prog Majorant
set_option maxRecDepth 8192

private abbrev Shape (b : ℕ) (v : Widths) := v (tR rxTb) ≤ b ∧ v (tR rxW) ≤ 2^b
private def Budget (p : Code) (I : Widths → Prop) := ∃ m : Majorant, ∀ M v, I v → Fits v M →
  Time p v ≤ m.eval M ∧ Fits (Out p v) (m.eval M)

private theorem fromScan {b p} (s : Scan p (Drive b)) : Budget p (Shape b) := by
  obtain ⟨g,c,run⟩ := s
  refine ⟨(arg.add g).add (c.comp (arg.add arg)),?_⟩
  intro M v h fit
  obtain ⟨t,o⟩ := run M M v ⟨fun i _ => fit i,h.1⟩ fit
  exact ⟨t.trans (Nat.le_add_left ..),fun i => (o i).trans (Nat.le_add_right ..)⟩

private theorem serial {p q I J} (a : Budget p I) (b : Budget q J)
    (handoff : ∀ v, I v → J (Out p v)) : Budget (.seq p q) I := by
  obtain ⟨f,h⟩ := a
  obtain ⟨g,k⟩ := b
  refine ⟨f.add (g.comp f),?_⟩
  intro M v hv fit
  obtain ⟨tm,x⟩ := h _ _ hv fit
  obtain ⟨tt,y⟩ := k _ _ (handoff _ hv) x
  exact ⟨Nat.add_le_add tm tt,fun i => (y i).trans (Nat.le_add_left ..)⟩

private theorem shapeAfter {b p} (tb : p.writes rxTb = false) (w : p.writes rxW = false)
    (v : Widths) (h : Shape b v) : Shape b (Out p v) :=
  ⟨(XProg.lenBoundT_of_preserves _ _ (preserves_compile _ _ tb) v).le.trans h.1,
   (XProg.lenBoundT_of_preserves _ _ (preserves_compile _ _ w) v).le.trans h.2⟩

private theorem moves (p : Code) (h : (compile p).flat.NoGrow) (I) : Budget p I := by
  obtain ⟨g,c,run⟩ := Scan.stable p h (fun _ v => I v)
  refine ⟨(arg.add (g.comp (lit 0))).add c,?_⟩
  intro M v hv fit
  obtain ⟨tm,space⟩ := run 0 M v hv fit
  rw [Nat.add_zero] at tm
  exact ⟨tm.trans (Nat.le_add_left ..),fun i => (space i).trans (Nat.le_add_right ..)⟩

private theorem append (dst src : Fin 64) (I : Widths → Prop) : Budget (.app dst src) I := by
  obtain ⟨g,c,run⟩ := Scan.append dst src
  refine ⟨(arg.add g).add (c.comp (arg.add arg)),?_⟩
  intro M v _ fit
  obtain ⟨tm,space⟩ := run M M v (fit _) fit
  exact ⟨tm.trans (Nat.le_add_left ..),fun i => (space i).trans (Nat.le_add_right ..)⟩

private def iterateCap (f : Majorant) : ℕ → Majorant
  | 0 => arg
  | n+1 => (iterateCap f n).add (f.comp (iterateCap f n))

private theorem fixedLoop {p b} (cnt : Fin 64) (n : ℕ) (work : Budget p (Shape b))
    (tb : p.writes rxTb = false) (w : p.writes rxW = false) :
    Budget (.rep cnt p) (fun v => Shape b v ∧ v (tR cnt) ≤ n) := by
  obtain ⟨f,body⟩ := work
  let cap := iterateCap f n
  let round := (((lit 2).mul cap).add (lit 3)).add (f.comp cap)
  refine ⟨cap.add (((lit n).mul (round.add (lit 1))).add (lit 2)),?_⟩
  intro M v hv fit
  let step := XProg.loopStepT (tR cnt) (compile p)
  have inv (j : ℕ) : Shape b (step^[j] v) ∧ Fits (step^[j] v) ((iterateCap f j).eval M) := by
    induction j with
    | zero => exact ⟨hv.1,fit⟩
    | succ j ih =>
      let u := step^[j] v
      let y := tailB (tR cnt) u
      have hy : Shape b y := ⟨(tailB_le _ u _).trans ih.1.1,(tailB_le _ u _).trans ih.1.2⟩
      rw [Function.iterate_succ_apply']
      exact ⟨shapeAfter tb w _ hy,fun i => ((body _ _ hy (fun i => (tailB_le _ u i).trans (ih.2 i))).2 i).trans (Nat.le_add_left ..)⟩
  have mono : Monotone fun j => (iterateCap f j).eval M := monotone_nat_of_le_succ (fun _ => Nat.le_add_right ..)
  have each j (hj : j ≤ v (tR cnt)) : Fits (step^[j] v) (cap.eval M) := fun i =>
    ((inv j).2 i).trans (mono (hj.trans hv.2))
  constructor
  · apply (XProg.timeBoundT_loop_le (tR cnt) (compile p) v (R := round.eval M) _).trans
      ((Nat.add_le_add_right (Nat.mul_le_mul_right _ hv.2) _).trans (Nat.le_add_left ..))
    intro j hj
    let u := step^[j] v
    have h := (inv j).1
    have small : Shape b (tailB (tR cnt) u) := ⟨(tailB_le _ u _).trans h.1,(tailB_le _ u _).trans h.2⟩
    exact Nat.add_le_add (Nat.add_le_add_right (Nat.mul_le_mul_left 2 (Tape.Prog.supB_le_of (each _ hj.le))) _)
      (body _ _ small (fun i => (tailB_le _ u i).trans (each _ hj.le i))).1
  · exact fun i => (Tape.iterSupT_le (g := step) each i).trans (Nat.le_add_right ..)

private theorem helpers (b : ℕ) : Budget xPartB (Shape b) := by
  have s : Budget xSBody (Shape b) := serial (fromScan (helperRows b true))
    (serial (fromScan (helperRows b false)) (append _ _ _) (shapeAfter (by decide +kernel) (by decide +kernel)))
    (shapeAfter (by decide +kernel) (by decide +kernel))
  have cpS : Budget (.seq (.cp rxCS rxTb) (.seq (.rep rxCS xSBody) (.app rxTi rxFal))) (Shape b) := by
    apply serial (moves _ (by decide +kernel) _) (serial (fixedLoop rxCS b s (by decide +kernel) (by decide +kernel))
      (append _ _ _) (fun v h => shapeAfter (p := .rep rxCS xSBody) (by decide +kernel) (by decide +kernel) v h.1))
    intro v h
    exact ⟨shapeAfter (p := .cp rxCS rxTb) (by decide +kernel) (by decide +kernel) v h,
      (register_width (.cp rxCS rxTb) _ _ (by decide +kernel) v).le.trans h.1⟩
  have inner : Budget xIBody (Shape b) :=
    serial (moves _ (by decide +kernel) _) cpS (shapeAfter (by decide +kernel) (by decide +kernel))
  apply serial (moves _ (by decide +kernel) _) _ (shapeAfter (by decide +kernel) (by decide +kernel))
  apply serial (moves _ (by decide +kernel) _) (fixedLoop rxCI (2^b) inner (by decide +kernel) (by decide +kernel))
  intro v h
  exact ⟨shapeAfter (p := .cp rxCI rxW) (by decide +kernel) (by decide +kernel) v h,
    (register_width (.cp rxCI rxW) _ _ (by decide +kernel) v).le.trans h.2⟩

/-- The complete compiled X matrix reconstruction, including every public,
helper and unit row, runs in polynomial time on its installed address widths. -/
theorem rowMatrix_resources (b : ℕ) (l : ℕ → Widths) {a : ℕ}
    (input : PolyCost (fun t => supB (l t)) a)
    (dims : ∀ t, l t (tR rxTb) ≤ b ∧ l t (tR rxW) ≤ 2^b) :
    ∃ d w, PolyCost (fun t => Time simXC (l t)) d ∧
      PolyCost (fun t => supB (Out simXC (l t))) w := by
  have proof : Budget simXC (Shape b) := serial (moves _ (by decide +kernel) _)
    (serial (fromScan (publicRows b)) (serial (helpers b) (fromScan (unitMatrixRows b))
      (shapeAfter (by decide +kernel) (by decide +kernel))) (shapeAfter (by decide +kernel) (by decide +kernel)))
    (shapeAfter (by decide +kernel) (by decide +kernel))
  obtain ⟨m,h⟩ := proof
  obtain ⟨_,bound⟩ := m.poly input
  exact ⟨_,_,bound.mono fun t => (h _ _ (dims t) (le_supB _)).1,
    bound.mono fun t => Finset.sup_le fun i _ => (h _ _ (dims t) (le_supB _)).2 i⟩

end AdvancedEncryption.ExpLUT.LayerFamily.ReductionSetup.QueueClock
