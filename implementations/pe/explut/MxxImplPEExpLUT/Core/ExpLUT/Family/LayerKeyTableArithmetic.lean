import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerKeyMatrixSweep
import SigabaNeoStd.Machines.Prog.BoundedDegreeLoop

namespace AdvancedEncryption.ExpLUT.LayerFamily
open SigabaNeo SigabaNeo.Tape Tape.Prog Tape.MVM AdvancedEncryption.ExpLUT.Prog PackedDegree

private abbrev G (s : ℕ) (j : Fin 105) := grade 11 s j.val
private abbrev base := keyRegisterLayout

private def Pass (s o d : ℕ) (p : Code) := ∀ l, FitsDegrees (G s) l →
  PolyCost (fun t => (compile p).flat.timeBoundT (l t)) d ∧
    FitsDegrees (G o) (fun t => (compile p).flat.lenBoundT (l t))

private theorem cert {s o d p} (h : between 11 5 s o d (compile p).flat = true) : Pass s o d p :=
  fun _ hl => degree_transition h hl

private theorem splitLen (x y : Tape.Prog k) (v : Fin k → ℕ) :
    (x.seq y).lenBoundT v = y.lenBoundT (x.lenBoundT v) := rfl

private theorem join {s o v d p q} (a : Pass s o d p) (b : Pass o v d q) : Pass s v d (.seq p q) := by
  intro l hl
  obtain ⟨f,fit⟩ := a l hl
  obtain ⟨u,out⟩ := b _ fit
  exact ⟨by simpa only [MVM.compile,XProg.flat,timeBoundT_seq,Nat.max_self] using f.add u,out⟩

private theorem bounded {s d p} (i : Fin 64) (zero : G s (tR i) = 0) (hd : 11 ≤ d)
    (body : Pass s s d p) : Pass s s d (.rep i p) :=
  DegreePhase.loop_const _ zero (fun j => (min_le_left ..).trans hd) body

private def narrow (s : ℕ) (reg : Fin 64) (d : ℕ) := write s (tR reg).val (2^(d+1)-1)

private theorem doubleCounter (r : Fin 64) {s d} (room : G s (tR r) ≤ G s 39)
    (clock : G s (tR r)+11 ≤ d) : Pass s s d (.app r r) := by
  have eq : (compile (.app r r)).flat = appT (tR r) (tR r) 39 40 := by
    rw [MVM.compile,dite_eq_left rfl]
    change map _ (appT _ _ _ _) = _
    rw [map_appT]
    rfl
  unfold Pass
  rw [eq]
  have a : tR r ≠ 39 := by intro e; have v : 41+r.val = 39 := congrArg Fin.val e; omega
  have b : tR r ≠ 40 := by intro e; have v : 41+r.val = 40 := congrArg Fin.val e; omega
  exact DegreePhase.append a b (by decide) a b le_rfl room (fun j => min_le_left ..) clock

set_option maxRecDepth 150000
set_option maxHeartbeats 650000

private def chainState := narrow (narrow base rCt 0) rPw2 0

private theorem chain_pass : Pass base base 25 chainC := by
  have head : Pass base chainState 25
      (.seq (.cp rSs rAautW) (.seq (.cp rHs rHW) (.seq (.cp rPw2 rBit1) (.cp rCt rTb)))) :=
    cert (by decide +kernel)
  have body : Pass chainState chainState 25 chBody := by
    unfold chBody
    exact join (cert (o := chainState) (by decide +kernel)) (join (cert (o := chainState) (by decide +kernel))
      (doubleCounter _ (by decide +kernel) (by decide +kernel)))
  intro l hl
  obtain ⟨front,fit⟩ := head l hl
  obtain ⟨tail,out⟩ := bounded rCt (by decide +kernel : G chainState (tR rCt) = 0) (by decide) body _ fit
  have weak : ∀ j : Fin 105, G chainState j ≤ G base j := by decide +kernel
  have clock (v : Fin 105 → ℕ) (p q u w z : Tape.Prog 105) :
      (p.seq (q.seq (u.seq (w.seq z)))).timeBoundT v =
      (p.seq (q.seq (u.seq w))).timeBoundT v + z.timeBoundT ((p.seq (q.seq (u.seq w))).lenBoundT v) :=
    by simp only [timeBoundT_seq,Nat.add_assoc]; rfl
  refine ⟨(front.add tail).mono (fun t => (clock _ _ _ _ _ _).le),fun j => (out j).weaken (weak j)⟩

private def coefState := narrow (narrow (narrow base rCu 0) rCb 0) rCnt 0
private def coefOuter := narrow base rCu 0

private theorem coef_pass : Pass base base 19 cfA := by
  have first : Pass base coefOuter 19 (.seq (.cp rCp rCs) coefPre) := cert (by decide +kernel)
  have bit : Pass coefState coefState 19 bitBody := by
    unfold bitBody
    exact join (cert (o := coefState) (by decide +kernel)) (join (cert (o := coefState) (by decide +kernel))
      (doubleCounter _ (by decide +kernel) (by decide +kernel)))
  have entry : Pass coefOuter coefOuter 19 uBody := by
    unfold uBody
    have inner := bounded rCb (by decide +kernel : G coefState (tR rCb) = 0) (by decide) bit
    exact join (cert (s := coefOuter) (o := coefOuter) (by decide +kernel))
      (join (cert (o := narrow coefOuter rCnt 0) (by decide +kernel))
      (join (cert (o := coefState) (by decide +kernel)) (join inner (cert (by decide +kernel)))))
  have loop := bounded rCu (by decide +kernel : G coefOuter (tR rCu) = 0) (by decide) entry
  have back : Pass coefOuter base 19 (.seq (.op .mul rAl rAl rXc) (.op .rot rAl rAl rTb)) :=
    cert (by decide +kernel)
  have regroup {s o v d} (p q x : Code) (a : Pass s o d (.seq p q)) (b : Pass o v d x) :
      Pass s v d (.seq p (.seq q x)) := by
    intro l hl
    obtain ⟨one,fit⟩ := a l hl
    obtain ⟨two,out⟩ := b _ fit
    refine ⟨?_,out⟩
    simpa only [MVM.compile,XProg.flat,timeBoundT_seq,splitLen,Nat.add_assoc,Nat.max_self] using one.add two
  exact regroup _ _ _ first (join loop back)

private theorem streamAppend (r u : Fin 64) (hr : r ≠ u) (o : G base (tR u) ≤ G base (tR r))
    (a : G base (tR u) ≤ G base 39) : Pass base base 22 (.app r u) := by
  have eq : (compile (.app r u)).flat = appT (tR r) (tR u) 39 40 := by
    rw [MVM.compile,dite_eq_right hr]
    change map _ (appT _ _ _ _) = _
    rw [map_appT]
    rfl
  unfold Pass
  rw [eq]
  have diff (j : Fin 64) : tR j ≠ 39 ∧ tR j ≠ 40 := by
    constructor <;> intro e <;> have v := congrArg Fin.val e <;> simp [tR] at v <;> omega
  exact DegreePhase.append (diff r).1 (diff r).2 (by decide) (diff u).1 (diff u).2 o a
    (fun _ => min_le_left ..) (Nat.add_le_add_right (min_le_left ..) 11)

private theorem streamBody (gadget : Bool) : Pass base base 22 (if gadget then agBody else maBody) := by
  cases gadget
  · unfold maBody
    repeat' apply join (cert (o := base) (by decide +kernel))
    exact streamAppend _ _ (by decide) (by decide +kernel) (by decide +kernel)
  · exact join (streamAppend _ _ (by decide) (by decide +kernel) (by decide +kernel))
      (cert (by decide +kernel))

private theorem matrixPost : Pass base base 22 agPost := by
  unfold agPost
  exact join (cert (o := base) (by decide +kernel))
    (join (streamAppend _ _ (by decide) (by decide +kernel) (by decide +kernel))
    (join (streamAppend _ _ (by decide) (by decide +kernel) (by decide +kernel))
      (streamAppend _ _ (by decide) (by decide +kernel) (by decide +kernel))))

attribute [local irreducible] PolyCost

private theorem streamPreserves (gadget : Bool) :
    ∀ j : Fin 105, G base j = 11 ∨ (compile (.rep rCi (if gadget then agBody else maBody))).flat.preservesB j = true := by
  cases gadget <;> decide +kernel

private theorem streamClock (gadget : Bool) {l : ℕ → Fin 105 → ℕ} (hl : FitsDegrees (G base) l)
    (hc : PolyCost (fun t => l t (tR rCi)) 2)
    (hx : PolyCost (fun t => if gadget then l t (tR rX0) else 0) 4) :
    let p := if gadget then agBody else maBody
    PolyCost (fun t => (compile (.rep rCi p)).flat.timeBoundT (l t)) 24 ∧
      FitsDegrees (G base) (fun t => (compile (.rep rCi p)).flat.lenBoundT (l t)) := by
  intro p
  let acc := if gadget then rRo0 else rAccL
  let R t := max (l t 37) (if gadget then l t (tR rX0) else 0)
  let M t := supB (l t)+l t (tR acc)+l t (tR rCi)*R t
  have cap := hl.peak (d := 11) fun _ => min_le_left ..
  have word : PolyCost (fun t => l t 37) 4 := by
    simpa only [show G base 37 = 4 by decide +kernel] using hl 37
  have hR : PolyCost R 4 := word.max hx
  have hM : PolyCost M 11 := (cap.add ((hl _).weaken (min_le_left ..))).add (hc.mul hR)
  obtain ⟨w,certified⟩ := key_matrix_stream gadget
  have fits (t) : ∀ j, (compile (.rep rCi p)).flat.lenBoundT (l t) j ≤ M t := by
    rw [XProg.lenBoundT_flat]
    exact (certified (M t) (R t) (l t) (fun j => (le_supB (l t) j).trans (by dsimp only [M]; omega))
      (le_max_left ..) (le_max_right ..) (by dsimp only [M,acc]; omega)).2.1
  have preserve := streamPreserves gadget
  have out : FitsDegrees (G base) (fun t => (compile (.rep rCi p)).flat.lenBoundT (l t)) := by
    intro j
    rcases preserve j with h|h
    · rw [h]; exact hM.mono fun t => fits t j
    · exact (hl j).mono fun t => (lenBoundT_of_preserves _ _ (preserves_of_preservesB h) _).le
  exact ⟨loop_clock_of_output (g := G base) (l := l) (a := 2) (b := 22) (compile p).flat (tR rCi) hc out (fun _ => (min_le_left ..).trans
    (by decide : 11 ≤ 22)) (fun v hv => (streamBody gadget v hv).1),out⟩

private theorem source (p : Code) (i j : Fin 105) (h : (compile p).flat.widthSource i = some j) (l) :
    (compile p).flat.lenBoundT l i = l j := widthSource_sound _ _ _ _ h

/-- All K gadget rows or all 4K matrix-addition rows, including the streamed appends. -/
private theorem matrices {l : ℕ → Fin 105 → ℕ} (hl : FitsDegrees (G base) l)
    (gadget : Bool) (alpha : gadget = true → PolyCost (fun t => l t (tR rAl)) 4) :
    let p := if gadget then agC else matAddC
    PolyCost (fun t => (compile p).flat.timeBoundT (l t)) 24 ∧
      FitsDegrees (G base) (fun t => (compile p).flat.lenBoundT (l t)) := by
  let pre := if gadget then agPre else maPre
  let v t := (compile pre).flat.lenBoundT (l t)
  have header : Pass base base 24 pre := cert (by cases gadget <;> decide +kernel)
  obtain ⟨start,fit⟩ := header _ hl
  have count : PolyCost (fun t => v t (tR rCi)) 2 := by
    let r := if gadget then rTK else rT4K
    have degree : G base (tR r) = 2 := by cases gadget <;> decide +kernel
    have f := hl (tR r)
    rw [degree] at f
    exact f.mono fun t => (source pre _ _ (by cases gadget <;> decide +kernel) _).le
  have value : PolyCost (fun t => if gadget then v t (tR rX0) else 0) 4 := by
    cases gadget
    · exact (PolyCost.const 0).weaken (by decide)
    · exact (alpha rfl).mono fun t => (source agPre (tR rX0) (tR rAl) (by decide +kernel) _).le
  obtain ⟨table,rows⟩ := streamClock gadget fit count value
  cases gadget
  · refine ⟨?_,rows⟩
    change PolyCost (fun t => (compile maPre).flat.timeBoundT (l t) +
      ((compile (.rep rCi maBody)).flat.timeBoundT (v t))) 24
    exact start.add table
  · obtain ⟨last,out⟩ := matrixPost _ rows
    refine ⟨?_,out⟩
    change PolyCost (fun t => (compile agPre).flat.timeBoundT (l t) +
      ((compile (.rep rCi agBody)).flat.timeBoundT (v t) + (compile agPost).flat.timeBoundT _)) 24
    exact start.add (table.add last)

/-- The complete automorphism chain and either LUT coefficient use the VM's dimension tapes.
The table size and the number of address bits are constants at fixed state count. -/
theorem key_table_arithmetic {l : ℕ → Fin 105 → ℕ} (fit : FitsDegrees (G base) l) :
    PolyCost (fun t => (compile chainC).timeBoundT (l t)) 25 ∧
    PolyCost (fun t => (compile cfA).timeBoundT (l t)) 19 ∧
    PolyCost (fun t => (compile cfV).timeBoundT (l t)) 19 := by
  have value : Pass base base 19 cfV := cert (by decide +kernel)
  exact ⟨(chain_pass _ fit).1.mono fun t => XProg.timeBoundT_le_flat ..,
    (coef_pass _ fit).1.mono fun t => XProg.timeBoundT_le_flat ..,
    (value _ fit).1.mono fun t => XProg.timeBoundT_le_flat ..⟩

private theorem weakenPass {s o a b p} (h : Pass s o a p) (le : a ≤ b) : Pass s o b p := by
  intro l hl
  obtain ⟨clk,fit⟩ := h l hl
  exact ⟨clk.weaken le,fit⟩

private def alphaState := narrow base rAl 4
private theorem alphaGrade : ∀ j : Fin 105, G alphaState j = if j = tR rAl then 4 else G base j := by decide +kernel

private theorem alphaFits {l : ℕ → Fin 105 → ℕ} (hl : FitsDegrees (G base) l)
    (h : PolyCost (fun t => l t (tR rAl)) 4) : FitsDegrees (G alphaState) l := by
  intro j
  rw [alphaGrade]
  split
  · rename_i e; subst j; exact h
  · exact hl j

private theorem baseFits {l : ℕ → Fin 105 → ℕ} (hl : FitsDegrees (G alphaState) l) : FitsDegrees (G base) l :=
  fun j => (hl j).weaken ((by decide +kernel : ∀ k : Fin 105, G alphaState k ≤ G base k) j)

private theorem chainAlpha : Pass alphaState alphaState 25 chainC := by
  intro l fit
  obtain ⟨clk,out⟩ := chain_pass l (baseFits fit)
  have al : PolyCost (fun t => l t (tR rAl)) 4 := by
    simpa only [show G alphaState (tR rAl) = 4 by decide +kernel] using fit (tR rAl)
  exact ⟨clk,alphaFits out (al.mono fun t => (source chainC (tR rAl) (tR rAl) (by decide +kernel) _).le)⟩

private theorem tablePass (u : Bool) : Pass base base 25 (jBodyK (if u then cfA else cfV)) := by
  let cf := if u then cfA else cfV
  have coeff : Pass base alphaState 25 cf := by
    intro l fit
    have h : Pass base base 19 cf := by
      cases u
      · exact cert (by decide +kernel : between 11 5 base base 19 (compile cfV).flat = true)
      · exact coef_pass
    obtain ⟨clk,out⟩ := h l fit
    have word : PolyCost (fun t => l t 37) 4 := by simpa only [show G base 37 = 4 by decide +kernel] using fit 37
    refine ⟨clk.weaken (by decide),alphaFits out (word.mono fun t => ?_)⟩
    rw [XProg.lenBoundT_flat]
    exact (key_coefficient_word_width u _).le
  have ga : Pass alphaState base 25 agC := by
    intro l hl
    have al : PolyCost (fun t => l t (tR rAl)) 4 := by
      simpa only [show G alphaState (tR rAl) = 4 by decide +kernel] using hl (tR rAl)
    obtain ⟨clk,out⟩ := matrices (baseFits hl) true (fun _ => al)
    exact ⟨clk.weaken (by decide),out⟩
  have ma : Pass base base 25 matAddC := by
    intro l hl
    obtain ⟨clk,out⟩ := matrices hl false (by intro e; cases e)
    exact ⟨clk.weaken (by decide),out⟩
  exact join coeff (join (cert (o := alphaState) (by decide +kernel)) (join chainAlpha
    (join (cert (o := alphaState) (by decide +kernel)) (join ga
      (join (cert (o := base) (by decide +kernel)) (join ma (cert (by decide +kernel))))))))

private theorem stepPass (u : Bool) : Pass base base 25 (stepK (if u then cfA else cfV)) := by
  let cf := if u then cfA else cfV
  have pre : Pass base base 25 stepPre := cert (by decide +kernel)
  have finish : Pass base base 25 (.seq (.cp rA rAccL) (.drop rCs rTtab)) := cert (by decide +kernel)
  intro l hl
  obtain ⟨front,fit⟩ := pre _ hl
  let v t := (compile stepPre).flat.lenBoundT (l t)
  have hc : PolyCost (fun t => v t (tR rCj2)) 0 := by
    have small := hl (tR rTW)
    rw [show G base (tR rTW) = 0 by decide +kernel] at small
    exact small.mono fun t => (source stepPre (tR rCj2) (tR rTW) (by decide +kernel) _).le
  have table : DegreePhase (G base) 25 (compile (jBodyK cf)).flat := tablePass u
  obtain ⟨loops,out⟩ := table.loop_bounded (tR rCj2) (fun _ => (min_le_left ..).trans (by decide : 11 ≤ 25)) fit hc
  obtain ⟨back,last⟩ := finish _ out
  refine ⟨?_,last⟩
  change PolyCost (fun t => (compile stepPre).flat.timeBoundT (l t) +
    ((Tape.Prog.loop (tR rCj2) (compile (jBodyK cf)).flat).timeBoundT (v t) +
    (compile (.seq (.cp rA rAccL) (.drop rCs rTtab))).flat.timeBoundT _)) 25
  exact front.add (loops.add back)

/-- All n layers of KeyGen's actual public matrix evaluator, including every LUT entry,
automorphism chain, gadget row and matrix sum. -/
theorem key_matrix_evaluation_degree (S : ℕ) (hS : 0 < S) :
    PolyCost (fun t => (compile evalC).timeBoundT (keyEvalInput S hS t)) 26 := by
  let load := Code.cp rCst rTransitions
  let body := stepK cfA
  let l := keyEvalInput S hS
  let v t := (compile load).flat.lenBoundT (l t)
  have init : Pass base base 26 load := cert (by decide +kernel)
  have front := (init l (key_evaluation_input_degrees S hS)).1
  have count : PolyCost (fun t => v t (tR rCst)) 1 := PolyCost.index.mono fun t =>
    ((source load (tR rCst) (tR rTransitions) (by decide +kernel) _).trans (key_eval_transition_exact S hS t)).le
  have finish (t) : (Tape.Prog.loop (tR rCst) (compile body).flat).lenBoundT (v t) = keyFinalLayerInput S hS t := by
    change (compile (.rep rCst body)).flat.lenBoundT ((compile load).flat.lenBoundT (l t)) = _
    rw [XProg.lenBoundT_flat,XProg.lenBoundT_flat]
    rfl
  have fit : FitsDegrees (G base) (fun t => (Tape.Prog.loop (tR rCst) (compile body).flat).lenBoundT (v t)) := by
    simp only [finish]
    exact key_final_layer_degrees S hS
  have loops := loop_clock_of_output (compile body).flat (tR rCst) count fit
    (fun _ => (min_le_left ..).trans (by decide : 11 ≤ 25)) (fun x hx => (stepPass true x hx).1)
  have back := (stepPass false _ fit).1
  exact (front.add (loops.add back)).mono fun t => XProg.timeBoundT_le_flat (compile evalC) (l t)

end AdvancedEncryption.ExpLUT.LayerFamily
