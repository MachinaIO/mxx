import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerReductionRowClock

namespace AdvancedEncryption.ExpLUT.LayerFamily.ReductionSetup.QueueClock
open SigabaNeo SigabaNeo.Tape SigabaNeo.Tape.MVM AdvancedEncryption.ExpLUT.Prog Majorant
set_option maxRecDepth 8192
set_option maxHeartbeats 1400000

private def ports : List (Fin 105) := 37 :: [rxTb,rxW,rxTru,rxFal,rxOne,rKc,
  rZ,rTK,rTK1,rTKNK,rT4KNK,rT2KNK,rT2K,rxTs,rxTi,rxCC,rxE].map tR

abbrev Drive (b L : ℕ) (v : Widths) := Small ports L v ∧ v (tR rxTb) ≤ b

private theorem driveScan (bits : ℕ) {p : Code} (cert : Certificate p) (ok : cert.ports.all (· ∈ ports) = true) :
    Scan p (Drive bits) := by
  obtain ⟨g,c,h⟩ := cert.scan
  exact ⟨g,c,fun L M v hv => h L M v (fun i hi => hv.1 _ (of_decide_eq_true (List.all_eq_true.mp ok i hi)))⟩

private def kept (p : Code) := ports.all (fun i => ((Certificate.source p i).map (fun j => decide (j ∈ ports))).getD false)

private theorem driveAfter (b) (p : Code) (ok : kept p = true) (tb : p.writes rxTb = false)
    (L v) (hv : Drive b L v) : Drive b L (Out p v) := by
  refine ⟨?_,(XProg.lenBoundT_of_preserves _ _ (preserves_compile _ _ tb) v).le.trans hv.2⟩
  intro i hi
  have h := List.all_eq_true.mp ok i hi
  cases e : Certificate.source p i with
  | none => simp [e] at h
  | some j =>
    have mem : j ∈ ports := by simpa [e] using h
    exact (Certificate.source_le _ _ _ e v).trans (hv.1 _ mem)

private theorem driveSeq {b p q} (a : Scan p (Drive b)) (z : Scan q (Drive b))
    (ok : kept p = true) (tb : p.writes rxTb = false) : Scan (.seq p q) (Drive b) :=
  a.seq z arg (driveAfter b p ok tb)

private theorem driveRep {b p} (cnt : Fin 64) (a : Scan p (Drive b)) (mem : tR cnt ∈ ports)
    (ok : kept p = true) (tb : p.writes rxTb = false) : Scan (.rep cnt p) (Drive b) :=
  a.rep cnt arg (fun _ _ h => h.1 _ mem)
    (fun _ _ _ down hv => ⟨fun i hi => (down i).trans (hv.1 _ hi),(down _).trans hv.2⟩)
    (driveAfter b p ok tb)

private theorem driveRow (b : ℕ) : Scan xRowC (Drive b) := by
  obtain ⟨g,c,run⟩ := simulateRow b
  have sub : rowInputs.all (· ∈ ports) = true := by decide +kernel
  exact ⟨g,c,fun L M v h => run L M v ⟨fun i hi => h.1 _ (of_decide_eq_true (List.all_eq_true.mp sub i hi)),h.2⟩⟩

local syntax "row_moves" : tactic
macro_rules
  | `(tactic| row_moves) => `(tactic| first
    | exact Certificate.stable _ (by decide +kernel)
    | exact Certificate.append _ _
    | (refine Certificate.seq ?_ ?_ ?_ <;> first | decide +kernel | row_moves)
    | (refine Certificate.rep _ ?_ ?_ <;> first | decide +kernel | row_moves))

private def negateRow : Certificate xNegC := by unfold xNegC xnBody; row_moves
private def tagTT : Certificate xTagTT := by unfold xTagTT; row_moves
private def tagCur : Certificate xTagCur := by unfold xTagCur; row_moves
private def nextUnit : Certificate xENext := by unfold xENext; row_moves
private def firstUnit : Certificate xEInit := by unfold xEInit; row_moves

/-- The rows over the public columns can grow in number with the security parameter. -/
theorem publicRows (b : ℕ) : Scan xPartA (Drive b) := by
  have tagged := driveSeq (driveScan b tagTT (by decide +kernel)) (driveRow b) (by decide +kernel) (by decide +kernel)
  have body := driveSeq (driveScan b negateRow (by decide +kernel)) tagged (by decide +kernel) (by decide +kernel)
  exact driveSeq (Scan.stable (.cp rxE rT2KNK) (by decide +kernel) (Drive b))
    (driveRep rxTs body (by decide +kernel) (by decide +kernel) (by decide +kernel)) (by decide +kernel) (by decide +kernel)

private theorem emitNext (b : ℕ) : Scan (.seq xRowC xENext) (Drive b) :=
  driveSeq (driveRow b) (driveScan b nextUnit (by decide +kernel)) (by decide +kernel) (by decide +kernel)

private theorem afterUnitInit (b) (p : Code) (rows : Scan p (Drive b)) :
    Scan (.seq xEInit p) (Drive b) := by
  apply (driveScan b firstUnit (by decide +kernel)).seq rows ((lit 2).mul arg)
  intro L v h
  have tb := (XProg.lenBoundT_of_preserves _ _ (preserves_compile xEInit rxTb (by decide +kernel)) v).le.trans h.2
  refine ⟨?_,tb⟩
  intro i hi
  by_cases e : i = tR rxE
  · subst i
    let start := Code.seq (.cp rxTmp rT2KNK) (.seq (.drop rxTmp rZ) (.cp rxE rxOne))
    let x := Out start v
    have a := Certificate.source_le start (tR rxTmp) (tR rT2KNK) (by decide +kernel) v
    have d := Certificate.source_le start (tR rxE) (tR rxOne) (by decide +kernel) v
    have endWidth := (append_register_clock rxE rxTmp x (M := supB x+supB x)
      (fun i => (le_supB _ i).trans (Nat.le_add_right ..)) (Nat.add_le_add (le_supB ..) (le_supB ..))).2.2
    exact endWidth.trans ((Nat.add_le_add (d.trans (h.1 _ (by decide +kernel))) (a.trans (h.1 _ (by decide +kernel)))).trans_eq (two_mul L).symm)
  · have ok : ports.all (fun i => i == tR rxE || Certificate.source xEInit i == some i) = true := by decide +kernel
    obtain eq | keep := Bool.or_eq_true_iff.mp (List.all_eq_true.mp ok i hi)
    · exact (e (beq_iff_eq.mp eq)).elim
    · exact (Certificate.source_le _ _ _ (beq_iff_eq.mp keep) v).trans ((h.1 _ hi).trans (by change L ≤ 2*L; omega))

private theorem unitRows {b p} (r : Scan p (Drive b)) (keep : kept p = true) (tb : p.writes rxTb = false) :
    Scan (.seq xEInit (.seq (.cp rxCC rT2K) (.rep rxCC p))) (Drive b) :=
  afterUnitInit _ _ (driveSeq (Scan.stable _ (by decide +kernel) (Drive b))
    (driveRep _ r (by decide +kernel) keep tb) (by decide +kernel) (by decide +kernel))

theorem helperRows (b : ℕ) (current : Bool) : Scan (xCLoopB (if current then xTagCur else xTagTT)) (Drive b) := by
  cases current <;> simp only [Bool.false_eq_true,↓reduceIte] <;> apply unitRows _ (by decide +kernel) (by decide +kernel)
  · exact driveSeq (driveScan b negateRow (by decide +kernel))
      (driveSeq (driveScan b tagTT (by decide +kernel)) (emitNext b) (by decide +kernel) (by decide +kernel))
      (by decide +kernel) (by decide +kernel)
  · exact driveSeq (driveScan b negateRow (by decide +kernel))
      (driveSeq (driveScan b tagCur (by decide +kernel)) (emitNext b) (by decide +kernel) (by decide +kernel))
      (by decide +kernel) (by decide +kernel)

theorem unitMatrixRows (b : ℕ) : Scan xPartC (Drive b) := by
  apply unitRows _ (by decide +kernel) (by decide +kernel)
  exact driveSeq (Scan.stable _ (by decide +kernel) (Drive b))
    (driveSeq (driveScan b tagTT (by decide +kernel)) (emitNext b) (by decide +kernel) (by decide +kernel))
    (by decide +kernel) (by decide +kernel)

end AdvancedEncryption.ExpLUT.LayerFamily.ReductionSetup.QueueClock
