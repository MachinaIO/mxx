import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerReductionRowLoopClock

namespace AdvancedEncryption.ExpLUT.LayerFamily.ReductionSetup.QueueClock
open SigabaNeo SigabaNeo.Tape SigabaNeo.Tape.MVM AdvancedEncryption.ExpLUT.Prog Majorant
set_option maxRecDepth 8192
set_option maxHeartbeats 1600000

private abbrev finishRound := Code.seq (.app rxP rxP) (.app rxT rxFal)
private def finishCert : Certificate finishRound :=
  Certificate.seq (Certificate.append _ _) (Certificate.append _ _) (by decide +kernel)
private def afterLoad := Certificate.seq vectorSteps finishCert (by decide +kernel)
private abbrev beforeReset := Code.seq (.cp rMA rT4KNK) (.seq (.mv rMA rxHs rT4KNK) (.drop rxHs rT4KNK))
private abbrev afterReset := Code.seq (.cp rxQs rxQ) (.cp rxPc rxP)

private theorem round_reset (v : Widths) : Out xRoundPre v (tR rxJ) = 0 :=
  register_width afterReset (tR rxJ) (tR rxJ) (by decide +kernel) (Out (.clr rxJ) (Out beforeReset v))

private def round : Certificate xRoundBody := by
  let reads := afterLoad.ports.filter (· != tR rxJ)
  let deps := reads.filterMap (Certificate.source xRoundPre)
  refine ⟨deps,?_⟩
  apply (Scan.stable xRoundPre (by decide +kernel) (Small deps)).seq afterLoad.scan arg
  intro L v h i hi
  by_cases cleared : i = tR rxJ
  · subst i; exact (round_reset v).le.trans (Nat.zero_le L)
  · have mem : i ∈ reads := List.mem_filter.mpr ⟨hi,by simpa using cleared⟩
    have all : reads.all (fun j => (Certificate.source xRoundPre j).isSome) = true := by decide +kernel
    obtain ⟨j,e⟩ := Option.isSome_iff_exists.mp ((List.all_eq_true.mp all) i mem)
    exact (Certificate.source_le _ _ _ e v).trans (h _ (List.mem_filterMap.mpr ⟨i,mem,e⟩))

private abbrev beforeDouble := Code.seq xRoundPre (.rep rxPc xStepBody)
private theorem round_operands (L : ℕ) (v : Widths) (h : Small round.ports L v) :
    Small round.ports (2*L) (Out xRoundBody v) := by
  intro i hi
  by_cases power : i = tR rxP
  · subst i
    let u := Out beforeDouble v
    have old := (XProg.lenBoundT_of_preserves _ _ (preserves_compile beforeDouble rxP (by decide +kernel)) v).le.trans (h _ hi)
    have chunk := append_register_clock rxP rxP u (M := supB u+supB u)
      (fun i => (le_supB _ i).trans (Nat.le_add_right ..)) (Nat.add_le_add (le_supB ..) (le_supB ..))
    have last := register_width (.app rxT rxFal) (tR rxP) (tR rxP) (by decide +kernel) (Out (.app rxP rxP) u)
    exact last.le.trans (chunk.2.2.trans ((Nat.add_le_add old old).trans_eq (two_mul L).symm))
  · have same : round.ports.all (fun i => i == tR rxP || Certificate.source xRoundBody i == some i) = true := by decide +kernel
    obtain e | k := Bool.or_eq_true_iff.mp ((List.all_eq_true.mp same) i hi)
    · exact (power (beq_iff_eq.mp e)).elim
    · exact (Certificate.source_le _ _ _ (beq_iff_eq.mp k) v).trans ((h _ hi).trans (by omega))

private abbrev rowInit := Code.seq (.cp rxQ rxV0) <| .seq (.clr rxT) <| .seq (.cp rxP rxTru) <|
  .seq (.cp rxHs rxH) (.cp rxRc rxTb)
private abbrev emit := Code.seq (.cp rxOc rxW) (.rep rxOc xOutBody)
private def emitCert : Certificate emit := by
  unfold emit xOutBody
  repeat' first
    | exact Certificate.stable _ (by decide +kernel)
    | exact Certificate.append _ _
    | refine Certificate.seq ?_ ?_ ?_
    | refine Certificate.rep _ ?_ ?_
    | decide +kernel

def rowInputs := round.ports.filterMap (Certificate.source rowInit) ++ emitCert.ports

/-- Complete reconstruction of a single X row, including the doubling loop
over the fixed address bits and the loop that emits its matrix entries. -/
theorem simulateRow (bits : ℕ) : Scan xRowC (fun L v => Small rowInputs L v ∧ v (tR rxTb) ≤ bits) := by
  let I L v := Small rowInputs L v ∧ v (tR rxTb) ≤ bits
  have r := round.boundedRounds rxRc bits round_operands
  have start := (Scan.stable rowInit (by decide +kernel) I).seq r arg (by
    intro L v h
    refine ⟨?_,(register_width rowInit _ _ (by decide +kernel) v).le.trans h.2⟩
    intro i hi
    have all : round.ports.all (fun j => (Certificate.source rowInit j).isSome) = true := by decide +kernel
    obtain ⟨j,e⟩ := Option.isSome_iff_exists.mp (List.all_eq_true.mp all i hi)
    exact (Certificate.source_le _ _ _ e v).trans (h.1 _ (List.mem_append_left _ (List.mem_filterMap.mpr ⟨i,hi,e⟩))))
  obtain ⟨g,c,run⟩ := start.seq emitCert.scan arg (by
    intro L v h i hi
    have all : emitCert.ports.all (fun i => Certificate.source (.seq rowInit (.rep rxRc xRoundBody)) i == some i) = true := by decide +kernel
    exact (Certificate.source_le _ _ _ (beq_iff_eq.mp (List.all_eq_true.mp all i hi)) v).trans (h.1 _ (List.mem_append_right _ hi)))
  refine ⟨g,c,fun L M v hv fit => ?_⟩
  obtain ⟨time,space⟩ := run L M v hv fit
  have seqTime (p q : Code) (v) : Time (.seq p q) v = Time p v + Time q (Out p v) := rfl
  have seqOut (p q : Code) (v) : Out (.seq p q) v = Out q (Out p v) := rfl
  exact ⟨by simpa only [xRowC,rowInit,emit,seqTime,seqOut,Nat.add_assoc] using time,space⟩

end AdvancedEncryption.ExpLUT.LayerFamily.ReductionSetup.QueueClock
