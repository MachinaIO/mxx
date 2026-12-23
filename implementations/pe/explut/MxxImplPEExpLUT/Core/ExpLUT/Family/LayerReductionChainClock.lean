import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerReductionSlabClock

namespace AdvancedEncryption.ExpLUT.LayerFamily.ReductionSetup.QueueClock
open SigabaNeo SigabaNeo.Tape SigabaNeo.Tape.MVM AdvancedEncryption.ExpLUT.Prog Majorant

private abbrev chooseStep := Code.ifb rS2 seAutStep (.drop rSs seTRec)
private abbrev beforeDouble := Code.seq seChPre chooseStep

private def choice : Certificate chooseStep :=
  Certificate.branch _ chainStep (Certificate.stable _ (by decide +kernel))

set_option maxHeartbeats 1200000 in
private def roundCert : Certificate seChBody :=
  Certificate.seq (Certificate.stable seChPre (by decide +kernel))
    (Certificate.seq choice (Certificate.append rPw2 rPw2) (by decide +kernel)) (by decide +kernel)

set_option maxHeartbeats 1200000 in
/-- One address bit doubles the power-of-two register. All other operands
that determine queue growth keep their widths. -/
private theorem round_operands (L : ℕ) (v : Widths) (h : Small roundCert.ports L v) :
    Small roundCert.ports (2*L) (Out seChBody v) := by
  intro i hi
  by_cases power : i = tR rPw2
  · subst i
    let x := Out beforeDouble v
    have old : x (tR rPw2) ≤ L := (XProg.lenBoundT_of_preserves _ _
      (preserves_compile beforeDouble rPw2 (by decide +kernel)) v).le.trans (h _ hi)
    have chunk := append_register_clock rPw2 rPw2 x (M := supB x+supB x)
      (fun j => (le_supB _ j).trans (Nat.le_add_right ..)) (Nat.add_le_add (le_supB ..) (le_supB ..))
    exact chunk.2.2.trans ((Nat.add_le_add old old).trans_eq (two_mul L).symm)
  · have kept : roundCert.ports.all (fun j => j == tR rPw2 || Certificate.source seChBody j == some j) = true := by
      decide +kernel
    obtain eq | keep := Bool.or_eq_true_iff.mp ((List.all_eq_true.mp kept) i hi)
    · exact (power (beq_iff_eq.mp eq)).elim
    · exact (Certificate.source_le _ _ _ (beq_iff_eq.mp keep) v).trans ((h i hi).trans (by omega))

private abbrev initChain := Code.seq (.cp rSs seSW) (.seq (.cp rPw2 rBit1) (.cp rCt rTb))

def chainInputs : List (Fin 105) := roundCert.ports.filterMap (Certificate.source initChain)

set_option maxHeartbeats 1600000 in
/-- The paired chain has b rounds when the slab templates have b address
bits. Its queue-width increment is independent of the incoming queue length. -/
theorem pairedChain (b : ℕ) : Scan seChainC (fun L v => Small chainInputs L v ∧ v (tR rTb) ≤ b) := by
  have first := Scan.stable initChain (by decide +kernel) (fun L v => Small chainInputs L v ∧ v (tR rTb) ≤ b)
  have repeated := roundCert.boundedRounds rCt b round_operands
  obtain ⟨g,c,run⟩ := first.seq repeated arg (by
    intro L v h
    refine ⟨?_,(register_width initChain _ _ (by decide +kernel) v).le.trans h.2⟩
    intro i hi
    have all : roundCert.ports.all (fun j => (Certificate.source initChain j).isSome) = true := by decide +kernel
    obtain ⟨j,e⟩ := Option.isSome_iff_exists.mp (List.all_eq_true.mp all i hi)
    exact (Certificate.source_le _ _ _ e v).trans (h.1 j (List.mem_filterMap.mpr ⟨i,hi,e⟩)))
  refine ⟨g,c,fun L M v hv fit => ?_⟩
  obtain ⟨tm,space⟩ := run L M v hv fit
  refine ⟨?_,space⟩
  have seqTime (p q : Code) (z) : Time (.seq p q) z = Time p z + Time q (Out p z) := rfl
  have seqOut (p q : Code) (z) : Out (.seq p q) z = Out q (Out p z) := rfl
  simpa only [seChainC,initChain,seqTime,seqOut,Nat.add_assoc] using tm

end AdvancedEncryption.ExpLUT.LayerFamily.ReductionSetup.QueueClock
