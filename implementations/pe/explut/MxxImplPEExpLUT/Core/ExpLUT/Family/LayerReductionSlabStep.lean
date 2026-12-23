import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerReductionChainClock

namespace AdvancedEncryption.ExpLUT.LayerFamily.ReductionSetup.QueueClock
open SigabaNeo SigabaNeo.Tape SigabaNeo.Tape.MVM AdvancedEncryption.ExpLUT.Prog Majorant
set_option maxRecDepth 8192

def templates : List (Fin 105) := 37 :: ((List.finRange 64).filter seConstR).map tR

/-- The width of a query table and the number of bits used for one state
are fixed for a family. Ring parameters and matrix templates can grow. -/
structure Operands (bits L : ℕ) (v : Widths) : Prop where
  widths : Small templates L v
  unit : v (tR rBit1) ≤ 1
  address : v (tR rTb) ≤ bits
  entry : v (tR rTe) ≤ bits
  rows : v (tR rTW) ≤ 2^bits

theorem Operands.down (h : Operands b L v) {z : Widths} (hz : z ≤ v) : Operands b L z :=
  ⟨fun i hi => (hz i).trans (h.widths i hi),(hz _).trans h.unit,(hz _).trans h.address,
    (hz _).trans h.entry,(hz _).trans h.rows⟩

theorem Operands.after {p : Code} (h : Operands b L v)
    (keep : templates.all (fun i => Certificate.source p i == some i) = true) :
    Operands b L (Out p v) := by
  have unchanged (i : Fin 105) (hi : i ∈ templates) := Certificate.source_le p i i
    (beq_iff_eq.mp (List.all_eq_true.mp keep i hi)) v
  exact ⟨fun i hi => (unchanged i hi).trans (h.widths i hi),
    (unchanged _ (by decide +kernel)).trans h.unit,(unchanged _ (by decide +kernel)).trans h.address,
    (unchanged _ (by decide +kernel)).trans h.entry,(unchanged _ (by decide +kernel)).trans h.rows⟩

theorem Operands.afterConst {p : Code} (h : Operands b L v)
    (keep : ∀ r, seConstR r = true → p.writes r = false) : Operands b L (Out p v) := by
  have same (r : Fin 64) (hr : seConstR r = true) :=
    XProg.lenBoundT_of_preserves _ _ (preserves_compile p r (keep r hr)) v
  refine ⟨?_,(same _ (by decide)).le.trans h.unit,(same _ (by decide)).le.trans h.address,
    (same _ (by decide)).le.trans h.entry,(same _ (by decide)).le.trans h.rows⟩
  intro i hi
  obtain eq | mem := List.mem_cons.mp hi
  · subst i
    exact (XProg.lenBoundT_of_preserves _ _ (compile_preserves_word _) v).le.trans (h.widths _ hi)
  · obtain ⟨r,hr,rfl⟩ := List.mem_map.mp mem
    exact (same r (List.mem_filter.mp hr).2).le.trans (h.widths _ hi)

private theorem restrictScan {p : Code} {I J : ℕ → Widths → Prop} (s : Scan p J)
    (le : ∀ L v, I L v → J L v) : Scan p I := by
  obtain ⟨g,c,rule⟩ := s
  exact ⟨g,c,fun L M v h => rule L M v (le L v h)⟩

private theorem selectPorts {u v : List (Fin 105)} (all : u.all (· ∈ v) = true)
    (h : Small v L x) : Small u L x :=
  fun i hi => h i (of_decide_eq_true (List.all_eq_true.mp all i hi))

private abbrev beginEntry := Code.seq (.cp seA rB) <| .seq (.cp seSl seSc) (.op .add seMu rAinS rZ)
private abbrev finishEntry := Code.seq agC <| .seq (.cp seY rMA) <| .seq (.cp seQ seSl) <|
  .seq seMapC <| .seq (.cp seQ seAcc) <| .seq seSumC <| .seq (.cp rMA seY) <|
  .seq (.cp rGX seA) <| .seq ginvMulC <| .seq matAddC <|
  .seq (.op .aut rMu rMu rKc) (.op .add rJ rJ rOne)

set_option maxHeartbeats 1200000 in
private def finishCert : Certificate finishEntry := by
  unfold finishEntry
  repeat' first
    | with_reducible exact gadgetAdd | with_reducible exact mapRows | with_reducible exact sumRows
    | with_reducible exact multiplyGadget | with_reducible exact matrixAdd
    | exact Certificate.stable _ (by decide +kernel)
    | (refine Certificate.seq ?_ ?_ ?_)
    | decide +kernel

private abbrev coeff (update : Bool) := if update then cfA else cfV

private theorem coefficient (bits : ℕ) (update : Bool) : Scan (coeff update) (Operands bits) := by
  obtain ⟨w,run⟩ := Address.key_coefficient_bounds bits (2^bits)
  let K := lit (2^bits)
  refine ⟨K,(lit w).mul (((arg.add K).add (lit 1)).pow 6),?_⟩
  intro L M v h fit
  obtain ⟨time,out⟩ := run update (M+2^bits) v (fun i => (fit i).trans (Nat.le_add_right ..))
    h.unit h.entry h.rows (Nat.le_add_left ..)
  exact ⟨time.trans (Nat.mul_le_mul_left _ (Nat.pow_le_pow_left (by
    change M+2^bits+1 ≤ M+L+2^bits+1; omega) _)),out⟩

set_option maxHeartbeats 1600000 in
theorem slabEntry (bits : ℕ) (update : Bool) : Scan (seJBody (coeff update)) (Operands bits) := by
  let I L v := Operands bits L v ∧ v (tR rAl) ≤ L
  have holds (p : Code) (keep : templates.all (fun i => Certificate.source p i == some i) = true)
      (al : p.writes rAl = false) (L v) (hv : I L v) : I L (Out p v) :=
    ⟨hv.1.after keep,(XProg.lenBoundT_of_preserves _ _ (preserves_compile _ _ al) v).le.trans hv.2⟩
  have chain : Scan seChainC I := restrictScan (pairedChain bits) (fun _ _ h =>
    ⟨selectPorts (by decide +kernel) h.1.widths,h.1.address⟩)
  have finish : Scan finishEntry I := restrictScan finishCert.scan (fun L v h =>
    selectPorts (v := tR rAl :: templates) (by decide +kernel) (fun i hi => by
      rcases List.mem_cons.mp hi with eq | mem
      · exact eq ▸ h.2
      · exact h.1.widths i mem))
  have rest := (Scan.stable beginEntry (by decide +kernel) I).seq
    (chain.seq finish arg (holds _ (by decide +kernel) (by decide +kernel))) arg
    (holds _ (by decide +kernel) (by decide +kernel))
  have start := (coefficient bits update).seq rest arg (by
    intro L v h
    exact ⟨h.after (by cases update <;> decide +kernel),
      (key_coefficient_word_width update v).le.trans (h.widths _ (by decide +kernel))⟩)
  obtain ⟨g,c,run⟩ := start
  refine ⟨g,c,fun L M v h fit => ?_⟩
  obtain ⟨time,space⟩ := run L M v h fit
  refine ⟨?_,space⟩
  have ts (p q : Code) (z) : Time (.seq p q) z = Time p z+Time q (Out p z) := rfl
  have os (p q : Code) (z) : Out (.seq p q) z = Out q (Out p z) := rfl
  simpa only [seJBody,seJRest,beginEntry,finishEntry,ts,os,Nat.add_assoc] using time

private abbrev stepTail := Code.seq (.cp rA rAccL) <| .seq (.cp seSc seAcc) <|
  .seq (.drop rCs rTtab) (.drop rAinS rZ)

set_option maxHeartbeats 1600000 in
theorem layerStep (bits : ℕ) (update : Bool) : Scan (seStepK (coeff update)) (Operands bits) := by
  let I L v := Operands bits L v ∧ v (tR rCj2) ≤ 2^bits
  let entry := seJBody (coeff update)
  have pre : Scan seSlabPre (Operands bits) :=
    restrictScan initializeStep.scan (fun _ _ h => selectPorts (by decide +kernel) h.widths)
  have body : Scan entry I := restrictScan (slabEntry bits update) (fun _ _ h => h.1)
  have loop := body.rep rCj2 (lit (2^bits)) (fun _ _ h => h.2)
    (fun _ _ _ le h => ⟨h.1.down le,(le _).trans h.2⟩) (by
      intro L v h
      exact ⟨h.1.after (by cases update <;> decide +kernel),
        (XProg.lenBoundT_of_preserves _ _ (preserves_compile entry rCj2
          (by cases update <;> decide +kernel)) v).le.trans h.2⟩)
  have tail := Scan.stable stepTail (by decide +kernel) (fun _ _ => True)
  exact pre.seq (loop.seq tail arg (fun _ _ _ => trivial)) arg (fun L v h =>
    ⟨h.after (by decide +kernel),(register_width seSlabPre _ _ (by decide +kernel) v).le.trans h.rows⟩)

set_option maxHeartbeats 1600000 in
theorem updateLayers (bits : ℕ) :
    Scan (.rep rCst (seStepK cfA)) (fun L v => Operands bits L v ∧ v (tR rCst) ≤ L) := by
  let I L v := Operands bits L v ∧ v (tR rCst) ≤ L
  have body : Scan (seStepK cfA) I := restrictScan (layerStep bits true) (fun _ _ h => h.1)
  exact body.rep rCst arg (fun _ _ h => h.2)
    (fun _ _ _ le h => ⟨h.1.down le,(le _).trans h.2⟩) (fun _ v h =>
      ⟨h.1.after (by decide +kernel),(XProg.lenBoundT_of_preserves _ _
        (preserves_compile (seStepK cfA) rCst (by decide +kernel)) v).le.trans h.2⟩)

set_option maxHeartbeats 1000000 in
/-- One pair of majorants covers all layer counts. The unary layer counter
has width at most t after initialization, even on a nonempty incoming queue. -/
theorem evaluateLayers (bits : ℕ) : ∃ g c, ∀ t,
    Rule (seEvalC t) (fun L v => t ≤ L ∧ Operands bits L v) g c := by
  have suffix := (updateLayers bits).seq (layerStep bits false) arg (fun L v h =>
    h.1.after (by decide +kernel))
  obtain ⟨g,c,run⟩ := suffix
  let initTime := (((lit 24).mul arg).add (lit 1)).mul (((lit 2).mul arg).add (lit 5))
  refine ⟨arg.add g,initTime.add (c.comp ((lit 2).mul arg)),?_⟩
  intro t L M v hv fit
  let x := Out (natC rCst rBit1 t) v
  obtain ⟨time,space,counter⟩ := unary_offset_clock rCst rBit1 (by decide) (M+L) t
    (hv.1.trans (Nat.le_add_left ..)) v (fun i => (fit i).trans (Nat.le_add_right ..)) hv.2.unit
  have hx : Operands bits L x := hv.2.afterConst (fun r hr =>
    natC_writes _ _ _ _ (by intro eq; subst r; contradiction))
  obtain ⟨tail,out⟩ := run L (M+L) x ⟨hx,counter.trans hv.1⟩ space
  exact ⟨Nat.add_le_add (time.trans (Nat.mul_le_mul_right _ (Nat.add_le_add_right
    (Nat.mul_le_mul_left 24 (hv.1.trans (Nat.le_add_left ..))) _)))
    (tail.trans (c.mono (by change M+L+L ≤ 2*(M+L); omega))),
    fun i => (out i).trans_eq (Nat.add_assoc ..)⟩

end AdvancedEncryption.ExpLUT.LayerFamily.ReductionSetup.QueueClock
