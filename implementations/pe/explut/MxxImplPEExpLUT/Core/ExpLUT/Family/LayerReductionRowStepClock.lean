import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerReductionSlabClock
import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerReductionRowSetupClock

namespace AdvancedEncryption.ExpLUT.LayerFamily.ReductionSetup.QueueClock
open SigabaNeo SigabaNeo.Tape SigabaNeo.Tape.MVM AdvancedEncryption.ExpLUT.Prog Majorant
set_option maxRecDepth 8192

def Certificate.straight (p : Code) (free : (compile p).flat.LoopFree) : Certificate p := by
  let q := (compile p).flat
  refine ⟨[],lit q.pcount,(lit q.pcount).mul (((lit 2).mul (arg.add (lit q.pcount))).add (lit 5)),?_⟩
  intro L M v _ fit
  have t := (XProg.timeBoundT_le_flat (compile p) v).trans (Tape.Prog.timeBoundT_le_pcount _ free _ fit)
  refine ⟨t.trans (Nat.mul_le_mul_left _ (by change 2*(M+q.pcount)+5 ≤ 2*(M+L+q.pcount)+5; omega)),?_⟩
  rw [show Out p v = q.lenBoundT v from (XProg.lenBoundT_flat ..).symm]
  exact Tape.Prog.lenBoundT_le_pcount _ free _ fit

local syntax "row_cert" : tactic
macro_rules
  | `(tactic| row_cert) => `(tactic| first
    | with_reducible exact multiplyGadget
    | exact Certificate.stable _ (by decide +kernel)
    | exact Certificate.append _ _
    | exact Certificate.straight (.eqb _ _ _) (by repeat constructor)
    | (refine Certificate.seq ?_ ?_ ?_ <;> first | decide +kernel | row_cert)
    | (refine Certificate.rep _ ?_ ?_ <;> first | decide +kernel | row_cert))

private abbrev minusInput := Code.seq (.cp rX0 rZ) <| .seq (.mvR rX0 rRo0) <| .seq (.cp rX1 rZ) <|
  .seq (.mvR rX1 rRo1) (.op .sub rX0 rX0 rX1)
private abbrev minusStart := Code.seq (.cp rRo0 rxV) <| .seq (.cp rRo1 rxE) <| .seq (.clr rxV) (.cp rCi rT2K)

private theorem minusWidth (v : Widths) : Out xsubC v (tR rxV) ≤ v (tR rT2K)*v 37 := by
  let x := Out minusStart v
  let step := XProg.loopStepT (tR rCi) (compile xsBody)
  have inv (j : ℕ) : (step^[j] x) (tR rxV) ≤ j*v 37 ∧ (step^[j] x) 37 ≤ v 37 := by
    induction j with
    | zero =>
      refine ⟨?_,(register_width minusStart 37 37 (by decide +kernel) v).le⟩
      let y := Out (.cp rRo1 rxE) (Out (.cp rRo0 rxV) v)
      exact (register_width (.cp rCi rT2K) (tR rxV) (tR rxV) (by decide +kernel) (Out (.clr rxV) y)).le.trans
        (show 0 ≤ 0*v 37 from Nat.zero_le _)
    | succ j ih =>
      let u := step^[j] x
      let y := tailB (tR rCi) u
      let z := Out minusInput y
      have down := tailB_le (tR rCi) u
      have dest : z (tR rxV) ≤ j*v 37 :=
        (register_width minusInput _ _ (by decide +kernel) y).le.trans ((down _).trans ih.1)
      have word : z (tR rX0) ≤ v 37 :=
        (register_width minusInput (tR rX0) 37 (by decide +kernel) y).le.trans ((down 37).trans ih.2)
      have chunk := append_register_clock rxV rX0 z (M := supB z+supB z)
        (fun i => (le_supB _ i).trans (Nat.le_add_right ..)) (Nat.add_le_add (le_supB ..) (le_supB ..))
      rw [Function.iterate_succ_apply']
      exact ⟨chunk.2.2.trans ((Nat.add_le_add dest word).trans_eq (Nat.succ_mul ..).symm),
        (XProg.lenBoundT_of_preserves _ _ (compile_preserves_word xsBody) y).le.trans ((down _).trans ih.2)⟩
  have cnt : x (tR rCi) = v (tR rT2K) := register_width minusStart _ _ (by decide +kernel) v
  change (Finset.range (x (tR rCi)+1)).sup _ ≤ _
  exact Finset.sup_le fun i hi => (inv i).1.trans (Nat.mul_le_mul_right _ ((Nat.le_of_lt_succ (Finset.mem_range.mp hi)).trans_eq cnt))

private abbrev testTag := Code.seq (.cp rxCur rxT) <| .seq (.app rxCur rxTru) <|
  .seq (.app rxCur rxJ) (.eqb rxF rxCur rxTag)
private abbrev correction := Code.ifb rxF xsubC .nop

private def correct : Certificate correction :=
  Certificate.branch _ (by unfold xsubC xsBody; row_cert) (Certificate.stable _ (by decide +kernel))

private def emitRow : Certificate (.seq correction (.app rxQ rxV)) := by
  let deps := correct.ports ++ [tR rxV,tR rT2K,37]
  refine ⟨deps,?_⟩
  obtain ⟨g,c,run⟩ := correct.scan
  have start : Scan correction (Small deps) :=
    ⟨g,c,fun L M v h => run L M v (fun i hi => h i (List.mem_append_left _ hi))⟩
  apply start.seq (Scan.append rxQ rxV) (arg.add (arg.mul arg))
  intro L v h
  change max (Out xsubC v (tR rxV)) (v (tR rxV)) ≤ L+L*L
  exact max_le ((minusWidth v).trans ((Nat.mul_le_mul (h _ (by simp [deps])) (h _ (by simp [deps]))).trans (Nat.le_add_left ..)))
    ((h _ (by simp [deps])).trans (Nat.le_add_right ..))

private abbrev rowSuffix := Code.seq aStep (.app rxJ rxFal)
private abbrev regroup := Code.seq xLoadC <| .seq ginvMulC <| .seq xRowOutC <| .seq testTag <|
  .seq (.seq correction (.app rxQ rxV)) rowSuffix

set_option maxHeartbeats 1600000 in
private def rowStepGrouped : Certificate regroup := by
  let tailCert := Certificate.seq emitRow (show Certificate rowSuffix from by unfold rowSuffix; row_cert) (by decide +kernel)
  let tagCert := Certificate.seq (show Certificate testTag from by unfold testTag; row_cert) tailCert (by decide +kernel)
  let vector := Certificate.seq (show Certificate xRowOutC from by unfold xRowOutC; row_cert) tagCert (by decide +kernel)
  let product := Certificate.seq multiplyGadget vector (by decide +kernel)
  exact Certificate.seq (show Certificate xLoadC from by unfold xLoadC; row_cert) product (by decide +kernel)

/-- A simulated row step reads a bounded vector from its queue, multiplies it
by the gadget and emits one corrected vector. Its increment depends only on
the marked operands, even when the input and output queues are long. -/
def rowStep : Certificate xStepBody := by
  refine ⟨rowStepGrouped.ports,?_⟩
  obtain ⟨g,c,run⟩ := rowStepGrouped.scan
  refine ⟨g,c,fun L M v h fit => ?_⟩
  obtain ⟨time,space⟩ := run L M v h fit
  have seqTime (p q : Code) (v) : Time (.seq p q) v = Time p v + Time q (Out p v) := rfl
  have seqOut (p q : Code) (v) : Out (.seq p q) v = Out q (Out p v) := rfl
  exact ⟨by simpa only [regroup,xStepBody,xCorrC,testTag,correction,rowSuffix,seqTime,seqOut,Nat.add_assoc] using time,space⟩

end AdvancedEncryption.ExpLUT.LayerFamily.ReductionSetup.QueueClock
