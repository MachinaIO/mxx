import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerReductionRowStepClock

namespace AdvancedEncryption.ExpLUT.LayerFamily.ReductionSetup.QueueClock
open SigabaNeo SigabaNeo.Tape SigabaNeo.Tape.MVM AdvancedEncryption.ExpLUT.Prog Majorant
set_option maxRecDepth 8192

private abbrev steps (cnt : Fin 64) (p : Code) (v : Widths) (j : ℕ) :=
  (XProg.loopStepT (tR cnt) (compile p))^[j] v

private theorem iterate_width (cnt : Fin 64) (p : Code) (i : Fin 105)
    (keep : Certificate.source p i = some i) (v : Widths) (j : ℕ) :
    steps cnt p v j i ≤ v i := by
  induction j with
  | zero => exact le_rfl
  | succ j ih =>
    rw [steps,Function.iterate_succ_apply']
    exact (Certificate.source_le p _ _ keep _).trans ((tailB_le _ _ i).trans ih)

/-- A loop whose marked operands have a polynomial envelope throughout its
iterations adds at most one polynomial increment per iteration to the ambient tapes. -/
private def loopWithEnvelope (cnt : Fin 64) {p : Code} (a : Certificate p) (deps : List (Fin 105))
    (scale : Majorant) (count : tR cnt ∈ deps)
    (within : ∀ L v, Small deps L v → ∀ j ≤ v (tR cnt), Small a.ports (scale.eval L) (steps cnt p v j)) :
    Certificate (.rep cnt p) := by
  refine ⟨deps,?_⟩
  obtain ⟨g,c,work⟩ := a.scan
  let growth := arg.mul (g.comp scale)
  let cap := arg.add growth
  let one := (((lit 2).mul cap).add (lit 3)).add (c.comp (cap.add scale))
  refine ⟨growth,(arg.mul (one.add (lit 1))).add (lit 2),?_⟩
  intro L M v h fit
  have cntLe := h _ count
  have state (j) (hj : j ≤ v (tR cnt)) : Fits (steps cnt p v j) (M+j*g.eval (scale.eval L)) := by
    induction j with
    | zero => simpa [steps] using fit
    | succ j ih =>
      let u := steps cnt p v j
      let y := tailB (tR cnt) u
      have small : Small a.ports (scale.eval L) y := fun i hi =>
        (tailB_le _ u i).trans (within L v h j (by omega) i hi)
      rw [steps,Function.iterate_succ_apply']
      have bound := (work _ _ y small (fun i => (tailB_le _ u i).trans (ih (by omega) i))).2
      exact fun i => (bound i).trans_eq (by rw [Nat.succ_mul,Nat.add_assoc])
  have maxWidth : M+growth.eval L ≤ cap.eval (M+L) := Nat.add_le_add (Nat.le_add_right ..) (growth.mono (Nat.le_add_left ..))
  have fitAt j (hj : j ≤ v (tR cnt)) : Fits (steps cnt p v j) (M+growth.eval L) := fun i =>
    (state j hj i).trans (Nat.add_le_add_left (Nat.mul_le_mul_right _ (hj.trans cntLe)) _)
  refine ⟨?_,Tape.iterSupT_le (g := XProg.loopStepT (tR cnt) (compile p)) fitAt⟩
  apply (XProg.timeBoundT_loop_le (tR cnt) (compile p) v (R := one.eval (M+L)) _).trans
    (Nat.add_le_add_right (Nat.mul_le_mul_right _ (cntLe.trans (Nat.le_add_left ..))) _)
  intro j hj
  let u := steps cnt p v j
  have ub i := (fitAt j hj.le i).trans maxWidth
  have time := (work (scale.eval L) _ (tailB (tR cnt) u)
    (fun i hi => (tailB_le _ u i).trans (within L v h j hj.le i hi))
    (fun i => (tailB_le _ u i).trans (ub i))).1
  exact Nat.add_le_add (Nat.add_le_add_right (Nat.mul_le_mul_left 2 (Tape.Prog.supB_le_of ub)) _)
    (time.trans (c.mono (Nat.add_le_add_left (scale.mono (Nat.le_add_left ..)) _)))

private abbrev stepPrefix := Code.seq xLoadC <| .seq ginvMulC <| .seq xRowOutC <|
  .seq xCorrC <| .seq (.app rxQ rxV) aStep

private theorem incrementJ (v : Widths) :
    Out xStepBody v (tR rxJ) ≤ v (tR rxJ)+v (tR rxFal) := by
  let u := Out stepPrefix v
  have keep (r : Fin 64) (h : stepPrefix.writes r = false) : u (tR r) = v (tR r) :=
    XProg.lenBoundT_of_preserves _ _ (preserves_compile _ _ h) v
  exact (append_register_clock rxJ rxFal u (M := supB u+supB u)
    (fun i => (le_supB _ i).trans (Nat.le_add_right ..)) (Nat.add_le_add (le_supB ..) (le_supB ..))).2.2.trans_eq
    (congrArg₂ Nat.add (keep _ (by decide +kernel)) (keep _ (by decide +kernel)))

set_option maxHeartbeats 1600000 in
def vectorSteps : Certificate (.rep rxPc xStepBody) := by
  let deps := tR rxPc :: tR rxFal :: rowStep.ports
  apply loopWithEnvelope _ rowStep deps (arg.add (arg.mul arg)) (List.mem_cons_self ..)
  intro L v h j hj i hi
  by_cases dest : i = tR rxJ
  · subst i
    have length (k) : steps rxPc xStepBody v k (tR rxJ) ≤ v (tR rxJ)+k*v (tR rxFal) := by
      induction k with
      | zero => simp [steps]
      | succ k ih =>
        let u := steps rxPc xStepBody v k
        rw [steps,Function.iterate_succ_apply']
        exact (incrementJ _).trans ((Nat.add_le_add ((tailB_le _ u _).trans ih)
          ((tailB_le _ u _).trans (iterate_width _ _ _ (by decide +kernel) v k))).trans_eq
          (by rw [Nat.succ_mul,Nat.add_assoc]))
    exact (length j).trans (Nat.add_le_add (h _ (List.mem_cons_of_mem _ (List.mem_cons_of_mem _ hi)))
      (Nat.mul_le_mul (hj.trans (h _ (List.mem_cons_self ..))) (h _ (by simp [deps]))))
  · have stable : rowStep.ports.all (fun i => i == tR rxJ || Certificate.source xStepBody i == some i) = true := by decide +kernel
    obtain e | k := Bool.or_eq_true_iff.mp ((List.all_eq_true.mp stable) i hi)
    · exact (dest (beq_iff_eq.mp e)).elim
    · exact (iterate_width _ _ _ (beq_iff_eq.mp k) v j).trans ((h _ (List.mem_cons_of_mem _ (List.mem_cons_of_mem _ hi))).trans (Nat.le_add_right ..))

end AdvancedEncryption.ExpLUT.LayerFamily.ReductionSetup.QueueClock
