import MxxStd.Machines.Prog.Sample
import MxxStd.Machines.Prog.FrameIO
import MxxStd.Machines.Prog.LoadB
import MxxStd.Machines.Compose.GuardCost

namespace SigabaNeo.Tape.Prog

private def tag (L : ℕ) : Prog 3 :=
  .seq (leP L) (.ifBlank 1 (.prim (.clear 0)) (.prim (.cons 0 true)))

/-- Prefix an accepted input with a true bit. Oversized inputs produce the empty word. -/
noncomputable def boundedInput (L : ℕ) : Machine :=
  (XProg.prog (tag L)).toMachineB 0 0 L

theorem boundedInput_run (L : ℕ) (x : List Bool) :
    (boundedInput L).run x = PMF.pure (if x.length ≤ L then true :: x else []) := by
  have wf : (tag L).WF := ⟨wf_leP L,trivial,trivial⟩
  have cf : (tag L).CoinFree := by simpa [tag,CoinFree,coinFreeB] using coinFree_leP L
  rw [boundedInput,XProg.run_toMachineB (.prog (tag L)) wf,XProg.law_prog,law_eq_run_of_coinFree _ cf,
      PMF.pure_map,tag,run_seq,run_leP,run_ifBlank]
  by_cases h : x.length ≤ L
  · simp [List.take_of_length_le (show x.length ≤ L+1 by omega),inputStore,h,run_prim,Prim.apply]
  · simp [inputStore,h,run_prim,Prim.apply]

theorem boundedInput_time (L : ℕ) : (boundedInput L).time ≤ 100*(L+2)^2 := by
  let M := L+1
  let l := inputBound (0 : Fin 3) M
  have fit (i : Fin 3) : l i ≤ M := by simp [l,inputBound,Function.update_apply]; split <;> omega
  have h := ((ubp_leP L M).seq (ubp_ifBlank (i := 1) (ubp_prim (.clear (0 : Fin 3)) (M+1))
    (ubp_prim (.cons 0 true) (M+1)))) l fit
  change (2*M+2)+(tag L).timeBoundT l+(2*(tag L).lenBoundT l 0+2) ≤ _
  have time := h.1
  have space := h.2 0
  change (tag L).timeBoundT l ≤ _ at time
  change (tag L).lenBoundT l 0 ≤ _ at space
  simp only [leT,max_self,M] at *
  nlinarith

theorem boundedInput_states (L : ℕ) : (boundedInput L).states ≤ 400*(L+1) := by
  have sizeT (l : ℕ) : (tailsP (2 : Fin 3) l).size = 36*l+36 := by
    induction l with
    | zero => rfl
    | succ l ih =>
      change 36+(tailsP (2 : Fin 3) l).size = _
      rw [ih]; omega
  rw [boundedInput,XProg.states_toMachineB]
  change Fintype.card (tag L).State + _ + _ ≤ _
  rw [card_state]
  simp only [tag,leP,size,sizeT,Prim.pad]
  omega

end SigabaNeo.Tape.Prog
