import MxxStd.Machines.ExecutionWords
import MxxStd.Machines.Prog.Sample
import CslibFrontier.Computability.Machines.Turing.MultiTape.Probabilistic.CoinTape
import CslibFrontier.Probability.PMF.Bind

/-!
# Checking a length in the receiving program

An oversized word can time out during loading or validation. If a complete run
would emit nothing, every shorter run also emits nothing. This lets the program
check a length on a single scratch tape, with no separate machine to simulate
and no second copy of the payload to transmit.
-/

namespace SigabaNeo.Tape
open Cslib Cslib.Probability Turing MultiTapeMachine MultiTapePTM
variable {k : ℕ} {S : Type} {x : List Bool}

private theorem output_nil (m : MultiTapePTM k Bool S) (coins : List Bool)
    (cfg : Config k Bool S Empty x)
    (h : (m.runClosedConfigFromCoins coins cfg).tapes.output = []) : cfg.tapes.output = [] := by
  induction coins generalizing cfg with
  | nil => exact h
  | cons b bs ih =>
    have hs := ih ((m.withCoin b).step cfg) h
    unfold MultiTapeMachine.step at hs
    cases hq : cfg.tapes.state with
    | none => simpa [hq] using hs
    | some q =>
      simp only [hq] at hs
      split at hs
      · simp only [Config.step, Turing.Action.apply_output, List.append_eq_nil_iff] at hs
        exact hs.1
      · contradiction

/-- Empty output is preserved by cutting a closed run short. -/
theorem reject_at_shorter_clock (m : MultiTapePTM k Bool S) {n N : ℕ}
    (le : n ≤ N) (h : ProbComp.eval (m.runClosed N x) = PMF.pure []) :
    ProbComp.eval (m.runClosed n x) = PMF.pure [] := by
  rw [eval_runClosed_eq_map_coins, PMF.map]
  refine Eq.trans ?_ (PMF.bind_const (BitString.uniformList n) (PMF.pure []))
  refine PMF.bind_congr_on_support _ _ _ fun coins hc => ?_
  have len := BitString.length_of_mem_support_uniformList hc
  have hl : (coins ++ List.replicate (N-n) false).length = N := by simp; omega
  have hp := runClosedCoins_mem_support m (coins ++ List.replicate (N-n) false) x
  rw [hl, h, PMF.mem_support_pure_iff, runClosedCoins,
    runClosedConfigFromCoins, List.foldl_append] at hp
  exact congrArg PMF.pure (output_nil m (List.replicate (N-n) false)
    (m.runClosedConfigFromCoins coins (m.initialConfig x)) hp)

namespace XProg
open Prog

theorem full_toMachineT (p : XProg k) (i o : Fin k) (n : ℕ) :
    Trace.FullClock (p.toMachineT i o n) :=
  Trace.full_machineC p i o _

/-- Use a program's law on raw inputs of arbitrary length, provided that
oversized inputs are rejected without emitting any bits. -/
theorem run_reject (p : XProg k) (hp : p.WF) (i o : Fin k) (n : ℕ) (x : List Bool)
    (reject : n < x.length → (p.law (inputStore i x)).map (fun s => s o) = PMF.pure []) :
    (p.toMachineT i o n).run x = (p.law (inputStore i x)).map (fun s => s o) := by
  by_cases h : x.length ≤ n
  · exact run_toMachineT p hp i o n x h
  have hr := reject (by omega)
  let N := x.length + totalTimeT p i o n
  have hN : totalTimeT p i o n ≤ totalTimeT p i o N := by
    unfold totalTimeT; unfold N totalTimeT; omega
  have he := (run_toMachineT p hp i o N x (Nat.le_add_right ..)).trans hr
  rw [hr, toMachineT, Machine.run_ofPTM]
  rw [toMachineT, Machine.run_ofPTM] at he
  exact reject_at_shorter_clock _ hN he

namespace LengthGuard
def port : Fin k ↪ Fin (k+1) := ⟨Fin.castSucc, Fin.castSucc_injective k⟩

private theorem apart (i : Fin k) : port i ≠ Fin.last k :=
  Fin.castSucc_ne_last i

def check (i : Fin k) (n : ℕ) : Prog (k+1) :=
  .seq (.prim (.copy (Fin.last k) (port i))) (tailsP (Fin.last k) n)

def program (p : XProg k) (i o : Fin k) (n : ℕ) : XProg (k+1) :=
  .seq (.prog (check i n))
    (.ifBlank (Fin.last k) (.frame port p) (.prog (.prim (.clear (port o)))))

private theorem kept (i j : Fin k) (n : ℕ) : (check i n).Preserves (port j) := by
  refine ⟨by simp [Prog.Preserves, Prim.writes, apart],?_⟩
  induction n with
  | zero => simp [tailsP, Prog.Preserves, Prim.writes, apart]
  | succ n ih => exact ⟨by simp [Prog.Preserves, Prim.writes, apart],ih⟩

private theorem read_port {α : Type} (i : Fin k) (a b : α) :
    (fun j => Function.update (fun _ => a) (port i) b (port j)) =
      Function.update (fun _ => a) i b := by
  funext j
  simp [Function.update_apply]

theorem law (p : XProg k) (i o : Fin k) (n : ℕ) (x : List Bool) :
    ((program p i o n).law (inputStore (port i) x)).map (fun s => s (port o)) =
      if x.length ≤ n then (p.law (inputStore i x)).map (fun s => s o) else PMF.pure [] := by
  let s := (check i n).run (inputStore (port i) x)
  have cf : (check i n).CoinFree := by
    simpa [check,Prog.CoinFree,Prog.coinFreeB] using coinFree_tailsP (Fin.last k) n
  have tail : s (Fin.last k) = x.drop n := by
    simp [s,check,run_seq,run_tailsP,run_prim,Prim.apply,inputStore]
  have data : (fun j => s (port j)) = inputStore i x := by
    simpa [s,check,run_seq,run_tailsP,run_prim,Prim.apply,apart,inputStore] using read_port i [] x
  rw [program,law_seq,law_prog,law_eq_run_of_coinFree _ cf,PMF.pure_bind]
  have branch (a b : XProg (k+1)) :
      (ifBlank (Fin.last k) a b).law s =
        if s (Fin.last k) = [] then a.law s else b.law s := by
    unfold XProg.law; rw [denote]; split <;> rfl
  rw [branch, tail]
  simp only [List.drop_eq_nil_iff]
  split
  · rw [law_frame,data,PMF.map_comp]
    simp only [Function.comp_def,embedF_apply_self]
  · simp [law_prim, Prim.apply]

theorem lengths (i : Fin k) (n : ℕ) :
    (fun j => (check i n).lenBoundT (inputBound (port i) n) (port j)) = inputBound i n := by
  simp only [Prog.lenBoundT_of_preserves _ _ (kept i _ n)]
  exact read_port i 0 n

end LengthGuard

open LengthGuard

/-- Check length and dispatch within a single framed tape machine. -/
noncomputable def toMachineGuarded (p : XProg k) (i o : Fin k) (n : ℕ) : Machine :=
  (program p i o n).toMachineT (port i) (port o) n

theorem run_toMachineGuarded (p : XProg k) (hp : p.WF) (i o : Fin k) (n : ℕ) (x : List Bool) :
    (p.toMachineGuarded i o n).run x =
      if x.length ≤ n then (p.toMachineT i o n).run x else PMF.pure [] := by
  have wf : (program p i o n).WF := ⟨⟨trivial,wf_tailsP ..⟩,hp,trivial⟩
  rw [toMachineGuarded,run_reject _ wf _ _ _ x (by
      intro hx; rw [LengthGuard.law,ite_eq_right (by omega)]),LengthGuard.law]
  split
  · rw [run_toMachineT _ hp _ _ _ _ (by assumption)]
  · rfl

theorem states_toMachineGuarded (p : XProg k) (i o : Fin k) (n : ℕ) :
    (p.toMachineGuarded i o n).states = (p.toMachineT i o n).states + 36*n + 109 := by
  have tails (m : ℕ) : (tailsP (Fin.last k) m).size = 36*m + 36 := by
    induction m with
    | zero => rfl
    | succ m ih =>
      change 36 + (tailsP (Fin.last k) m).size = _
      rw [ih]; omega
  rw [toMachineGuarded,states_toMachineT,states_toMachineT,card_state,card_state]
  change 36 + (tailsP (Fin.last k) n).size + (p.size + 36 + 1) + 4 = _
  rw [tails]; omega

theorem time_toMachineGuarded (p : XProg k) (i o : Fin k) (n : ℕ) :
    (p.toMachineT i o n).time ≤ (p.toMachineGuarded i o n).time ∧
    (p.toMachineGuarded i o n).time ≤ (p.toMachineT i o n).time + 20*(n+2)^2 := by
  let l := inputBound (port i) n
  let v := (check i n).lenBoundT l
  let a := inputBound i n
  let reject := Prog.prim (.clear (port o))
  have fit (j : Fin (k+1)) : l j ≤ n := by simp [l,inputBound,Function.update_apply]; split <;> omega
  have hh := ((ubp_prim0 (.copy (Fin.last k) (port i)) rfl n).seq
    (ubp_tailsP (Fin.last k) n n)) l fit
  have ht : (check i n).timeBoundT l ≤ (2*(n+1)+3) + (n+1)*(2*(n+1)+3) := hh.1
  have hr : reject.timeBoundT v ≤ 2*(n+1)+3 :=
    ((ubp_prim0 (.clear (port o)) rfl n) v hh.2).1
  have hv : (fun j => v (port j)) = a := lengths i n
  have out : (program p i o n).lenBoundT l (port o) = p.lenBoundT a o := by
    change max (embedF port v (p.lenBoundT (fun j => v (port j))) (port o))
      (Function.update v (port o) 0 (port o)) = _
    rw [embedF_apply_self,hv,Function.update_self,Nat.max_zero]
  let total := (2*n+2) + ((check i n).timeBoundT l +
      (max (p.timeBoundT (fun j => v (port j))) (reject.timeBoundT v) + 1)) +
      (2*(program p i o n).lenBoundT l (port o)+2)
  let base := (2*n+2) + p.timeBoundT a + (2*p.lenBoundT a o+2)
  change base ≤ total ∧ total ≤ base + 20*(n+2)^2
  dsimp only [total,base]
  rw [out,hv]
  have bound : (check i n).timeBoundT l + reject.timeBoundT v + 1 ≤ 20*(n+2)^2 := by
    nlinarith
  omega

end XProg
end SigabaNeo.Tape
