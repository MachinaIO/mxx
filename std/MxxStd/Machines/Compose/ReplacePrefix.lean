import MxxStd.Machines.FromPolyTime
import MxxStd.Machines.Compose.LinCost
import CslibFrontier.Computability.Machines.Turing.MultiTape.Probabilistic.PrefixLocality
import CslibFrontier.Computability.Machines.Turing.MultiTape.Combinators.Id

/-! A clocked machine can change a fixed-width input header before invoking another machine.
The preprocessor copies only the suffix cells the callee can inspect. Its clock is independent
of the length of the caller's actual input. -/

namespace SigabaNeo.Prefix

open Turing MultiTapeTM

private abbrev State (w : List Bool) (skip : ℕ) := Fin (w.length + skip + 1)

private def next {w : List Bool} {skip : ℕ} (q : State w skip) : State w skip :=
  ⟨min (q.val+1) (w.length+skip), by omega⟩

private def tm (w : List Bool) (skip : ℕ) : MultiTapeTM 0 Bool (State w skip) :=
  ofTr 0 fun q sym _ =>
    if q.val < w.length then ⟨0, Fin.elim0, w[q.val]?, some (next q)⟩
    else if q.val < w.length + skip then ⟨1, Fin.elim0, none, some (next q)⟩
    else ⟨1, Fin.elim0, sym, some q⟩

private def cfg {w : List Bool} {skip : ℕ} (x : List Bool) (i : State w skip)
    (j : ℕ) (out : List Bool) : Cfg 0 Bool (State w skip) x :=
  ⟨some i, ⟨min (j+1) (x.length+1), by omega⟩, Fin.elim0, Fin.elim0, out⟩

private theorem symbol {w x : List Bool} {skip j : ℕ} (i : State w skip) (out : List Bool) :
    (cfg x i j out).inputSymbol = x[j]? := by
  by_cases h : j < x.length
  · rw [List.getElem?_eq_getElem h]
    exact inputSymbolInner j (by simp [cfg]; omega) h
  · rw [List.getElem?_eq_none (by omega)]
    apply inputSymbol_eq_none_of_boundary (Or.inr ?_)
    simp [cfg]; omega

private theorem rightPos {w x : List Bool} {skip j : ℕ} (i : State w skip) (out : List Bool) :
    moveInputPos (cfg x i j out).inputPos 1 = (cfg x i (j+1) out).inputPos := by
  apply Fin.ext
  simp [cfg, moveInputPos]
  split <;> simp <;> omega

private theorem emit {w x : List Bool} {skip : ℕ} (a : ℕ) (ha : a ≤ w.length) :
    (tm w skip).runFrom ((tm w skip).initCfg x) a =
      cfg x ⟨a, by omega⟩ 0 (w.take a) := by
  induction a with
  | zero => exact Cfg.ext_zero_tapes rfl rfl rfl
  | succ a ih =>
    rw [runFrom, Function.iterate_succ_apply', ← runFrom, ih (by omega), step_of_state rfl]
    simp only [tm, tr_ofTr, cfg, show a < w.length by omega, ite_true]
    apply Cfg.ext_zero_tapes
    · apply congrArg some
      apply Fin.ext
      simp [next]; omega
    · simp [Action.apply_inputPos, moveInputPos_zero]
    · simp only [Action.apply]
      rw [List.take_add_one]

private theorem skipHeader {w x : List Bool} {skip : ℕ} (a : ℕ) (ha : a ≤ skip) :
    (tm w skip).runFrom ((tm w skip).initCfg x) (w.length+a) =
      cfg x ⟨w.length+a, by omega⟩ a w := by
  induction a with
  | zero => simpa using (emit (x := x) (skip := skip) w.length le_rfl)
  | succ a ih =>
    conv_lhs => rw [Nat.add_succ]
    rw [runFrom, Function.iterate_succ_apply', ← runFrom, ih (by omega), step_of_state rfl]
    simp only [tm, tr_ofTr, show ¬ w.length+a < w.length by omega, ite_false,
      show w.length+a < w.length+skip by omega, ite_true]
    apply Cfg.ext_zero_tapes
    · apply congrArg some
      apply Fin.ext
      simp [next]; omega
    · exact rightPos _ _
    · simp [cfg, Action.apply]

private theorem copySuffix (w old xs : List Bool) (a : ℕ) :
    (tm w old.length).runFrom ((tm w old.length).initCfg (old++xs))
        (w.length+old.length+a) =
      cfg (old++xs) ⟨w.length+old.length, by omega⟩ (old.length+a) (w++xs.take a) := by
  induction a with
  | zero => simpa using skipHeader (x := old++xs) (w := w) old.length le_rfl
  | succ a ih =>
    conv_lhs => rw [Nat.add_succ]
    rw [runFrom, Function.iterate_succ_apply', ← runFrom, ih, step_of_state rfl,
      symbol, tm, tr_ofTr]
    simp only [show ¬ w.length+old.length < w.length by omega, ite_false, lt_self_iff_false]
    apply Cfg.ext_zero_tapes
    · rfl
    · exact rightPos _ _
    · simp [cfg, Action.apply, List.take_add_one, List.getElem?_append_right, List.append_assoc]

/-- Replace a known header, retaining at most `limit` suffix bits. -/
noncomputable def machine (w : List Bool) (skip limit : ℕ) : Machine :=
  Machine.ofTM (tm w skip) (w.length + skip + limit)

theorem run (w old xs : List Bool) (limit : ℕ) :
    (machine w old.length limit).run (old++xs) = PMF.pure (w++xs.take limit) := by
  rw [machine, Machine.run_ofTM, copySuffix]; rfl

theorem cost (w : List Bool) (skip limit : ℕ) :
    (machine w skip limit).cost = w.length + skip + limit +
      6 * (w.length + skip + 1) * Machine.entryBits 0 (w.length + skip + 1) 0 := by
  simp [machine, Machine.ofTM, Machine.cost, Machine.descLen, State]

end SigabaNeo.Prefix

namespace SigabaNeo.Machine

/-- Run the callee on a replacement header followed by the original payload. -/
noncomputable def replacePrefix (M : Machine) (w : List Bool) (dropCount : ℕ) : Machine :=
  (Prefix.machine w dropCount M.time).andThenLin M

theorem run_replacePrefix (M : Machine) (w old xs : List Bool) :
    (M.replacePrefix w old.length).run (old ++ xs) = M.run (w ++ xs) := by
  rw [replacePrefix, run_andThenLin, Prefix.run, PMF.pure_bind]
  apply congrArg Cslib.ProbComp.eval
  exact Turing.MultiTapeMachine.run_append_take M.machine _ _ _ _ _

theorem cost_replacePrefix_le (M : Machine) (w : List Bool) (dropCount : ℕ) :
    (M.replacePrefix w dropCount).cost ≤
      500000 * (Prefix.machine w dropCount M.time).cost * M.cost :=
  cost_andThenLin_le_mul _ _

private theorem seq_det {k : ℕ} {S Q : Type}
    (m : Turing.MultiTapePTM k Bool S (Fin 0)) (n : Turing.MultiTapePTM k Bool Q (Fin 0))
    (hm : ∀ q a w o, m.tr q a w o true = m.tr q a w o false)
    (hn : ∀ q a w o, n.tr q a w o true = n.tr q a w o false) :
    ∀ q a w o, (m.seq n).tr q a w o true = (m.seq n).tr q a w o false := by
  intro q a w o
  rcases q with q | q
  · exact congrArg (Turing.MultiTapeMachine.Sequential.leftAction n.initial) (hm q a w o)
  · exact congrArg Turing.MultiTapeMachine.Sequential.rightAction (hn q a w o)

theorem deterministic_replacePrefix {M : Machine} (h : M.Deterministic)
    (w : List Bool) (dropCount : ℕ) : (M.replacePrefix w dropCount).Deterministic := by
  let P := Prefix.machine w dropCount M.time
  have last : ∀ q a work o, (P.andThenB M).tr q a work o true =
      (P.andThenB M).tr q a work o false := by
    intro q a work o
    apply congrArg (Turing.MultiTapeMachine.Action.extendTapes _)
    apply congrArg (Turing.MultiTapeMachine.InputFromTape.instruction _ _)
    apply h
  have all := seq_det (P.andThenLinP M) _ (fun _ _ _ _ => rfl)
    (seq_det (P.andThenA M) _ (by
      rintro ⟨b,z⟩ a work o
      apply congrArg (Turing.MultiTapeMachine.Action.extendTapes _)
      simp only [Turing.MultiTapeMachine.withClock_tr]
      split_ifs <;> cases z <;> rfl)
      (seq_det (P.andThenR M) _ (fun _ _ _ _ => rfl) last))
  intro q a work o
  exact congrArg (Turing.MultiTapeMachine.Action.mapState (Fintype.equivFin _)) (all ((Fintype.equivFin _).symm q) a work o)

end SigabaNeo.Machine
