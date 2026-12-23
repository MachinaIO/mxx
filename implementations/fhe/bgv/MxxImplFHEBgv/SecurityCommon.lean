import LatticeIR.ReductionUtil
import SigabaNeoStd.Machines.ClockDegree
import SigabaNeoStd.Machines.Prog.FramedKit

/-!
# Shared Reduction Combinators for BGV IND-CPA Security (`MxxImplFHEBgv.SecurityCommon`)

Provides four tiny, self-contained Turing-machine building blocks:
1. **`prependWordMachine w maxIn`**: prepends a fixed bitstring `w` (e.g. `frame (encUnary κ)`)
   to an input `x` of length `≤ maxIn` in `w.length + maxIn + 1` steps with `0` work tapes.
2. **`idleRoutine m`**: 1-state no-op `Routine (m + 3)` answering `[]` and preserving state.
3. **`guardQueryLen qMax tm T`**: wraps any deterministic `(m + 3)`-tape handler `tm` so that
   queries with `q.length > qMax` are rejected in `≤ 2 * qMax + 2` steps (returning `[]` and
   preserving `st`), making the inlined oracle step time completely independent of the
   adversary's query length (even for exponential-time adversaries).
4. **`outputMachine_leadingDegree`**: `LeadingDegree (fun n => (outputMachine n).cost) 3`.
-/

namespace MxxImplFHEBgv

open LatticeIR SigabaNeo SigabaNeo.Inline Cslib Turing MultiTapeMachine MultiTapeTM
open scoped LeadingDegree

/-! ## 1. `prependWordMachine` -/

/-- 0-work-tape deterministic TM that outputs `w ++ x` on any input `x`. -/
def prependWordTM (w : List Bool) : MultiTapeTM 0 Bool (Fin (w.length + 1)) :=
  MultiTapeTM.ofTr ⟨0, Nat.zero_lt_succ _⟩ fun q inp _ =>
    if h : q.val < w.length then
      ⟨0, Fin.elim0, some (w[q.val]'h), some ⟨q.val + 1, by omega⟩⟩
    else
      match inp with
      | some b => ⟨1, Fin.elim0, some b, some q⟩
      | none   => ⟨0, Fin.elim0, none, none⟩

private lemma prependWordTM_emit_prefix (w x : List Bool) (i : ℕ) (hi : i ≤ w.length)
    (out : List Bool) :
    (prependWordTM w).runFrom
      (⟨some ⟨i, by omega⟩, 1, Fin.elim0, Fin.elim0, out⟩ : Cfg 0 Bool (Fin (w.length + 1)) x)
      (w.length - i) =
    ⟨some ⟨w.length, Nat.lt_succ_self _⟩, 1, Fin.elim0, Fin.elim0, out ++ w.drop i⟩ := by
  induction hrem : w.length - i generalizing i out with
  | zero =>
    have heq : i = w.length := by omega
    subst heq
    simp [MultiTapeTM.runFrom]
  | succ k ih =>
    have hlt : i < w.length := by omega
    have hstep1 : k + 1 = 1 + k := by omega
    rw [hstep1, MultiTapeTM.runFrom_add]
    have h1 : (prependWordTM w).runFrom
        (⟨some ⟨i, by omega⟩, 1, Fin.elim0, Fin.elim0, out⟩ : Cfg 0 Bool (Fin (w.length + 1)) x) 1 =
        ⟨some ⟨i + 1, by omega⟩, 1, Fin.elim0, Fin.elim0, out ++ [w[i]'hlt]⟩ := by
      simp only [MultiTapeTM.runFrom, Function.iterate_one]
      rw [MultiTapeTM.step_of_state rfl]
      simp only [prependWordTM, MultiTapeTM.tr_ofTr,
        hlt, ↓reduceDIte, Turing.Action.apply, moveInputPos_zero, Option.toList_some]
      refine Cfg.ext rfl rfl (funext fun j => j.elim0) (funext fun j => j.elim0) rfl
    rw [h1, ih (i + 1) (by omega) (out ++ [w[i]'hlt]) (by omega)]
    refine Cfg.ext rfl rfl rfl rfl ?_
    rw [List.append_assoc, List.cons_append, List.nil_append, List.getElem_cons_drop]

private lemma prependWordTM_copy_input (w x : List Bool) (i : ℕ) (hi : i ≤ x.length)
    (out : List Bool) :
    (prependWordTM w).runFrom
      (⟨some ⟨w.length, Nat.lt_succ_self _⟩, ⟨i + 1, by omega⟩, Fin.elim0, Fin.elim0, out⟩ :
        Cfg 0 Bool (Fin (w.length + 1)) x)
      (x.length - i + 1) =
    ⟨none, ⟨x.length + 1, by omega⟩, Fin.elim0, Fin.elim0, out ++ x.drop i⟩ := by
  induction hrem : x.length - i generalizing i out with
  | zero =>
    have heq : i = x.length := by omega
    subst heq
    have hinp : (⟨some ⟨w.length, Nat.lt_succ_self _⟩, ⟨x.length + 1, by omega⟩,
        Fin.elim0, Fin.elim0, out⟩ : Cfg 0 Bool (Fin (w.length + 1)) x).inputSymbol = none := by
      simp [Cfg.inputSymbol]
    simp only [Nat.zero_add, MultiTapeTM.runFrom, Function.iterate_one, List.append_nil, List.drop_length]
    rw [MultiTapeTM.step_of_state rfl]
    simp only [prependWordTM, MultiTapeTM.tr_ofTr, lt_irrefl, ↓reduceDIte, hinp, Turing.Action.apply,
      moveInputPos_zero, Option.toList_none, List.append_nil]
    exact Cfg.ext rfl rfl (funext fun j => j.elim0) (funext fun j => j.elim0) rfl
  | succ k ih =>
    have hlt : i < x.length := by omega
    have hstep1 : k + 1 + 1 = 1 + (k + 1) := by omega
    rw [hstep1, MultiTapeTM.runFrom_add]
    have hinp : (⟨some ⟨w.length, Nat.lt_succ_self _⟩, ⟨i + 1, by omega⟩,
        Fin.elim0, Fin.elim0, out⟩ : Cfg 0 Bool (Fin (w.length + 1)) x).inputSymbol =
        some (x[i]'hlt) := by
      simp only [Cfg.inputSymbol, Fin.ext_iff, Fin.val_zero, Nat.add_eq_zero_iff, one_ne_zero,
        and_false, ↓reduceDIte, Nat.add_right_cancel_iff, show i ≠ x.length by omega,
        Nat.add_sub_cancel]
    have hpos : moveInputPos (⟨i + 1, by omega⟩ : Fin (x.length + 2)) 1 =
        ⟨i + 2, by omega⟩ := by
      unfold moveInputPos
      have h1 : ((1 : SignType) : ℤ) = 1 := rfl
      have h2 : (((i + 1 : ℕ) : ℤ) + (1 : ℤ)).toNat = i + 2 := by omega
      ext
      dsimp only
      rw [h1, h2, dite_eq_left (show i + 2 < x.length + 2 by omega)]
    have h1 : (prependWordTM w).runFrom
        (⟨some ⟨w.length, Nat.lt_succ_self _⟩, ⟨i + 1, by omega⟩, Fin.elim0, Fin.elim0, out⟩ :
          Cfg 0 Bool (Fin (w.length + 1)) x) 1 =
        ⟨some ⟨w.length, Nat.lt_succ_self _⟩, ⟨i + 2, by omega⟩,
          Fin.elim0, Fin.elim0, out ++ [x[i]'hlt]⟩ := by
      simp only [MultiTapeTM.runFrom, Function.iterate_one]
      rw [MultiTapeTM.step_of_state rfl]
      simp only [prependWordTM, MultiTapeTM.tr_ofTr,
        lt_irrefl, ↓reduceDIte, hinp, Turing.Action.apply, Option.toList_some]
      refine Cfg.ext rfl hpos (funext fun j => j.elim0) (funext fun j => j.elim0) rfl
    rw [h1, ih (i + 1) (by omega) (out ++ [x[i]'hlt]) (by omega)]
    refine Cfg.ext rfl rfl rfl rfl ?_
    rw [List.append_assoc, List.cons_append, List.nil_append, List.getElem_cons_drop]

private lemma runFrom_of_state_none {k : ℕ} {S : Type} {input : List Bool}
    (tm : MultiTapeTM k Bool S) (c : Cfg k Bool S input) (h : c.state = none) (n : ℕ) :
    tm.runFrom c n = c := by
  have h1 := MultiTapeTM.runFrom_eq_of_halt tm c (Nat.zero_le n) (by simpa [MultiTapeTM.runFrom] using h)
  simpa [MultiTapeTM.runFrom] using h1

/-- Machine prepending fixed word `w` to any input `x` with `x.length ≤ maxIn`. -/
noncomputable def prependWordMachine (w : List Bool) (maxIn : ℕ) : Machine 0 :=
  Machine.ofPTMOps (MultiTapePTM.ofDeterministic (prependWordTM w)) (w.length + maxIn + 1)

theorem run_prependWordMachine (w x : List Bool) {maxIn : ℕ} (hx : x.length ≤ maxIn) :
    (prependWordMachine w maxIn).run x = PMF.pure (w ++ x) := by
  have h1 : (prependWordTM w).runFrom (Cfg.init (prependWordTM w).q₀ x) (w.length + (x.length + 1)) =
      ⟨none, ⟨x.length + 1, by omega⟩, Fin.elim0, Fin.elim0, w ++ x⟩ := by
    rw [MultiTapeTM.runFrom_add]
    have hinit : Cfg.init (prependWordTM w).q₀ x =
        ⟨some ⟨0, Nat.zero_lt_succ _⟩, 1, Fin.elim0, Fin.elim0, []⟩ := by
      refine Cfg.ext rfl rfl (funext fun j => j.elim0) (funext fun j => j.elim0) rfl
    rw [hinit]
    have hp := prependWordTM_emit_prefix w x 0 (Nat.zero_le _) []
    simp only [Nat.sub_zero, List.nil_append, List.drop_zero] at hp
    rw [hp]
    have hpos1 : (1 : Fin (x.length + 2)) = ⟨0 + 1, by omega⟩ := by
      ext; simp
    rw [hpos1]
    have hc := prependWordTM_copy_input w x 0 (Nat.zero_le _) w
    simpa only [Nat.sub_zero, List.drop_zero] using hc
  have hrun : (prependWordTM w).runFrom (Cfg.init (prependWordTM w).q₀ x) (w.length + maxIn + 1) =
      ⟨none, ⟨x.length + 1, by omega⟩, Fin.elim0, Fin.elim0, w ++ x⟩ := by
    have hsplit : w.length + maxIn + 1 = (w.length + (x.length + 1)) + (maxIn - x.length) := by omega
    rw [hsplit, MultiTapeTM.runFrom_add, h1, runFrom_of_state_none _ _ rfl _]
  have hrun_cfg : ProbOracleComp.runWith (fun e : Fin 0 × List Bool => e.1.elim0)
      ((MultiTapePTM.ofDeterministic (prependWordTM w)).runOracleConfigFrom
        (w.length + maxIn + 1)
        ((MultiTapePTM.ofDeterministic (prependWordTM w)).initialConfig x)) () =
      PMF.pure (⟨⟨none, ⟨x.length + 1, by omega⟩, Fin.elim0, Fin.elim0, w ++ x⟩, fun o => o.elim0⟩, ()) := by
    unfold ProbOracleComp.runWith OracleComp.runWith MultiTapePTM.runOracleConfigFrom
    have hstep := MultiTapePTM.run_interpret_runConfigFrom_ofDeterministic (Oracle := Fin 0)
      (prependWordTM w)
      (ProbOracleComp.sample (ProbComp.uniform Bool))
      (fun (o : Fin 0) (w' : List Bool) =>
        (ProbOracleComp.query (o, w') :
          ProbOracleComp (fun _ : Fin 0 × List Bool => List Bool) (List Bool)))
      (OracleComp.sumHandler (fun n => StateT.lift (ProbComp.unifOracle n))
        (fun e : Fin 0 × List Bool => e.1.elim0))
      (Probability.PMF.uniformOfFintype Bool)
      (fun st => by
        change ProbOracleComp.runWith (fun e : Fin 0 × List Bool => e.1.elim0)
          (ProbOracleComp.sample (ProbComp.uniform Bool)) st = _
        rw [ProbOracleComp.runWith_sample, ProbComp.eval_uniform])
      (w.length + maxIn + 1) ((MultiTapePTM.ofDeterministic (prependWordTM w)).initialConfig x) ()
    have ht : ((MultiTapePTM.ofDeterministic (Oracle := Fin 0) (prependWordTM w)).initialConfig x).tapes =
        Cfg.init (prependWordTM w).q₀ x := rfl
    rw [ht, hrun] at hstep
    exact hstep.trans (congrArg PMF.pure (Prod.ext (Config.ext rfl (funext fun o => o.elim0)) rfl))
  rw [Machine.run_eq_runWith _ (fun e : Fin 0 × List Bool => e.1.elim0) x (),
    prependWordMachine, Machine.runWith_ofPTMOps,
    MultiTapePTM.runOracle_eq_map, ProbOracleComp.runWith_map, PMF.map_comp, hrun_cfg, PMF.pure_map]
  rfl

theorem cost_prependWordMachine_le (w : List Bool) (maxIn : ℕ) :
    (prependWordMachine w maxIn).cost ≤
      6 * (w.length + 1) * (4 + Nat.size (w.length + 1)) + (w.length + maxIn + 1) := by
  unfold Machine.cost Machine.descLen Machine.entryBits
  have ht : (prependWordMachine w maxIn).tapes = 0 := rfl
  have hs : (prependWordMachine w maxIn).states = w.length + 1 := by
    simp only [prependWordMachine, Machine.states_ofPTMOps, Fintype.card_fin]
  have htm : (prependWordMachine w maxIn).time = w.length + maxIn + 1 := rfl
  rw [ht, hs, htm]
  simp only [pow_zero, Nat.mul_one, Nat.mul_zero, Nat.add_zero, Nat.size_zero]
  omega

/-! ## 2. `idleRoutine` -/

/-- 1-state no-op deterministic routine: halts in 1 step preserving all tapes and head positions. -/
def idleTM (k : ℕ) : MultiTapeTM k Bool Unit :=
  MultiTapeTM.ofTr () fun _ _ _ => ⟨0, fun _ => (none, 0), none, none⟩

noncomputable def idleRoutine (m : ℕ) : Routine (m + 3) :=
  routineOfDetTM (idleTM (m + 3)) 1

private theorem routineOfDetTM_law {k : ℕ} {S : Type} [Fintype S] [DecidableEq S]
    (tm : MultiTapeTM k Bool S) (T : ℕ) (ws : Fin k → List Bool) :
    (routineOfDetTM tm T).law (routineOfDetTM tm T).time ((routineOfDetTM tm T).startCfg ws) =
      PMF.pure (⟨tm.runFrom (wordsCfg [] (some tm.q₀) ws []) T, fun o => o.elim⟩, ()) := by
  unfold Routine.law routineOfDetTM Routine.startCfg ProbOracleComp.runWith OracleComp.runWith
    MultiTapePTM.runOracleConfigFrom
  have hstep := MultiTapePTM.run_interpret_runConfigFrom_ofDeterministic (Oracle := Empty) tm
    (ProbOracleComp.sample (ProbComp.uniform Bool))
    (fun (o : Empty) (w : List Bool) =>
      (ProbOracleComp.query (o, w) :
        ProbOracleComp (fun _ : Empty × List Bool => List Bool) (List Bool)))
    (OracleComp.sumHandler (fun n => StateT.lift (ProbComp.unifOracle n))
      (fun e : Empty × List Bool => e.1.elim))
    (Probability.PMF.uniformOfFintype Bool)
    (fun st => by
      change ProbOracleComp.runWith (fun e : Empty × List Bool => e.1.elim)
        (ProbOracleComp.sample (ProbComp.uniform Bool)) st = _
      rw [ProbOracleComp.runWith_sample, ProbComp.eval_uniform])
    T ((routineOfDetTM tm T).startCfg ws) ()
  exact hstep.trans (congrArg PMF.pure (Prod.ext (Config.ext rfl (funext fun o => o.elim)) rfl))

theorem idleRoutine_runs (m : ℕ) (ws : Fin (m + 3) → List Bool) :
    (idleRoutine m).Runs ws (PMF.pure ws) := by
  have hrun : (idleTM (m + 3)).runFrom (wordsCfg [] (some (idleTM (m + 3)).q₀) ws []) 1 =
      wordsCfg [] none ws [] := by
    simp only [MultiTapeTM.runFrom, Function.iterate_one]
    rw [MultiTapeTM.step_of_state rfl]
    simp only [idleTM, MultiTapeTM.tr_ofTr, wordsCfg, Turing.Action.apply,
      moveInputPos_zero, Option.toList_none, List.append_nil]
    refine Cfg.ext rfl rfl (funext fun _ => rfl) (funext fun _ => by simp) rfl
  rw [Routine.Runs, idleRoutine, routineOfDetTM_law, hrun]
  refine ⟨fun f hf => ?_, ?_⟩
  · rw [PMF.mem_support_pure_iff] at hf; subst hf; exact ⟨rfl, fun _ => rfl⟩
  · simp [PMF.pure_map, wordsCfg]

/-! ## 3. `guardQueryLen` -/

/-- States for `guardQueryLenTM`: scan tape 0 up to `qMax` cells, rewind, and either
delegate to `tm` (if `q.length ≤ qMax`) or halt unchanged (if `q.length > qMax`). -/
inductive GuardState (qMax : ℕ) (S : Type) where
  | scan (i : Fin (qMax + 1))
  | rewOk (i : Fin (qMax + 1))
  | rewRej (i : Fin (qMax + 1))
  | run (s : S)
  deriving DecidableEq

instance (qMax : ℕ) (S : Type) [Fintype S] : Fintype (GuardState qMax S) :=
  Fintype.ofEquiv (Fin (qMax + 1) ⊕ Fin (qMax + 1) ⊕ Fin (qMax + 1) ⊕ S)
    { toFun
        | .inl i => .scan i
        | .inr (.inl i) => .rewOk i
        | .inr (.inr (.inl i)) => .rewRej i
        | .inr (.inr (.inr s)) => .run s
      invFun
        | .scan i => .inl i
        | .rewOk i => .inr (.inl i)
        | .rewRej i => .inr (.inr (.inl i))
        | .run s => .inr (.inr (.inr s))
      left_inv := fun x => by rcases x with _ | (_ | (_ | _)) <;> rfl
      right_inv := fun x => by cases x <;> rfl }

theorem card_guardState (qMax : ℕ) (S : Type) [Fintype S] :
    Fintype.card (GuardState qMax S) = 3 * (qMax + 1) + Fintype.card S := by
  let e : GuardState qMax S ≃ Fin (qMax + 1) ⊕ Fin (qMax + 1) ⊕ Fin (qMax + 1) ⊕ S :=
    { toFun
        | .scan i => .inl i
        | .rewOk i => .inr (.inl i)
        | .rewRej i => .inr (.inr (.inl i))
        | .run s => .inr (.inr (.inr s))
      invFun
        | .inl i => .scan i
        | .inr (.inl i) => .rewOk i
        | .inr (.inr (.inl i)) => .rewRej i
        | .inr (.inr (.inr s)) => .run s
      left_inv := fun x => by cases x <;> rfl
      right_inv := fun x => by rcases x with _ | (_ | (_ | _)) <;> rfl }
  rw [Fintype.card_congr e]
  simp only [Fintype.card_sum, Fintype.card_fin]
  ring

/-- Tape action moving only tape `0` by `d` (leaving all cells and other heads untouched). -/
private def moveTape0 {m : ℕ} (d : SignType) : Fin (m + 3) → Option (Option Bool) × SignType :=
  fun j => if j.val = 0 then (none, d) else (none, 0)

/-- Wrap deterministic handler `tm` with a `qMax`-length query guard on tape `0`. -/
noncomputable def guardQueryLenTM {m : ℕ} {S : Type} (qMax : ℕ) (tm : MultiTapeTM (m + 3) Bool S) :
    MultiTapeTM (m + 3) Bool (GuardState qMax S) :=
  MultiTapeTM.ofTr (.scan ⟨0, Nat.zero_lt_succ _⟩) fun q inp work =>
    match q with
    | .scan i =>
      match work ⟨0, by omega⟩ with
      | none => ⟨0, fun _ => (none, 0), none, some (.rewOk i)⟩
      | some _ =>
        if h : i.val < qMax then
          ⟨0, moveTape0 1, none, some (.scan ⟨i.val + 1, by omega⟩)⟩
        else
          ⟨0, fun _ => (none, 0), none, some (.rewRej i)⟩
    | .rewOk i =>
      if h : i.val = 0 then
        ⟨0, fun _ => (none, 0), none, some (.run tm.q₀)⟩
      else
        ⟨0, moveTape0 (-1), none, some (.rewOk ⟨i.val - 1, by omega⟩)⟩
    | .rewRej i =>
      if h : i.val = 0 then
        ⟨0, fun _ => (none, 0), none, none⟩
      else
        ⟨0, moveTape0 (-1), none, some (.rewRej ⟨i.val - 1, by omega⟩)⟩
    | .run s =>
      let act := tm.tr s inp work
      ⟨act.inputTape, act.workTapes, act.output, act.state.map GuardState.run⟩

private def guardPos {m : ℕ} (pos : ℤ) : Fin (m + 3) → ℤ :=
  fun j => if j.val = 0 then pos else 0

private lemma guardPos_update {m : ℕ} (pos : ℤ) (d : SignType) :
    (fun j : Fin (m + 3) => guardPos (m := m) pos j + ((moveTape0 (m := m) d j).2 : ℤ)) =
      guardPos (pos + (d : ℤ)) := by
  funext j
  unfold guardPos moveTape0
  by_cases hj : j.val = 0 <;> simp [hj]

private lemma guardTapes_unchanged {m : ℕ} (tapes : Fin (m + 3) → ℤ → Option Bool)
    (pos : Fin (m + 3) → ℤ) (d : SignType) :
    (fun j : Fin (m + 3) =>
      match (moveTape0 (m := m) d j).1 with
      | none => tapes j
      | some v => Function.update (tapes j) (pos j) v) = tapes := by
  funext j; unfold moveTape0; by_cases hj : j.val = 0 <;> simp [hj]

private lemma guard_rewOk {m : ℕ} {S : Type} (qMax : ℕ) (tm : MultiTapeTM (m + 3) Bool S)
    (input : List Bool) (ws : Fin (m + 3) → List Bool) (k : ℕ) (hk : k ≤ qMax) :
    (guardQueryLenTM qMax tm).runFrom
      (⟨some (.rewOk ⟨k, by omega⟩), 1, fun j => tapeOfList (ws j), guardPos (k : ℤ), []⟩ :
        Cfg (m + 3) Bool (GuardState qMax S) input) (k + 1) =
    ⟨some (.run tm.q₀), 1, fun j => tapeOfList (ws j), fun _ => 0, []⟩ := by
  induction k with
  | zero =>
    simp only [Nat.zero_add, MultiTapeTM.runFrom, Function.iterate_one]
    rw [MultiTapeTM.step_of_state rfl]
    simp only [guardQueryLenTM, MultiTapeTM.tr_ofTr, ↓reduceDIte, Turing.Action.apply,
      moveInputPos_zero, Option.toList_none, List.append_nil]
    refine Cfg.ext rfl rfl (funext fun _ => rfl) ?_ rfl
    funext j; unfold guardPos; by_cases hj : j.val = 0 <;> simp [hj]
  | succ k ih =>
    have hstep : k + 1 + 1 = 1 + (k + 1) := by omega
    rw [hstep, MultiTapeTM.runFrom_add]
    have h1 : (guardQueryLenTM qMax tm).runFrom
        (⟨some (.rewOk ⟨k + 1, by omega⟩), 1, fun j => tapeOfList (ws j),
          guardPos ((k + 1 : ℕ) : ℤ), []⟩ : Cfg (m + 3) Bool (GuardState qMax S) input) 1 =
        ⟨some (.rewOk ⟨k, by omega⟩), 1, fun j => tapeOfList (ws j), guardPos (k : ℤ), []⟩ := by
      simp only [MultiTapeTM.runFrom, Function.iterate_one]
      rw [MultiTapeTM.step_of_state rfl]
      simp only [guardQueryLenTM, MultiTapeTM.tr_ofTr,
        Nat.add_eq_zero_iff, one_ne_zero, and_false, ↓reduceDIte, Nat.add_sub_cancel,
        Turing.Action.apply, moveInputPos_zero, Option.toList_none, List.append_nil]
      refine Cfg.ext rfl rfl (by funext j; dsimp only; unfold moveTape0; by_cases hj : j.val = 0 <;> simp [hj]) ?_ rfl
      rw [guardPos_update]
      have hcast : ((k + 1 : ℕ) : ℤ) + ((-1 : SignType) : ℤ) = (k : ℤ) := by
        have : ((-1 : SignType) : ℤ) = -1 := rfl
        omega
      rw [hcast]
    rw [h1]
    exact ih (by omega)

private lemma guard_rewRej {m : ℕ} {S : Type} (qMax : ℕ) (tm : MultiTapeTM (m + 3) Bool S)
    (input : List Bool) (ws : Fin (m + 3) → List Bool) (k : ℕ) (hk : k ≤ qMax) :
    (guardQueryLenTM qMax tm).runFrom
      (⟨some (.rewRej ⟨k, by omega⟩), 1, fun j => tapeOfList (ws j), guardPos (k : ℤ), []⟩ :
        Cfg (m + 3) Bool (GuardState qMax S) input) (k + 1) =
    ⟨none, 1, fun j => tapeOfList (ws j), fun _ => 0, []⟩ := by
  induction k with
  | zero =>
    simp only [Nat.zero_add, MultiTapeTM.runFrom, Function.iterate_one]
    rw [MultiTapeTM.step_of_state rfl]
    simp only [guardQueryLenTM, MultiTapeTM.tr_ofTr, ↓reduceDIte, Turing.Action.apply,
      moveInputPos_zero, Option.toList_none, List.append_nil]
    refine Cfg.ext rfl rfl (funext fun _ => rfl) ?_ rfl
    funext j; unfold guardPos; by_cases hj : j.val = 0 <;> simp [hj]
  | succ k ih =>
    have hstep : k + 1 + 1 = 1 + (k + 1) := by omega
    rw [hstep, MultiTapeTM.runFrom_add]
    have h1 : (guardQueryLenTM qMax tm).runFrom
        (⟨some (.rewRej ⟨k + 1, by omega⟩), 1, fun j => tapeOfList (ws j),
          guardPos ((k + 1 : ℕ) : ℤ), []⟩ : Cfg (m + 3) Bool (GuardState qMax S) input) 1 =
        ⟨some (.rewRej ⟨k, by omega⟩), 1, fun j => tapeOfList (ws j), guardPos (k : ℤ), []⟩ := by
      simp only [MultiTapeTM.runFrom, Function.iterate_one]
      rw [MultiTapeTM.step_of_state rfl]
      simp only [guardQueryLenTM, MultiTapeTM.tr_ofTr,
        Nat.add_eq_zero_iff, one_ne_zero, and_false, ↓reduceDIte, Nat.add_sub_cancel,
        Turing.Action.apply, moveInputPos_zero, Option.toList_none, List.append_nil]
      refine Cfg.ext rfl rfl (by funext j; dsimp only; unfold moveTape0; by_cases hj : j.val = 0 <;> simp [hj]) ?_ rfl
      rw [guardPos_update]
      have hcast : ((k + 1 : ℕ) : ℤ) + ((-1 : SignType) : ℤ) = (k : ℤ) := by
        have : ((-1 : SignType) : ℤ) = -1 := rfl
        omega
      rw [hcast]
    rw [h1]
    exact ih (by omega)

private lemma guard_scan_le {m : ℕ} {S : Type} (qMax : ℕ) (tm : MultiTapeTM (m + 3) Bool S)
    (input : List Bool) (ws : Fin (m + 3) → List Bool)
    (hshort : (ws ⟨0, by omega⟩).length ≤ qMax) (i : ℕ) (hi : i ≤ (ws ⟨0, by omega⟩).length) :
    (guardQueryLenTM qMax tm).runFrom
      (⟨some (.scan ⟨i, by omega⟩), 1, fun j => tapeOfList (ws j), guardPos (i : ℤ), []⟩ :
        Cfg (m + 3) Bool (GuardState qMax S) input) ((ws ⟨0, by omega⟩).length - i + 1) =
    ⟨some (.rewOk ⟨(ws ⟨0, by omega⟩).length, by omega⟩), 1,
      fun j => tapeOfList (ws j), guardPos ((ws ⟨0, by omega⟩).length : ℤ), []⟩ := by
  induction hrem : (ws ⟨0, by omega⟩).length - i generalizing i with
  | zero =>
    have heq : i = (ws ⟨0, by omega⟩).length := by omega
    simp only [heq, Nat.zero_add, MultiTapeTM.runFrom, Function.iterate_one]
    have hnone : tapeOfList (ws ⟨0, by omega⟩) ((ws ⟨0, by omega⟩).length : ℤ) = none := by
      rw [tapeOfList_eq_none_iff]; omega
    rw [MultiTapeTM.step_of_state rfl]
    simp only [guardQueryLenTM, MultiTapeTM.tr_ofTr, Cfg.workTapeSymbols, guardPos, ↓reduceIte,
      hnone, Turing.Action.apply, moveInputPos_zero, Option.toList_none, List.append_nil]
    refine Cfg.ext rfl rfl (funext fun _ => rfl) ?_ rfl
    funext j; unfold guardPos; by_cases hj : j.val = 0 <;> simp [hj]
  | succ k ih =>
    have hlt : i < (ws ⟨0, by omega⟩).length := by omega
    have hltq : i < qMax := by omega
    have hstep : k + 1 + 1 = 1 + (k + 1) := by omega
    rw [hstep, MultiTapeTM.runFrom_add]
    have hsome : tapeOfList (ws ⟨0, by omega⟩) (i : ℤ) = some ((ws ⟨0, by omega⟩)[i]'hlt) := by
      rw [tapeOfList_ofNat, List.getElem?_eq_getElem hlt]
    have h1 : (guardQueryLenTM qMax tm).runFrom
        (⟨some (.scan ⟨i, by omega⟩), 1, fun j => tapeOfList (ws j), guardPos (i : ℤ), []⟩ :
          Cfg (m + 3) Bool (GuardState qMax S) input) 1 =
        ⟨some (.scan ⟨i + 1, by omega⟩), 1, fun j => tapeOfList (ws j),
          guardPos ((i + 1 : ℕ) : ℤ), []⟩ := by
      simp only [MultiTapeTM.runFrom, Function.iterate_one]
      rw [MultiTapeTM.step_of_state rfl]
      simp only [guardQueryLenTM, MultiTapeTM.tr_ofTr,
        Cfg.workTapeSymbols, guardPos, ↓reduceIte, hsome, hltq, ↓reduceDIte,
        Turing.Action.apply, moveInputPos_zero, Option.toList_none, List.append_nil]
      refine Cfg.ext rfl rfl (by funext j; dsimp only; unfold moveTape0; by_cases hj : j.val = 0 <;> simp [hj]) ?_ rfl
      funext j; dsimp only; unfold moveTape0 guardPos
      by_cases hj : j.val = 0
      · simp only [hj, ↓reduceIte]
        have : ((1 : SignType) : ℤ) = 1 := rfl
        omega
      · simp [hj]
    rw [h1]
    exact ih (i + 1) (by omega) (by omega)

private lemma guard_scan_gt {m : ℕ} {S : Type} (qMax : ℕ) (tm : MultiTapeTM (m + 3) Bool S)
    (input : List Bool) (ws : Fin (m + 3) → List Bool)
    (hlong : qMax < (ws ⟨0, by omega⟩).length) (i : ℕ) (hi : i ≤ qMax) :
    (guardQueryLenTM qMax tm).runFrom
      (⟨some (.scan ⟨i, by omega⟩), 1, fun j => tapeOfList (ws j), guardPos (i : ℤ), []⟩ :
        Cfg (m + 3) Bool (GuardState qMax S) input) (qMax - i + 1) =
    ⟨some (.rewRej ⟨qMax, Nat.lt_succ_self _⟩), 1,
      fun j => tapeOfList (ws j), guardPos (qMax : ℤ), []⟩ := by
  induction hrem : qMax - i generalizing i with
  | zero =>
    have heq : i = qMax := by omega
    subst i
    have hsome : tapeOfList (ws ⟨0, by omega⟩) (qMax : ℤ) = some ((ws ⟨0, by omega⟩)[qMax]'hlong) := by
      rw [tapeOfList_ofNat, List.getElem?_eq_getElem hlong]
    simp only [Nat.zero_add, MultiTapeTM.runFrom, Function.iterate_one]
    rw [MultiTapeTM.step_of_state rfl]
    simp only [guardQueryLenTM, MultiTapeTM.tr_ofTr, Cfg.workTapeSymbols, guardPos, ↓reduceIte,
      hsome, lt_irrefl, ↓reduceDIte, Turing.Action.apply, moveInputPos_zero, Option.toList_none,
      List.append_nil]
    refine Cfg.ext rfl rfl (funext fun _ => rfl) ?_ rfl
    funext j; unfold guardPos; by_cases hj : j.val = 0 <;> simp [hj]
  | succ k ih =>
    have hltq : i < qMax := by omega
    have hlt : i < (ws ⟨0, by omega⟩).length := by omega
    have hstep : k + 1 + 1 = 1 + (k + 1) := by omega
    rw [hstep, MultiTapeTM.runFrom_add]
    have hsome : tapeOfList (ws ⟨0, by omega⟩) (i : ℤ) = some ((ws ⟨0, by omega⟩)[i]'hlt) := by
      rw [tapeOfList_ofNat, List.getElem?_eq_getElem hlt]
    have h1 : (guardQueryLenTM qMax tm).runFrom
        (⟨some (.scan ⟨i, by omega⟩), 1, fun j => tapeOfList (ws j), guardPos (i : ℤ), []⟩ :
          Cfg (m + 3) Bool (GuardState qMax S) input) 1 =
        ⟨some (.scan ⟨i + 1, by omega⟩), 1, fun j => tapeOfList (ws j),
          guardPos ((i + 1 : ℕ) : ℤ), []⟩ := by
      simp only [MultiTapeTM.runFrom, Function.iterate_one]
      rw [MultiTapeTM.step_of_state rfl]
      simp only [guardQueryLenTM, MultiTapeTM.tr_ofTr,
        Cfg.workTapeSymbols, guardPos, ↓reduceIte, hsome, hltq, ↓reduceDIte,
        Turing.Action.apply, moveInputPos_zero, Option.toList_none, List.append_nil]
      refine Cfg.ext rfl rfl (by funext j; dsimp only; unfold moveTape0; by_cases hj : j.val = 0 <;> simp [hj]) ?_ rfl
      funext j; dsimp only; unfold moveTape0 guardPos
      by_cases hj : j.val = 0
      · simp only [hj, ↓reduceIte]
        have : ((1 : SignType) : ℤ) = 1 := rfl
        omega
      · simp [hj]
    rw [h1]
    exact ih (i + 1) (by omega) (by omega)

private def liftRunCfg {m : ℕ} {S : Type} (qMax : ℕ) {input : List Bool}
    (c : Cfg (m + 3) Bool S input) : Cfg (m + 3) Bool (GuardState qMax S) input :=
  ⟨c.state.map GuardState.run, c.inputPos, c.workTapes, c.workTapePos, c.output⟩

private lemma guard_run_sim {m : ℕ} {S : Type} (qMax : ℕ) (tm : MultiTapeTM (m + 3) Bool S)
    {input : List Bool} (n : ℕ) (c : Cfg (m + 3) Bool S input) :
    (guardQueryLenTM qMax tm).runFrom (liftRunCfg qMax c) n = liftRunCfg qMax (tm.runFrom c n) := by
  induction n generalizing c with
  | zero => rfl
  | succ n ih =>
    rw [show n + 1 = 1 + n by omega, MultiTapeTM.runFrom_add, MultiTapeTM.runFrom_add]
    have h1 : (guardQueryLenTM qMax tm).runFrom (liftRunCfg qMax c) 1 =
        liftRunCfg qMax (tm.runFrom c 1) := by
      cases hs : c.state with
      | none =>
        rw [runFrom_of_state_none _ _ hs,
            runFrom_of_state_none _ _ (by simp [liftRunCfg, hs])]
      | some s =>
        simp only [MultiTapeTM.runFrom, Function.iterate_one]
        rw [MultiTapeTM.step_of_state hs]
        have hs' : (liftRunCfg qMax c).state = some (.run s) := by simp [liftRunCfg, hs]
        rw [MultiTapeTM.step_of_state hs']
        simp only [liftRunCfg, guardQueryLenTM, MultiTapeTM.tr_ofTr, Cfg.inputSymbol,
          Turing.Action.apply]
        rfl
    rw [h1, ih]

/-- Guarded deterministic routine: runs `tm` if `q.length ≤ qMax`, otherwise halts immediately
leaving `layout q [] st` unchanged, in total worst-case time `2 * qMax + 2 + T`. -/
noncomputable def guardQueryLen {m : ℕ} {S : Type} [Fintype S] [DecidableEq S]
    (qMax : ℕ) (tm : MultiTapeTM (m + 3) Bool S) (T : ℕ) : Routine (m + 3) :=
  routineOfDetTM (guardQueryLenTM qMax tm) (2 * qMax + 2 + T)

theorem guardQueryLen_runs_short {m : ℕ} {S : Type} [Fintype S] [DecidableEq S]
    (qMax : ℕ) (tm : MultiTapeTM (m + 3) Bool S) (T : ℕ)
    (q st ans st' : List Bool) (hq : q.length ≤ qMax)
    (hinner : (routineOfDetTM tm T).Runs (layout q [] st) (PMF.pure (layout q ans st'))) :
    (guardQueryLen qMax tm T).Runs (layout q [] st) (PMF.pure (layout q ans st')) := by
  have hlaw_tm := routineOfDetTM_law tm T (layout q [] st)
  have hsup := hinner.1 (⟨tm.runFrom (wordsCfg [] (some tm.q₀) (layout q [] st) []) T, fun o => o.elim⟩, ())
    (by rw [hlaw_tm]; simp)
  dsimp only at hsup
  have hmap := hinner.2
  rw [hlaw_tm, PMF.pure_map, PMF.pure_map] at hmap
  have hwt : (tm.runFrom (wordsCfg [] (some tm.q₀) (layout q [] st) []) T).workTapes =
      fun i => tapeOfList (layout q ans st' i) := by
    have hmem : (tm.runFrom (wordsCfg [] (some tm.q₀) (layout q [] st) []) T).workTapes ∈
        (PMF.pure fun i => tapeOfList (layout q ans st' i)).support := by
      rw [← hmap]; simp
    exact (PMF.mem_support_pure_iff _ _).mp hmem
  have hq0 : (layout (m := m) q [] st ⟨0, by omega⟩).length = q.length := rfl
  have hrun : (guardQueryLenTM qMax tm).runFrom
      (wordsCfg [] (some (guardQueryLenTM qMax tm).q₀) (layout q [] st) []) (2 * qMax + 2 + T) =
      liftRunCfg qMax (tm.runFrom (wordsCfg [] (some tm.q₀) (layout q [] st) []) T) := by
    have hsplit : 2 * qMax + 2 + T = (((q.length + 1) + (q.length + 1)) + T) + 2 * (qMax - q.length) := by omega
    rw [hsplit, MultiTapeTM.runFrom_add, MultiTapeTM.runFrom_add, MultiTapeTM.runFrom_add]
    have h0 : wordsCfg [] (some (guardQueryLenTM qMax tm).q₀) (layout (m := m) q [] st) [] =
        ⟨some (.scan ⟨0, Nat.zero_lt_succ _⟩), 1, fun j => tapeOfList (layout (m := m) q [] st j),
          guardPos (m := m) (0 : ℤ), []⟩ := by
      refine Cfg.ext rfl rfl rfl ?_ rfl
      funext j; unfold guardPos; by_cases hj : j.val = 0 <;> simp [hj]
    rw [h0]
    have hs := guard_scan_le qMax tm [] (layout q [] st) (by simpa [hq0] using hq) 0 (Nat.zero_le _)
    simp only [hq0, Nat.sub_zero, Nat.cast_zero] at hs
    rw [hs, guard_rewOk qMax tm [] (layout q [] st) q.length hq]
    have hlift : (⟨some (.run tm.q₀), 1, fun j => tapeOfList (layout q [] st j), fun _ => 0, []⟩ :
        Cfg (m + 3) Bool (GuardState qMax S) []) =
        liftRunCfg qMax (wordsCfg [] (some tm.q₀) (layout q [] st) []) := rfl
    rw [hlift, guard_run_sim]
    have hhalted : (liftRunCfg qMax (tm.runFrom (wordsCfg [] (some tm.q₀) (layout q [] st) []) T)).state = none := by
      simp only [liftRunCfg, hsup.1]; rfl
    exact runFrom_of_state_none _ _ hhalted _
  rw [Routine.Runs, guardQueryLen, routineOfDetTM_law, hrun]
  constructor
  · intro f hf
    rw [PMF.mem_support_pure_iff] at hf
    subst hf
    exact ⟨by simp only [liftRunCfg, hsup.1]; rfl, hsup.2⟩
  · rw [PMF.pure_map, PMF.pure_map]
    simp [liftRunCfg, hwt]

theorem guardQueryLen_runs_long {m : ℕ} {S : Type} [Fintype S] [DecidableEq S]
    (qMax : ℕ) (tm : MultiTapeTM (m + 3) Bool S) (T : ℕ)
    (q st : List Bool) (hq : qMax < q.length) :
    (guardQueryLen qMax tm T).Runs (layout q [] st) (PMF.pure (layout q [] st)) := by
  have hq0 : (layout (m := m) q [] st ⟨0, by omega⟩).length = q.length := rfl
  have hrun : (guardQueryLenTM qMax tm).runFrom
      (wordsCfg [] (some (guardQueryLenTM qMax tm).q₀) (layout q [] st) []) (2 * qMax + 2 + T) =
      ⟨none, 1, fun j => tapeOfList (layout q [] st j), fun _ => 0, []⟩ := by
    have hsplit : 2 * qMax + 2 + T = ((qMax + 1) + (qMax + 1)) + T := by omega
    rw [hsplit, MultiTapeTM.runFrom_add, MultiTapeTM.runFrom_add]
    have h0 : wordsCfg [] (some (guardQueryLenTM qMax tm).q₀) (layout (m := m) q [] st) [] =
        ⟨some (.scan ⟨0, Nat.zero_lt_succ _⟩), 1, fun j => tapeOfList (layout (m := m) q [] st j),
          guardPos (m := m) (0 : ℤ), []⟩ := by
      refine Cfg.ext rfl rfl rfl ?_ rfl
      funext j; unfold guardPos; by_cases hj : j.val = 0 <;> simp [hj]
    rw [h0]
    have hs := guard_scan_gt qMax tm [] (layout q [] st) (by simpa [hq0] using hq) 0 (Nat.zero_le _)
    simp only [Nat.sub_zero, Nat.cast_zero] at hs
    rw [hs, guard_rewRej qMax tm [] (layout q [] st) qMax le_rfl]
    exact runFrom_of_state_none _ _ rfl _
  rw [Routine.Runs, guardQueryLen, routineOfDetTM_law, hrun]
  constructor
  · intro f hf
    rw [PMF.mem_support_pure_iff] at hf
    subst hf
    exact ⟨rfl, fun _ => rfl⟩
  · rw [PMF.pure_map, PMF.pure_map]

/-! ## 4. Polynomial cost bound for `SigabaNeo.Inline.outputMachine` -/

theorem outputMachine_leadingDegree :
    LeadingDegree (fun n => (outputMachine n).cost) 2 := by
  have hsz : LeadingDegree (fun n => (outputP n).size) 1 := by
    simp only [outputP, SigabaNeo.Tape.Prog.size_seq, SigabaNeo.Tape.Prog.size_moveRev,
      SigabaNeo.Tape.Prog.size_dropN, SigabaNeo.Tape.Prog.size_iter,
      SigabaNeo.Tape.Prog.size_prim, SigabaNeo.Tape.Prim.pad]
    apply LeadingDegree.weaken
    · leading_degree
    · decide
  unfold outputMachine
  simp only [SigabaNeo.Tape.XProg.cost_toMachineT, SigabaNeo.Tape.XProg.card_state,
    SigabaNeo.Tape.XProg.size_prog, Machine.entryBits]
  have hclock : LeadingDegree (fun n => (SigabaNeo.Tape.XProg.prog (outputP n)).totalTimeT 0 0 n) 2 := by
    apply LeadingDegree.mono (g := fun n => (2 * n + 2) +
      (outputP n).size * (2 * (n + (outputP n).size) + 5) ^ (0 + 1) + (2 * (n + (outputP n).size) + 2))
    · apply LeadingDegree.weaken
      · leading_degree
      · decide
    · intro n
      exact SigabaNeo.Tape.FramedKit.totalTimeT_le
        (SigabaNeo.Tape.FramedKit.xubp_prog ((checked_output n).loops.resources _ _)) 0 0
  apply LeadingDegree.weaken
  · leading_degree
  · decide

theorem outputMachine_cost_eventually_le :
    ∀ᶠ n in Filter.atTop, (outputMachine n).cost ≤ n ^ 3 := by
  filter_upwards [outputMachine_leadingDegree 1 zero_lt_one] with n hn
  rw [show ((2 : ℕ) : ℝ) + 1 = ((3 : ℕ) : ℝ) by norm_num, Real.rpow_natCast] at hn
  exact_mod_cast hn

end MxxImplFHEBgv
