import SigabaNeoStd.Machines.ExecutionWords
import SigabaNeoStd.Machines.FromPolyTime
import SigabaNeoStd.Machines.Randomized
import SigabaNeoStd.Machines.ClockDegree

/-!
# Reusable Poly-Time Machine Builders with Exact Full-Clock Cost (`LatticeIR.MachineUtil`)

Provides `padClock`, which turns any closed `MultiTapePTM k Bool S` into an equivalent
`MultiTapePTM k Bool (Option S)` with one idle state:

1. `run_padClock`: `(Machine.ofPTM (padClock m) T).run x = (Machine.ofPTM m T).run x` for all `x, T`.
2. `deterministic_padClock`: preserves coin-independence (`Machine.Deterministic`).
3. `fullClock_padClock`: satisfies `Trace.FullClock`, hence `executionCost = T + descLen`.
4. `tightCost_of_padClock`: any fixed-state machine family `(fun κ => Machine.ofPTM (padClock m) (T κ))`
   with `LeadingDegree T d` and `κ^d ≤ factor * T κ` automatically proves
   `CostRate.Matches executionCost (some (Growth.polynomial d hd))`.

Zero `partial` definitions; standard axioms only.
-/

namespace LatticeIR

open SigabaNeo SigabaNeo.Tape SigabaNeo.Tape.Trace Cslib Turing MultiTapeMachine MultiTapePTM

section PadClock

variable {k : ℕ} {S : Type}

/-- Idle tape action: stay in `some none` without moving heads, writing, or emitting output. -/
def idleTapeAction (k : ℕ) (S : Type) : Turing.Action k Bool (Option S) where
  inputTape := 0
  workTapes := fun _ => (none, 0)
  output := none
  state := some none

/-- Idle machine action. -/
def idleAction (k : ℕ) (S : Type) : MultiTapeMachine.Action k Bool (Option S) Empty :=
  .step (idleTapeAction k S) (fun e => e.elim) (fun e => e.elim)

/-- Map a step action of `m` into `Option S`, redirecting halt (`none`) to the idle state `some none`. -/
def padAction (a : MultiTapeMachine.Action k Bool S Empty) :
    MultiTapeMachine.Action k Bool (Option S) Empty :=
  match a with
  | .step act sy mv => .step { act with state := some act.state } sy mv
  | .query e _ => e.elim

/-- Add one idle state `none : Option S` so halted runs spend their remaining clock without
emitting output or modifying tapes. -/
def padClock (m : MultiTapePTM k Bool S) : MultiTapePTM k Bool (Option S) where
  initial := some m.initial
  tr q a w ans b :=
    match q with
    | none => idleAction k S
    | some q' => padAction (m.tr q' a w ans b)

/-- Lift a configuration of `m` into `padClock m`: live state `some q ↦ some (some q)`,
halted `none ↦ some none`. -/
def padCfg {x : List Bool} (c : Config k Bool S Empty x) : Config k Bool (Option S) Empty x where
  tapes := c.tapes.mapState (fun s => some s)
  channels := c.channels

theorem padCfg_initial (m : MultiTapePTM k Bool S) (x : List Bool) :
    (padClock m).initialConfig x = padCfg (m.initialConfig x) := by
  ext1
  · rfl
  · funext e; exact e.elim

theorem padCfg_step {x : List Bool} (c : Config k Bool S Empty x)
    (act : Turing.Action k Bool S) (sy : Empty → Option Bool) (mv : Empty → SignType) :
    (padCfg c).step { act with state := some act.state } sy mv =
      padCfg (c.step act sy mv) := by
  ext1
  · rfl
  · funext e; exact e.elim

theorem padCfg_idle {x : List Bool} (c : Config k Bool S Empty x) (h : c.tapes.state = none) :
    (padCfg c).step (idleTapeAction k S) (fun e => e.elim) (fun e => e.elim) = padCfg c := by
  ext1
  · simp [padCfg, Config.step, idleTapeAction, Turing.Action.apply, Cfg.mapState, h]
  · funext e; exact e.elim

theorem runConfigFrom_padClock (m : MultiTapePTM k Bool S) {x : List Bool} (fuel : ℕ)
    (c : Config k Bool S Empty x) :
    ProbComp.eval ((padClock m).runConfigFrom (ProbComp.uniform Bool) (fun e => e.elim) fuel (padCfg c)) =
      (ProbComp.eval (m.runConfigFrom (ProbComp.uniform Bool) (fun e => e.elim) fuel c)).map padCfg := by
  induction fuel generalizing c with
  | zero =>
    simp only [MultiTapePTM.runConfigFrom, MultiTapeMachine.runConfigFrom, ProbComp.eval_pure, PMF.pure_map]
  | succ n ih =>
    cases hs : c.tapes.state with
    | none =>
      have hpad_st : (padCfg c).tapes.state = some none := by simp [padCfg, Cfg.mapState, hs]
      simp only [MultiTapePTM.runConfigFrom] at ih ⊢
      rw [MultiTapeMachine.runConfigFrom, MultiTapeMachine.runConfigFrom]
      have hconst : ∀ _ : Bool,
          ProbComp.eval (MultiTapeMachine.runConfigFrom (padClock m)
            (fun choices => choices <$> ProbComp.uniform Bool) (fun e => e.elim) n
            ((padCfg c).step (idleTapeAction k S) (fun e => e.elim) (fun e => e.elim))) =
            PMF.pure (padCfg c) := fun _ => by
        rw [padCfg_idle c hs, ih c, MultiTapeMachine.runConfigFrom_halted _ _ _ _ _ hs]
        simp
      have htr0 : (padClock m).tr none (padCfg c).tapes.inputSymbol (padCfg c).tapes.workTapeSymbols
          (padCfg c).answerSymbols = fun _ => idleAction k S := rfl
      simp only [hs, hpad_st, htr0, idleAction, bind_map_left, ProbComp.eval_bind,
        ProbComp.eval_pure, PMF.pure_map]
      rw [show (fun _ : Bool => ProbComp.eval (MultiTapeMachine.runConfigFrom (padClock m)
          (fun choices => choices <$> ProbComp.uniform Bool) (fun e => e.elim) n
          ((padCfg c).step (idleTapeAction k S) (fun e => e.elim) (fun e => e.elim)))) =
          (fun _ => PMF.pure (padCfg c)) from funext hconst]
      exact PMF.bind_const _ _
    | some q =>
      have hpad_st : (padCfg c).tapes.state = some (some q) := by simp [padCfg, Cfg.mapState, hs]
      simp only [MultiTapePTM.runConfigFrom] at ih ⊢
      rw [MultiTapeMachine.runConfigFrom, MultiTapeMachine.runConfigFrom]
      simp only [hs, hpad_st, padClock, bind_map_left, ProbComp.eval_bind, PMF.map_bind]
      congr 1
      funext b
      have hin : (padCfg c).tapes.inputSymbol = c.tapes.inputSymbol := rfl
      have hwk : (padCfg c).tapes.workTapeSymbols = c.tapes.workTapeSymbols := rfl
      have hans : (padCfg c).answerSymbols = c.answerSymbols := funext fun e => e.elim
      rw [hin, hwk, hans]
      cases htr : m.tr q c.tapes.inputSymbol c.tapes.workTapeSymbols c.answerSymbols b with
      | query e _ => exact e.elim
      | step act sy mv =>
        simp only [padAction, padCfg_step]
        exact ih (c.step act sy mv)

/-- `padClock` preserves the exact output distribution of `Machine.ofPTM` on every input and clock. -/
theorem run_padClock [Finite S] (m : MultiTapePTM k Bool S) (T : ℕ) (x : List Bool) :
    (Machine.ofPTM (padClock m) T).run x = (Machine.ofPTM m T).run x := by
  rw [Machine.run_ofPTM, Machine.run_ofPTM]
  unfold MultiTapePTM.runClosed MultiTapePTM.run MultiTapePTM.runFrom
  rw [padCfg_initial, ProbComp.eval_map, ProbComp.eval_map, runConfigFrom_padClock, PMF.map_comp]
  rfl

/-- `padClock` preserves determinism (coin independence). -/
theorem deterministic_padClock [Finite S] (m : MultiTapePTM k Bool S)
    (hdet : ∀ q a w ans b₁ b₂, m.tr q a w ans b₁ = m.tr q a w ans b₂) (T : ℕ) :
    (Machine.ofPTM (padClock m) T).Deterministic := by
  intro q a w ans
  unfold Machine.ofPTM ptmToFin padClock
  dsimp only
  cases hq : (Finite.equivFin (Option S)).symm q with
  | none => rfl
  | some q' =>
    congr 1
    exact congrArg padAction (hdet q' a w (fun o => o.elim) true false)

/-- `padClock` never enters `state = none`, so it can walk for any number of steps `n`. -/
private theorem walk_padClock (m : MultiTapePTM k Bool S) {x : List Bool} :
    ∀ (n : ℕ) (u : Config k Bool (Option S) Empty x),
      u.tapes.state ≠ none → ∃ v, Walk (padClock m) u n v
  | 0, u, _ => ⟨u, .nil u⟩
  | n + 1, u, hu => by
    obtain ⟨q, hq⟩ := Option.ne_none_iff_exists'.mp hu
    cases q with
    | none =>
      let v := next u (idleAction k S) []
      have hv : v.tapes.state ≠ none := by
        simp [v, next, idleAction, idleTapeAction, Config.step, Turing.Action.apply]
      obtain ⟨w, hw⟩ := walk_padClock m n v hv
      exact ⟨w, .cons ⟨none, false, [], hq, rfl⟩ hw⟩
    | some q' =>
      cases htr : m.tr q' u.tapes.inputSymbol u.tapes.workTapeSymbols u.answerSymbols false with
      | query e _ => exact e.elim
      | step act sy mv =>
        let v := next u (padAction (.step act sy mv)) []
        have hv : v.tapes.state ≠ none := by
          simp [v, next, padAction, Config.step, Turing.Action.apply]
        obtain ⟨w, hw⟩ := walk_padClock m n v hv
        refine ⟨w, .cons ⟨some q', false, [], hq, ?_⟩ hw⟩
        simp [padClock, htr, v]

/-- Every `padClock` machine satisfies `Trace.FullClock`, so `executionCost = T + descLen`. -/
theorem fullClock_padClock [Finite S] (m : MultiTapePTM k Bool S) (T : ℕ) :
    Trace.FullClock (Machine.ofPTM (padClock m) T) := by
  obtain ⟨v, hv⟩ := walk_padClock m T ((padClock m).initialConfig []) (by
    simp [MultiTapeMachine.initialConfig, padClock])
  refine ⟨[], ?_⟩
  unfold Machine.ofPTM
  simp only [ptmToFin_initialConfig]
  exact ⟨_, Trace.Spends.toFin (⟨T, le_rfl, hv⟩ : Spends (padClock m) _ v T) _⟩

theorem executionCost_padClock [Finite S] (m : MultiTapePTM k Bool S) (T : ℕ)
    (c : Fin 0 × List Bool → ℕ) :
    (Machine.ofPTM (padClock m) T).executionCost c =
      T + (Machine.ofPTM (padClock m) T).descLen := by
  rw [(fullClock_padClock m T).cost c, Machine.cost]
  rfl

/-- Constant-state `padClock` machine family with polynomial clock `T κ` automatically satisfies
`CostRate.Matches` for `Growth.polynomial d`. -/
theorem tightCost_of_padClock [Finite S] (m : MultiTapePTM k Bool S)
    (T : ℕ → ℕ) (d : ℕ) (hd : 0 < d)
    (hdeg : LeadingDegree T d)
    (factor : ℕ) (hlow : ∀ κ, κ ^ d ≤ factor * T κ) :
    CostRate.Matches
      (fun κ => (Machine.ofPTM (padClock m) (T κ)).executionCost (fun q => q.1.elim0))
      (some (.polynomial d (by exact_mod_cast hd))) := by
  have heq : ∀ κ, (Machine.ofPTM (padClock m) (T κ)).executionCost (fun q => q.1.elim0) =
      T κ + (Machine.ofPTM (padClock m) 0).descLen := fun κ => by
    rw [executionCost_padClock]
    rfl
  have hupper : LeadingDegree
      (fun κ => (Machine.ofPTM (padClock m) (T κ)).executionCost (fun q => q.1.elim0)) d := by
    simp_rw [heq]
    exact (hdeg.add (.const _)).weaken (by omega)
  refine TightCost.of_polynomial (by exact_mod_cast hd) (hupper.costLe hd) (factor : ℝ) ?_
  filter_upwards with κ
  rw [Rat.cast_natCast, Real.rpow_natCast, heq κ]
  have h : κ ^ d ≤ factor * (T κ + (Machine.ofPTM (padClock m) 0).descLen) :=
    (hlow κ).trans (Nat.mul_le_mul_left _ (Nat.le_add_right _ _))
  exact_mod_cast h

end PadClock

end LatticeIR
