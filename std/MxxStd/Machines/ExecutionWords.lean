import MxxStd.Machines.ExecutionPath
import MxxStd.Machines.Prog.FramedKit

/-! # Composable execution witnesses for word machines -/

namespace SigabaNeo.Tape.Trace
open Cslib Turing MultiTapeMachine MultiTapePTM

variable {k : ℕ} {S R O : Type} [DecidableEq O] {x : List Bool}
  {m : MultiTapePTM k Bool S O} {p : MultiTapePTM k Bool R O}
  {s t u : Store k} {l j : ℕ}

/-- A path that transforms the indicated store and returns with empty query buffers. -/
def Words (m : MultiTapePTM k Bool S O) (x : List Bool) (s t : Store k) (l : ℕ) : Prop :=
  ∀ ch : O → Channel Bool, (∀ o, (ch o).queryBuffer = []) →
    ∃ ch' : O → Channel Bool, (∀ o, (ch' o).queryBuffer = []) ∧
      Spends m ⟨wordsCfg x (some m.initial) s [],ch⟩ ⟨wordsCfg x none t [],ch'⟩ l

theorem Words.mono (h : Words m x s t l) (hj : j ≤ l) : Words m x s t j := by
  intro ch hc
  obtain ⟨ch',hc',hp⟩ := h ch hc
  exact ⟨_,hc',hp.mono hj⟩

theorem Words.seq (a : Words m x s t l) (b : Words p x t u j) :
    Words (m.seq p) x s u (l+j) := by
  intro ch hc
  obtain ⟨ch',hc',ha⟩ := a ch hc
  obtain ⟨ch'',hc'',hb⟩ := b ch' hc'
  exact ⟨_,hc'',(ha.left p).trans (hb.right m)⟩

theorem Words.lift {E : Type} [IsEmpty E] [DecidableEq E] {q : MultiTapePTM k Bool S E}
    (h : Words q x s t l) (O : Type) [DecidableEq O] :
    Words (liftClosed (O := O) q) x s t l := by
  intro ch hc
  obtain ⟨_,_,hp⟩ := h isEmptyElim isEmptyElim
  exact ⟨_,hc,hp.lift ch⟩

theorem Words.of_runs {σ α : Type} {st : σ} {a : α × σ}
    {o : O × List Bool → StateT σ PMF (List Bool)}
    {script : ProbOracleComp (fun _ : O × List Bool => List Bool) α}
    {ws : α → Store k} {fuel : ℕ}
    (h : m.RunsWords x s [] fuel script ws (fun _ => []))
    (ha : a ∈ (ProbOracleComp.runWith o script st).support) :
    Words m x s (ws a.1) 0 := by
  intro ch hc
  obtain ⟨he,hq⟩ := h σ o st ⟨wordsCfg x (some m.initial) s [],ch⟩ rfl hc
  have ha' : (wordsCfg (k := k) (State := S) x none (ws a.1) [],a.2) ∈
      ((ProbOracleComp.runWith o script st).map
        (fun (b,st') => (wordsCfg x none (ws b) ([] ++ (fun _ : α => []) b),st'))).support :=
    (PMF.mem_support_map_iff ..).mpr ⟨a,ha,rfl⟩
  rw [← he, PMF.mem_support_map_iff] at ha'
  obtain ⟨⟨⟨tapes,ch'⟩,st'⟩,hs,eq⟩ := ha'
  have ht : tapes = wordsCfg x none (ws a.1) [] := congrArg Prod.fst eq
  subst tapes
  exact ⟨_,hq _ hs,spends_support hs⟩

theorem Words.of_sample {α : Type} {script : ProbComp α} {ws : α → Store k}
    {fuel : ℕ} {a : α}
    (h : m.RunsWords x s [] fuel (ProbOracleComp.sample script) ws (fun _ => []))
    (ha : a ∈ script.eval.support) : Words m x s (ws a) 0 := by
  apply Words.of_runs (a := (a,())) (o := fun _ st => PMF.pure ([],st)) (st := ()) h
  rw [ProbOracleComp.runWith_sample, PMF.mem_support_map_iff]
  exact ⟨a,ha,rfl⟩

theorem Words.from_blank (h : Words m x (fun _ => []) t l) :
    ∃ d, Spends m (m.initialConfig x) d l := by
  obtain ⟨ch',_,hp⟩ := h (m.initialConfig x).channels (fun _ => rfl)
  unfold MultiTapeMachine.initialConfig
  rw [Cfg.init_eq_wordsCfg]
  exact ⟨_,hp⟩

/-- A program with an unrestricted input loader can use its entire clock on
a long raw input, even when it needs less time on every well-formed tuple. -/
theorem load_full (i : Fin k) (body : MultiTapePTM k Bool S Empty)
    (emit : MultiTapePTM k Bool R Empty) (T : ℕ) :
    let m := ((ofDeterministic (loadTM i)).seq body).seq emit
    ∃ d, Spends m (m.initialConfig (List.replicate T false)) d T := by
  let x := List.replicate T false
  let a := wordsCfg (k := k) x (some false) (fun _ => []) []
  have he : a = ldCfg i x (some false) 1 (by omega) (fun _ => []) [] 0 [] := by
    refine Cfg.ext rfl rfl ?_ ?_ rfl
    · funext j
      simp [ldCfg, Function.update_apply, a, wordsCfg]
    · funext j
      simp [ldCfg, Function.update_apply, a, wordsCfg]
  have live : ((loadTM i).runFrom a T).state ≠ none := by
    rw [he, load_copy _ _ _ _ T (by simp [x])]
    exact nofun
  let m := ((ofDeterministic (loadTM i)).seq body).seq emit
  have hp := spends_det (loadTM i) a (m.initialConfig x).channels le_rfl live
  change ∃ d, Spends m (m.initialConfig x) d T
  unfold MultiTapeMachine.initialConfig
  rw [Cfg.init_eq_wordsCfg]
  exact ⟨_, (hp.left body).left emit⟩

variable {A : Machine} {ops : ℕ}

def FullClock (A : Machine) : Prop :=
  ∃ x d, Spends A.machine (A.machine.initialConfig x) d A.time

theorem full_of_loader (i : Fin k) (body : MultiTapePTM k Bool S Empty) [Finite S]
    (emit : MultiTapePTM k Bool R Empty) [Finite R] (T : ℕ) :
    FullClock (Machine.ofPTM (((ofDeterministic (loadTM i)).seq body).seq emit) T) := by
  obtain ⟨_, hp⟩ := load_full i body emit T
  refine ⟨List.replicate T false, ?_⟩
  unfold Machine.ofPTM
  simp only [ptmToFin_initialConfig]
  exact ⟨_,hp.toFin _⟩

theorem FullClock.cost (h : FullClock A) (c : Fin 0 × List Bool → ℕ) :
    A.executionCost c = A.cost := by
  obtain ⟨x,_,hp⟩ := h
  apply Machine.executionCost_eq_of_full_run
  · rw [show c = fun _ => 0 from funext fun q => q.1.elim0, Machine.oracleCost_zero]
  simpa using hp.machine (A := A) c

theorem FullClock.liftCost (h : FullClock A) (c : Fin ops × List Bool → ℕ) :
    (A.liftOps ops).executionCost c = (A.liftOps ops).cost := by
  obtain ⟨x,_,hp⟩ := h
  apply Machine.executionCost_eq_of_full_run _ _ (Machine.oracleCost_liftOps A ops c)
  have h' := hp.lift ((A.liftOps ops).machine.initialConfig x).channels
  simpa using h'.machine (A := A.liftOps ops) c

theorem full_machineC (p : XProg k) (i o : Fin k) (T : ℕ) :
    FullClock (FramedKit.machineC p i o T) :=
  full_of_loader i p.compile (ofDeterministic (emitTM o)) T

end SigabaNeo.Tape.Trace
