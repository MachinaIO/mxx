import MxxStd.Machines.Prog.Work

/-! # Execution prefixes and deterministic replies -/

namespace SigabaNeo.Tape
open Cslib Turing MultiTapeMachine MultiTapePTM

namespace Trace
variable {k : ℕ} {S R O : Type} [DecidableEq O] {x : List Bool}
  {m : MultiTapePTM k Bool S O} {p : MultiTapePTM k Bool R O}
  {s t : Store k} {l j : ℕ}

/-- A witness may stop in the middle of a longer phase. -/
def Prefix (m : MultiTapePTM k Bool S O) (x : List Bool) (s : Store k) (l : ℕ) : Prop :=
  ∀ ch : O → Channel Bool, (∀ o, (ch o).queryBuffer = []) →
    ∃ d, Spends m ⟨wordsCfg x (some m.initial) s [],ch⟩ d l

theorem Words.prefix (h : Words m x s t l) : Prefix m x s l := by
  intro ch hc
  obtain ⟨_,_,hp⟩ := h ch hc
  exact ⟨_,hp⟩

theorem Prefix.left (h : Prefix m x s l) (p : MultiTapePTM k Bool R O) :
    Prefix (m.seq p) x s l := by
  intro ch hc
  obtain ⟨_,hp⟩ := h ch hc
  exact ⟨_,hp.left p⟩

theorem Words.continueWith (h : Words m x s t l) (b : Prefix p x t j) :
    Prefix (m.seq p) x s (l+j) := by
  intro ch hc
  obtain ⟨ch',hc',ha⟩ := h ch hc
  obtain ⟨_,hb⟩ := b ch' hc'
  exact ⟨_,(ha.left p).trans (hb.right m)⟩

theorem Prefix.from_blank (h : Prefix m x (fun _ => []) l) :
    ∃ d, Spends m (m.initialConfig x) d l := by
  obtain ⟨_,hp⟩ := h (m.initialConfig x).channels (fun _ => rfl)
  unfold MultiTapeMachine.initialConfig
  rw [Cfg.init_eq_wordsCfg]
  exact ⟨_,hp⟩

theorem query (op : O) (mark : Bool) (e : Fin 3 ↪ Fin k) (x : List Bool)
    (s : Store k) (q : List Bool) (limit : ℕ)
    (h0 : s (e 0) = []) (h1 : s (e 1) = MultiTapeTM.frame q ++ List.replicate limit true)
    (h2 : s (e 2) = []) (r : List Bool) (hr : r.length ≤ limit) :
    Words (queryPhase op mark e) x s (Function.update s (e 0) r) 0 := by
  have h := runsWords_queryPhase op mark e x s q limit h0 h1 h2 []
  apply Words.of_runs (ws := id) (a := (Function.update s (e 0) r,()))
    (o := fun _ st => PMF.pure (r,st)) (st := ()) h
  simp [ProbOracleComp.runWith_map, ProbOracleComp.runWith_query, List.take_of_length_le hr]

theorem Words.of_pure {α : Type} {a : α} {ws : α → Store k} {fuel : ℕ}
    (h : m.RunsWords x s [] fuel (pure a) ws (fun _ => [])) : Words m x s (ws a) 0 := by
  apply Words.of_runs (a := (a,())) (o := fun _ st => PMF.pure ([],st)) (st := ()) h
  simp

theorem Prefix.pathCost {ops : ℕ} {m : MultiTapePTM k Bool S (Fin ops)} [Finite S]
    (h : Prefix m x (fun _ => []) l) (T : ℕ) (c : Fin ops × List Bool → ℕ) :
    min T l ≤ (@Machine.ofPTMOps _ _ _ (Fintype.ofFinite S) m T).pathCost c := by
  let _ := Fintype.ofFinite S
  obtain ⟨_,hp⟩ := h.from_blank
  exact hp.ofPTMOps T c

/-- Work in the compiled program after loading an arbitrary input. No step
of loading or emitting the answer is needed for the lower bound. -/
theorem work_machineC {ops : ℕ} (p : Prog k) (hp : p.WF) (i o : Fin k)
    (T : ℕ) (c : Fin ops × List Bool → ℕ) (x : List Bool) :
    min T (p.work 0 (inputStore i x)) ≤
      ((FramedKit.machineC (.prog p) i o T).liftOps ops).pathCost c := by
  have hl : Words (ofDeterministic (loadTM i) : MultiTapePTM k Bool Bool Empty)
      x (fun _ => []) (inputStore i x) 0 := by
    intro ch hc
    have ha := spends_det (loadTM i)
      (wordsCfg x (some (loadTM i).q₀) (fun _ => []) []) ch (l := 0)
      (n := 2 * x.length + 2) (Nat.zero_le _) (by exact nofun)
    rw [loadTM_runFrom _ _ _ rfl] at ha
    exact ⟨_,hc,ha⟩
  have hw := (hl.seq (p.work_path hp x _)).prefix.left (ofDeterministic (emitTM o))
  rw [Nat.zero_add] at hw
  obtain ⟨_,hr⟩ := hw.from_blank
  let A := FramedKit.machineC (.prog p) i o T
  have hs : ∃ d, Spends A.machine (A.machine.initialConfig x) d (p.work 0 (inputStore i x)) := by
    unfold A FramedKit.machineC Machine.ofPTM
    simp only [ptmToFin_initialConfig]
    exact ⟨_,hr.toFin _⟩
  obtain ⟨_,hs⟩ := hs
  exact (hs.lift ((A.liftOps ops).machine.initialConfig x).channels).machine
    (A := A.liftOps ops) c

end Trace

end SigabaNeo.Tape
