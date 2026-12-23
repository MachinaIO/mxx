import MxxStd.Machines.ExecutionWords

/-! # Path witnesses through conditionals, loops and column sweeps -/

namespace SigabaNeo.Tape.Trace
open Cslib Turing MultiTapeMachine MultiTapePTM RepeatUntilBlank

variable {k : ℕ} {S R O : Type} [DecidableEq O] {x : List Bool}
  {m : MultiTapePTM k Bool S O} {p : MultiTapePTM k Bool R O}
  {s t u : Store k} {l j : ℕ}

theorem idle_step (q : S) (q' : Option S) (ch : O → Channel Bool)
    (h : ∀ inp ans b, m.tr q inp (wordsCfg (k := k) x (some q) s []).workTapeSymbols ans b =
      .step (idle q') (fun _ => none) (fun _ => 0)) :
    Step m ⟨wordsCfg x (some q) s [],ch⟩ ⟨wordsCfg x q' s [],ch⟩ := by
  refine ⟨q, false, [], rfl, ?_⟩
  rw [h]
  exact Config.ext (apply_idle_wordsCfg _ _ _ _) (step_idle_channels _ _)

theorem Words.branchAux (a : Words m x s t l) (p : MultiTapePTM k Bool R O)
    (f : S → R) (hstart : ∀ inp ans b,
      p.tr p.initial inp (wordsCfg (k := k) x (some p.initial) s []).workTapeSymbols ans b =
      .step (idle (some (f m.initial))) (fun _ => none) (fun _ => 0))
    (htr : ∀ q inp work ans b, p.tr (f q) inp work ans b =
      MultiTapeMachine.Action.mapState f (m.tr q inp work ans b)) :
    Words p x s t l := by
  intro ch hc
  obtain ⟨ch',hc',n,hn,h⟩ := a ch hc
  have hmap : Walk p (Config.mapState f ⟨wordsCfg x (some m.initial) s [],ch⟩)
      n (Config.mapState f ⟨wordsCfg x none t [],ch'⟩) := by
    apply h.map
    rintro a _ ⟨q,b,r,hs,rfl⟩
    refine ⟨f q, b, r, by simp [hs], ?_⟩
    rw [htr]
    change next _ (MultiTapeMachine.Action.mapState f
      (m.tr q a.tapes.inputSymbol a.tapes.workTapeSymbols a.answerSymbols b)) _ = _
    cases m.tr q a.tapes.inputSymbol a.tapes.workTapeSymbols a.answerSymbols b <;> rfl
  exact ⟨_,hc',n+1,by omega,.cons (idle_step _ _ _ hstart) hmap⟩

theorem Words.nonempty (a : Words m x s t l) (i : Fin k) (p : MultiTapePTM k Bool R O)
    (hi : s i ≠ []) : Words (branch i m p) x s t l := by
  apply a.branchAux _ (fun q => some (.inl q)) _ (fun _ _ _ _ _ => rfl)
  intro inp ans b
  obtain ⟨b',bs,e⟩ := List.exists_cons_of_ne_nil hi
  simp [branch, Cfg.workTapeSymbols, wordsCfg, tapeOfList_zero, e, idle]

theorem Words.empty (a : Words m x s t l) (i : Fin k) (p : MultiTapePTM k Bool R O)
    (hi : s i = []) : Words (branch i p m) x s t l := by
  apply a.branchAux _ (fun q => some (.inr q)) _ (fun _ _ _ _ _ => rfl)
  intro inp ans b
  simp [branch, Cfg.workTapeSymbols, wordsCfg, tapeOfList_zero, hi, idle]

theorem Words.bitTrue {m : MultiTapePTM k Bool S Empty} (a : Words m x s t l)
    (i : Fin k) (p : MultiTapePTM k Bool R Empty) (hi : (s i).head? = some true) :
    Words (branchBit i m p) x s t l := by
  apply a.branchAux _ (fun q => some (.inl q)) _ (fun _ _ _ _ _ => rfl)
  intro inp ans b
  simp [branchBit, Cfg.workTapeSymbols, wordsCfg, tapeOfList_zero, hi, idle]

theorem Words.bitFalse {m : MultiTapePTM k Bool S Empty} (a : Words m x s t l)
    (i : Fin k) (p : MultiTapePTM k Bool R Empty) (hi : (s i).head? ≠ some true) :
    Words (branchBit i p m) x s t l := by
  apply a.branchAux _ (fun q => some (.inr q)) _ (fun _ _ _ _ _ => rfl)
  intro inp ans b
  simp [branchBit, Cfg.workTapeSymbols, wordsCfg, tapeOfList_zero, hi, idle]

/-- Transfer a full traversal of the loop body to the blank test. -/
theorem Spends.repeatRound {a d : C k S O x} (h : Spends m a d l) (i : Fin k) :
    Spends (repeatUntilBlank i m) (runConfig a) (runConfig d) l := by
  apply h.map
  rintro c _ ⟨q,b,r,hs,rfl⟩
  refine ⟨.inl q,b,r,by simp [runConfig, Cfg.mapState, hs],?_⟩
  change next _ (runAction
    (m.tr q c.tapes.inputSymbol c.tapes.workTapeSymbols c.answerSymbols b)) _ = _
  cases m.tr q c.tapes.inputSymbol c.tapes.workTapeSymbols c.answerSymbols b <;> rfl

theorem Words.lastRound (a : Words m x s t l) (i : Fin k) (hi : t i = []) :
    Words (repeatUntilBlank i m) x s t l := by
  intro ch hc
  obtain ⟨ch',hc',ha⟩ := a ch hc
  have step : Step (repeatUntilBlank i m) ⟨wordsCfg x (some (.inr ())) t [],ch'⟩
      ⟨wordsCfg x none t [],ch'⟩ := by
    apply idle_step
    intro inp ans b
    simp [repeatUntilBlank, checkAction, Cfg.workTapeSymbols, wordsCfg, tapeOfList_zero, hi]
  exact ⟨_,hc',((ha.repeatRound i).trans ⟨1,le_rfl,.cons step (.nil _)⟩).mono
    (Nat.le_succ l)⟩

theorem Words.nextRound (a : Words m x s t l) {i : Fin k} (hi : t i ≠ [])
    (b : Words (repeatUntilBlank i m) x t u j) :
    Words (repeatUntilBlank i m) x s u (l+j) := by
  intro ch hc
  obtain ⟨ch',hc',ha⟩ := a ch hc
  obtain ⟨ch'',hc'',n,hn,hb⟩ := b ch' hc'
  have step : Step (repeatUntilBlank i m) ⟨wordsCfg x (some (.inr ())) t [],ch'⟩
      ⟨wordsCfg x (some (.inl m.initial)) t [],ch'⟩ := by
    apply idle_step
    intro inp ans b'
    obtain ⟨v,vs,e⟩ := List.exists_cons_of_ne_nil hi
    simp [repeatUntilBlank, checkAction, Cfg.workTapeSymbols, wordsCfg, tapeOfList_zero, e]
  exact ⟨_,hc'',(ha.repeatRound i).trans ⟨n+1,by omega,.cons step hb⟩⟩

/-- A column primitive must traverse every occupied input column before returning. -/
theorem scan_live (A : ColSpec k) (x : List Bool) (s : Store k) :
    ((colTM A).runFrom (wordsCfg x (some (colTM A).q₀) s []) (maxLen s)).state ≠ none := by
  have horig : ∀ c ∈ cols s (maxLen s), isBlank c = false := by
    intro c hc
    obtain ⟨p,hp,rfl⟩ := List.mem_map.mp hc
    exact colAt_ne_blank s (List.mem_range.mp hp)
  have hs := A.run_scan x [] [] (cols s (maxLen s)) (List.replicate (A.e + 1) blankCol)
    A.u₀ horig (by simp)
  simp only [List.nil_append, List.length_nil, length_cols, zero_add,
    CharP.cast_eq_zero] at hs
  rw [show (colTM A).q₀ = .scan A.u₀ from rfl,
    wordsCfg_eq_ccfg x _ s (show maxLen s ≤ maxLen s + (A.e + 1) by omega),
    cols_eq_append s le_rfl, hs]
  exact nofun

theorem prim (a : Prim k) (x : List Bool) (s : Store k) :
    Words (Prog.prim a).compile x s (a.apply s) (maxLen s) := by
  intro ch hc
  have hs := spends_det _ _ ch (n := 2 * (maxLen s + a.spec.e) + 3)
    (l := maxLen s) (by omega) (scan_live a.spec x s)
  rw [a.spec.colTM_runFrom, ccfg_eq_wordsCfg x none _ _ (a.result s) []] at hs
  exact ⟨_,hc,hs⟩

end SigabaNeo.Tape.Trace
