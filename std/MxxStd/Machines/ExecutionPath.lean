import SigabaNeo.Trusted.ExecutionCost
import MxxStd.Machines.OracleQuery
import MxxStd.Machines.FromPTM

/-!
# Witnesses for lower bounds on executed time

A path specifies one legal bit and, at a query, one possible reply per instruction.
It need not end at a halt. Only its prefix within the machine's clock is charged.
-/

namespace SigabaNeo.Tape
open Cslib Turing MultiTapeMachine MultiTapePTM

variable {k : ℕ} {S R O : Type} [DecidableEq O] {x : List Bool}

namespace Trace

abbrev C (k : ℕ) (S O : Type) (x : List Bool) := Config k Bool S O x

def next (cfg : C k S O x) (a : MultiTapeMachine.Action k Bool S O) (r : List Bool) :
    C k S O x :=
  match a with
  | .step act w d => cfg.step act w d
  | .query op q => cfg.receive op q r

def Step (m : MultiTapePTM k Bool S O) (u v : C k S O x) : Prop :=
  ∃ q b r, u.tapes.state = some q ∧
    next u (m.tr q u.tapes.inputSymbol u.tapes.workTapeSymbols u.answerSymbols b) r = v

inductive Walk (m : MultiTapePTM k Bool S O) : C k S O x → ℕ → C k S O x → Prop
  | nil (u) : Walk m u 0 u
  | cons {u v w n} : Step m u v → Walk m v n w → Walk m u (n+1) w

def Spends (m : MultiTapePTM k Bool S O) (u v : C k S O x) (l : ℕ) : Prop :=
  ∃ n, l ≤ n ∧ Walk m u n v

variable {m : MultiTapePTM k Bool S O} {u v w : C k S O x} {n l j : ℕ}

theorem Walk.trans (h : Walk m u n v) (h' : Walk m v j w) : Walk m u (n+j) w := by
  induction h with
  | nil => simpa using h'
  | cons hs _ ih => rw [Nat.succ_add]; exact .cons hs (ih h')

theorem Walk.map {O' : Type} [DecidableEq O'] {m' : MultiTapePTM k Bool R O'}
    (h : Walk m u n v) (f : C k S O x → C k R O' x)
    (hf : ∀ a b, Step m a b → Step m' (f a) (f b)) : Walk m' (f u) n (f v) := by
  induction h with
  | nil => exact .nil _
  | cons hs _ ih => exact .cons (hf _ _ hs) ih

theorem Spends.trans (h : Spends m u v l) (h' : Spends m v w j) : Spends m u w (l+j) := by
  obtain ⟨a, ha, p⟩ := h
  obtain ⟨b, hb, q⟩ := h'
  exact ⟨_, Nat.add_le_add ha hb, p.trans q⟩

theorem Spends.mono (h : Spends m u v l) (hj : j ≤ l) : Spends m u v j := by
  obtain ⟨n, hn, p⟩ := h
  exact ⟨n, hj.trans hn, p⟩

theorem Spends.map {O' : Type} [DecidableEq O'] {m' : MultiTapePTM k Bool R O'}
    (h : Spends m u v l) (f : C k S O x → C k R O' x)
    (hf : ∀ a b, Step m a b → Step m' (f a) (f b)) : Spends m' (f u) (f v) l := by
  obtain ⟨n, hn, p⟩ := h
  exact ⟨_, hn, p.map f hf⟩

theorem Spends.left (h : Spends m u v l) (second : MultiTapePTM k Bool R O) :
    Spends (m.seq second) (Sequential.left second u) (Sequential.left second v) l := by
  apply h.map
  rintro a _ ⟨q, b, r, hs, rfl⟩
  refine ⟨.inl q, b, r, by simp [Sequential.left, Cfg.mapState, hs], ?_⟩
  change next _ (Sequential.leftAction second.initial
    (m.tr q a.tapes.inputSymbol a.tapes.workTapeSymbols a.answerSymbols b)) _ = _
  cases m.tr q a.tapes.inputSymbol a.tapes.workTapeSymbols a.answerSymbols b <;> rfl

theorem Spends.right (h : Spends m u v l) (first : MultiTapePTM k Bool R O) :
    Spends (first.seq m) (Sequential.right u) (Sequential.right v) l := by
  apply h.map
  rintro a _ ⟨q, b, r, hs, rfl⟩
  refine ⟨.inr q, b, r, by simp [Sequential.right, Cfg.mapState, hs], ?_⟩
  change next _ (Sequential.rightAction
    (m.tr q a.tapes.inputSymbol a.tapes.workTapeSymbols a.answerSymbols b)) _ = _
  cases m.tr q a.tapes.inputSymbol a.tapes.workTapeSymbols a.answerSymbols b <;> rfl

theorem Spends.lift {E : Type} [IsEmpty E] [DecidableEq E] {p : MultiTapePTM k Bool S E}
    {a d : C k S E x} (h : Spends p a d l) (ch : O → Channel Bool) :
    Spends (liftClosed p) (withChannels ch a) (withChannels ch d) l := by
  apply h.map
  rintro u _ ⟨q, b, r, hs, rfl⟩
  refine ⟨q, b, r, hs, ?_⟩
  have he : (isEmptyElim : E → Option Bool) = u.answerSymbols := funext isEmptyElim
  simp only [liftClosed, withChannels, he]
  cases p.tr q u.tapes.inputSymbol u.tapes.workTapeSymbols u.answerSymbols b with
  | query o => exact isEmptyElim o
  | step =>
    refine Config.ext rfl ?_
    funext o
    simp [next, Config.step]

theorem Spends.toFin {p : MultiTapePTM k Bool S Empty} {a d : C k S Empty x}
    (h : Spends p a d l) (e : S ≃ Fin n) :
    Spends (ptmToFin p e) (ptmConfig e a) (ptmConfig e d) l := by
  apply h.map
  rintro u _ ⟨q, b, r, hs, rfl⟩
  refine ⟨e q, b, r, by simp [ptmConfig, Cfg.mapState, hs], ?_⟩
  have he : (fun o : Empty => (o.elim : Option Bool)) = u.answerSymbols := funext isEmptyElim
  change next _ (ptmAction e (p.tr (e.symm (e q)) u.tapes.inputSymbol
    u.tapes.workTapeSymbols (fun o => o.elim) b)) _ = _
  rw [e.symm_apply_apply, he]
  cases p.tr q u.tapes.inputSymbol u.tapes.workTapeSymbols u.answerSymbols b with
  | query o => exact o.elim
  | step => exact Config.ext rfl (funext fun i => i.elim0)

section Budget

variable {ops : ℕ} {c : Fin ops × List Bool → ℕ} {B : ℕ} {α : Type}
abbrev Script (ops : ℕ) := ProbOracleComp (fun _ : Fin ops × List Bool ↦ List Bool)

theorem afterCoin {f : Bool → Script ops α}
    (h : Machine.PathCostLe c (ProbOracleComp.sample (ProbComp.uniform Bool) >>= f) B)
    (b : Bool) : 1 ≤ B ∧ Machine.PathCostLe c (f b) (B-1) := by
  rw [Machine.PathCostLe, ProbComp.uniform, ProbOracleComp.sample_map, bind_map_left] at h
  let n := Fintype.card Bool - 1
  have hn : n + 1 = Fintype.card Bool := Nat.sub_add_cancel Fintype.card_pos
  change OracleComp.IsCostBounded _ (PFunctor.FreeM.liftBind (Sum.inl n)
    (fun i => f ((Fintype.equivFin Bool).symm (Fin.cast hn i)))) B at h
  obtain ⟨h₁,h₂⟩ := OracleComp.IsCostBounded.liftBind_iff.mp h
  refine ⟨h₁, ?_⟩
  have hi := h₂ (Fin.cast hn.symm ((Fintype.equivFin Bool) b))
  have he : Fin.cast hn (Fin.cast hn.symm ((Fintype.equivFin Bool) b)) =
      (Fintype.equivFin Bool) b := Fin.ext rfl
  rw [he, Equiv.symm_apply_apply] at hi
  exact hi

theorem afterReply {f : List Bool → Script ops α} {q : Fin ops × List Bool}
    (h : Machine.PathCostLe c (ProbOracleComp.query q >>= f) B) (r : List Bool) :
    c q ≤ B ∧ Machine.PathCostLe c (f r) (B - c q) := by
  change Machine.PathCostLe c (PFunctor.FreeM.liftBind (Sum.inr q) (fun r => f r)) B at h
  obtain ⟨h₁,h₂⟩ := OracleComp.IsCostBounded.liftBind_iff.mp h
  exact ⟨h₁,h₂ r⟩

theorem Walk.le_budget {p : MultiTapePTM k Bool S (Fin ops)} {a d : C k S (Fin ops) x}
    (h : Walk p a n d) {fuel : ℕ}
    (hb : Machine.PathCostLe c (p.runFrom (ProbOracleComp.sample (ProbComp.uniform Bool))
      (fun op w ↦ ProbOracleComp.query (op, w)) fuel a) B) : min fuel n ≤ B := by
  induction h generalizing fuel B with
  | nil => simp
  | @cons a v w n hs _ ih =>
    cases fuel with
    | zero => simp
    | succ t =>
      obtain ⟨q,b,r,hq,rfl⟩ := hs
      rw [MultiTapePTM.runFrom_succ, hq] at hb
      obtain ⟨h₁,h₂⟩ := afterCoin hb b
      have hi : min t n ≤ B - 1 := by
        apply ih
        cases ht : p.tr q a.tapes.inputSymbol a.tapes.workTapeSymbols a.answerSymbols b with
        | step => rw [ht] at h₂; exact h₂
        | query => rw [ht] at h₂; exact (afterReply h₂ r).2.mono (Nat.sub_le ..)
      omega

theorem Spends.ofPTMOps {p : MultiTapePTM k Bool S (Fin ops)} [Fintype S]
    {d : C k S (Fin ops) x} (h : Spends p (p.initialConfig x) d l)
    (t : ℕ) (c : Fin ops × List Bool → ℕ) :
    min t l ≤ (Machine.ofPTMOps p t).pathCost c := by
  obtain ⟨n, hn, hw⟩ := h
  have hb := (Machine.ofPTMOps p t).pathCost_spec c x
  unfold Machine.ofPTMOps at hb
  simp only [ptmRename_runOracle] at hb
  exact (min_le_min le_rfl hn).trans (hw.le_budget (fuel := t) hb)

theorem Spends.machine {A : Machine ops} {d : C A.tapes (Fin A.states) (Fin ops) x}
    (h : Spends A.machine (A.machine.initialConfig x) d l) (c : Fin ops × List Bool → ℕ) :
    min A.time l ≤ A.pathCost c := by
  obtain ⟨n, hn, hw⟩ := h
  exact (min_le_min le_rfl hn).trans (hw.le_budget (fuel := A.time) (A.pathCost_spec c x))

end Budget

end Trace
end SigabaNeo.Tape

namespace SigabaNeo.Tape.Trace
open Cslib Turing MultiTapeMachine MultiTapePTM
variable {k : ℕ} {S O : Type} [DecidableEq O] {x : List Bool}

/-- If a deterministic run is still live after `l` instructions, it took at least
that many steps. This also works if the witness ends at a later halt. -/
theorem spends_det (tm : MultiTapeTM k Bool S) (a : Cfg k Bool S x)
    (ch : O → Channel Bool) {l n : ℕ} (hle : l ≤ n) (hlive : (tm.runFrom a l).state ≠ none) :
    Spends (ofDeterministic tm) ⟨a,ch⟩ ⟨tm.runFrom a n,ch⟩ l := by
  induction n generalizing a l with
  | zero =>
    have : l = 0 := by omega
    subst l
    exact ⟨_, le_rfl, .nil _⟩
  | succ n ih =>
    cases hs : a.state with
    | none =>
      exact False.elim (hlive ((congrArg Cfg.state
        (show tm.runFrom a l = a from Function.iterate_fixed
          (MultiTapeTM.step_of_halt hs) _)).trans hs))
    | some q =>
      have step : Step (ofDeterministic tm) (x := x) ⟨a,ch⟩ ⟨tm.step a,ch⟩ := by
        refine ⟨q, false, [], hs, ?_⟩
        rw [MultiTapeTM.step_of_state hs]
        simp [next, ofDeterministic, Config.step]
      rw [show tm.runFrom a (n+1) = tm.runFrom (tm.step a) n from
        Function.iterate_succ_apply ..]
      cases l with
      | zero =>
        by_cases h : (tm.step a).state = none
        · rw [show tm.runFrom (tm.step a) n = tm.step a from
            Function.iterate_fixed (MultiTapeTM.step_of_halt h) _]
          exact ⟨1, by omega, .cons step (.nil _)⟩
        obtain ⟨j,_,hp⟩ := ih (tm.step a) (l := 0) (by omega) h
        exact ⟨_, Nat.zero_le _, .cons step hp⟩
      | succ l =>
        rw [show tm.runFrom a (l+1) = tm.runFrom (tm.step a) l from
          Function.iterate_succ_apply ..] at hlive
        obtain ⟨j,hj,hp⟩ := ih (tm.step a) (l := l) (by omega) hlive
        exact ⟨_, Nat.succ_le_succ hj, .cons step hp⟩

/-- Every execution with positive probability witnesses a legal path. -/
theorem spends_support {σ : Type} {st : σ}
    {o : O × List Bool → StateT σ PMF (List Bool)} {m : MultiTapePTM k Bool S O}
    {fuel : ℕ} {a : C k S O x} {d : C k S O x × σ}
    (hd : d ∈ (ProbOracleComp.runWith o (m.runOracleConfigFrom fuel a) st).support) :
    Spends m a d.1 0 := by
  induction fuel generalizing st a with
  | zero =>
    simp [runOracleConfigFrom, MultiTapePTM.runConfigFrom, MultiTapeMachine.runConfigFrom,
      ProbOracleComp.runWith_pure] at hd
    subst d
    exact ⟨_, le_rfl, .nil _⟩
  | succ n ih =>
    cases hs : a.tapes.state with
    | none =>
      simp [runOracleConfigFrom, MultiTapePTM.runConfigFrom, MultiTapeMachine.runConfigFrom,
        hs, ProbOracleComp.runWith_pure] at hd
      subst d
      exact ⟨_, le_rfl, .nil _⟩
    | some q =>
      simp only [runOracleConfigFrom, MultiTapePTM.runConfigFrom,
        MultiTapeMachine.runConfigFrom, hs, bind_map_left,
        ProbOracleComp.runWith_sample_bind, PMF.mem_support_bind_iff] at hd
      obtain ⟨b,_,hd⟩ := hd
      cases ht : m.tr q a.tapes.inputSymbol a.tapes.workTapeSymbols a.answerSymbols b with
      | step act w e =>
        rw [ht] at hd
        obtain ⟨_,_,hp⟩ := ih (st := st) (a := a.step act w e) hd
        exact ⟨_, Nat.zero_le _, .cons ⟨q,b,[],hs,by rw [ht]; rfl⟩ hp⟩
      | query op s =>
        rw [ht] at hd
        simp only [ProbOracleComp.runWith_bind, ProbOracleComp.runWith_query,
          PMF.mem_support_bind_iff] at hd
        obtain ⟨⟨r, st'⟩,_,hd⟩ := hd
        obtain ⟨_,_,hp⟩ := ih (st := st') (a := a.receive op s r) hd
        exact ⟨_, Nat.zero_le _, .cons ⟨q,b,r,hs,by rw [ht]; rfl⟩ hp⟩

end SigabaNeo.Tape.Trace
