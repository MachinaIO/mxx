import MxxStd.Machines.Prog.SweepBound
import MxxStd.Machines.OracleQuery

/-!
# Compiling one bounded query between two randomized programs

A bounded loader and a length cap on the oracle answer let one clock work
for arbitrary input and answer words. The run theorem keeps the oracle state.
The cost theorem covers all queries of the compiled machine, even on inputs
outside the domain of the algorithm.
-/

namespace SigabaNeo.Tape
open Cslib Turing MultiTapeMachine MultiTapePTM

/-- The first program builds a request and retains its query word on `key`.
The second program receives the answer on `ports 0` and emits `output`. -/
structure SingleQuery (k ops : ℕ) where
  op : Fin ops
  ports : Fin 3 ↪ Fin k
  input : Fin k
  output : Fin k
  key : Fin k
  cap : ℕ
  width : ℕ
  limit : ℕ
  /-- Additional sweeps certified for the post-query arithmetic. -/
  extra : ℕ
  before : Prog k
  after : Prog k

namespace SingleQuery
variable {k ops : ℕ} (p : SingleQuery k ops)
noncomputable section

abbrev Script (ops : ℕ) := ProbOracleComp (fun _ : Fin ops × List Bool ↦ List Bool)

def start (x : List Bool) := inputStore p.input (x.take (p.cap+1))

def ask (s : Store k) : Script ops (Store k) :=
  (fun a ↦ Function.update s (p.ports 0) a) <$>
    (List.take p.limit <$> ProbOracleComp.query (p.op, (s p.key).take p.width))

def script (x : List Bool) : Script ops (Store k) :=
  (ProbOracleComp.sample (p.before.denote (p.start x)) >>= p.ask) >>=
    fun s ↦ ProbOracleComp.sample (p.after.denote s)

structure Valid : Prop where
  first : p.before.Checked 0
  second : p.after.WF
  sweeps : p.after.SweepBound p.extra
  request : ∀ x, ∀ s ∈ (p.before.law (p.start x)).support,
    (s p.key).length = p.width ∧ s (p.ports 0) = [] ∧
    s (p.ports 1) = MultiTapeTM.frame (s p.key) ++ List.replicate p.limit true ∧
    s (p.ports 2) = []

def front :=
  (ofDeterministic (loadBTM p.input p.cap) : MultiTapePTM k Bool _ Empty).seq p.before.compile

def back :=
  p.after.compile.seq (ofDeterministic (emitTM p.output))

def raw :=
  ((liftClosed p.front).seq (queryPhase p.op true p.ports)).seq (liftClosed p.back)

def space := p.cap+1+p.before.size
def frontTime := (2*(p.cap+1)+2) + p.before.size * (2*p.space+5)
def queryTime := 4*p.width + 3*p.limit + 12
def backTime :=
  (p.after.size+p.extra) * (2*(p.space+p.limit+p.after.size)+5)
    + (2*(p.space+p.limit+p.after.size)+2)
def clock := p.frontTime+p.queryTime+p.backTime

private theorem front_runs (h : p.Valid) (x : List Bool) :
    (liftClosed (O := Fin ops) p.front).RunsWords x (fun _ ↦ []) [] p.frontTime
      (ProbOracleComp.sample (p.before.denote (p.start x))) id (fun _ ↦ []) := by
  have hx : (x.take (p.cap+1)).length ≤ p.cap+1 := by simp
  have load : (ofDeterministic (loadBTM p.input p.cap) : MultiTapePTM k Bool _ Empty).RunsWords x
      (fun _ ↦ []) [] (2*(p.cap+1)+2)
      (ProbOracleComp.sample (pure (p.start x))) id (fun _ ↦ []) :=
    (runsWords_of_runFrom (loadBTM_runFrom p.input p.cap x _ rfl [])).mono
      (by have := min_le_right x.length (p.cap+1); omega)
  have hr := RunsWords.seqStore load (B := p.before.denote)
    (t₂ := p.before.size * (2*p.space+5)) (fun s hs ↦ by
      simp only [ProbComp.eval_pure, PMF.support_pure, Set.mem_singleton_iff] at hs
      subst s
      have fit : Fits (p.start x) (fun _ ↦ p.cap+1) := by
        intro i
        simp [start,inputStore,Function.update_apply]; split <;> simp
      exact (Prog.compile_runsWordsT _ h.first.wf x _ _ [] fit).mono
        (Prog.SweepBound.straight h.first (p.cap+1) _ (fun _ ↦ le_rfl)).1)
  rw [pure_bind] at hr
  exact RunsWords.ofClosed hr

private theorem back_runs (h : p.Valid) (x : List Bool) (s : Store k)
    (hs : Fits s (fun _ ↦ p.space+p.limit)) :
    (liftClosed (O := Fin ops) p.back).RunsWords x s [] p.backTime
      (ProbOracleComp.sample (p.after.denote s)) id (fun t ↦ t p.output) := by
  have bound := h.sweeps (p.space+p.limit) (fun _ ↦ p.space+p.limit)
    (fun _ ↦ le_rfl)
  have hr := (Prog.compile_runsWordsT _ h.second x _ _ [] hs).mono bound.1
  have he := hr.seq_bind (t₂ := 2*(p.space+p.limit+p.after.size)+2)
    (prog₂ := fun a ↦ pure a) (ws₂ := fun _ ↦ id) (emit₂ := fun _ b ↦ b p.output)
    (fun a b hab ↦ by simpa using hab)
    (fun a _ _ _ _ ha ↦ by
      have hb := (Prog.lenBoundT_spec p.after _ _ hs a
        (mem_support_of_runWith_sample ha) p.output).trans (bound.2 p.output)
      exact (runsWords_of_runFrom_emit (e := fun b ↦ b p.output)
        (emitTM_runFrom p.output x a ([] ++ []))).mono (by omega))
  have he' := he.of_map Prod.snd id (fun a ↦ a p.output)
  apply RunsWords.ofClosed
  exact he'.congr fun _ _ _ ↦ by simp

private theorem after_query (h : p.Valid) (x : List Bool) {σ : Type}
    {oracle : Fin ops × List Bool → StateT σ PMF (List Bool)} {st st' : σ} {a : Store k}
    (ha : (a,st') ∈ (ProbOracleComp.runWith oracle
      (ProbOracleComp.sample (p.before.denote (p.start x)) >>= p.ask) st).support) :
    Fits a (fun _ ↦ p.space+p.limit) := by
  rw [ProbOracleComp.runWith_sample_bind, PMF.mem_support_bind_iff] at ha
  obtain ⟨s, hs, ha⟩ := ha
  have hi : Fits (p.start x) (fun _ ↦ p.cap+1) := by
    intro i
    simp [start,inputStore,Function.update_apply]; split <;> simp
  have hb (i : Fin k) : (s i).length ≤ p.space :=
    (Prog.lenBoundT_spec p.before _ _ hi s hs i).trans
      ((h.first.loops.resources _ (p.cap+1) _ (fun _ ↦ le_rfl)).2 i)
  rw [ask, ProbOracleComp.runWith_map, ProbOracleComp.runWith_map, PMF.map_comp,
    PMF.mem_support_map_iff] at ha
  obtain ⟨⟨v,t⟩, -, he⟩ := ha
  cases he
  intro i
  simp only [Function.update_apply]
  split
  · simp
  · exact (hb i).trans (Nat.le_add_right ..)

/-- A joint run certificate, with no restriction on the input or oracle. -/
theorem runs (h : p.Valid) (x : List Bool) :
    p.raw.RunsWords x (fun _ ↦ []) [] p.clock (p.script x) id (fun t ↦ t p.output) := by
  have hq := SigabaNeo.RunsWords.seqStoreO (p.front_runs h x) (Q := p.ask)
    (M₂ := queryPhase p.op true p.ports) (t₂ := p.queryTime) (fun s σ o st st' hs ↦ by
      rw [ProbOracleComp.runWith_sample, PMF.mem_support_map_iff] at hs
      obtain ⟨t, ht, he⟩ := hs
      cases he
      obtain ⟨len,h0,h1,h2⟩ := h.request x s ht
      have hr := runsWords_queryPhase p.op true p.ports x s (s p.key) p.limit h0 h1 h2 []
      rw [len] at hr
      rw [ask,List.take_of_length_le len.le]
      exact hr)
  have hr := hq.seq_bind (second := liftClosed (O := Fin ops) p.back) (t₂ := p.backTime)
    (prog₂ := fun a ↦ ProbOracleComp.sample (p.after.denote a)) (ws₂ := fun _ ↦ id)
    (emit₂ := fun _ b ↦ b p.output) (fun a b hab ↦ by simpa using hab)
    (fun a _ _ _ _ ha ↦ p.back_runs h x a (p.after_query h x ha))
  have hm := hr.of_map Prod.snd id (fun a ↦ a p.output)
  exact hm.congr fun _ _ _ ↦ by simp [script, map_bind, Functor.map_map]

private abbrev stateOf {S : Type} (_ : MultiTapePTM k Bool S (Fin ops)) := S

/-- Rename the finite state type into the trusted machine format. -/
def machine : Machine ops :=
  @Machine.ofPTMOps _ _ _ (Fintype.ofFinite _) p.raw p.clock

theorem run (h : p.Valid) (x : List Bool) {σ : Type}
    (oracle : Fin ops × List Bool → StateT σ PMF (List Bool)) (st : σ) :
    p.machine.runWith oracle x st =
      ((p.before.law (p.start x)).bind fun s ↦
        (oracle (p.op, (s p.key).take p.width) st).bind fun r ↦
          ((p.after.law (Function.update s (p.ports 0) (r.1.take p.limit))).map
            (fun t ↦ t p.output)).map (fun w ↦ (w,r.2))) := by
  let _ : Fintype (stateOf p.raw) := Fintype.ofFinite _
  unfold machine
  rw [Machine.runWith_ofPTMOps_of_runsWords (p.runs h x) le_rfl]
  simp only [script, ProbOracleComp.runWith_bind, ProbOracleComp.runWith_sample, ask,
    ProbOracleComp.runWith_map, ProbOracleComp.runWith_query, PMF.map_bind, PMF.bind_bind,
    PMF.bind_map, PMF.map_comp, Function.comp_def, Prog.law]
  rfl

theorem oracleCost (h : p.Valid) (c : Fin ops × List Bool → ℕ) (B : ℕ)
    (hc : ∀ w : List Bool, w.length ≤ p.width → c (p.op,w) ≤ B) :
    p.machine.oracleCost c ≤ B := by
  let _ : Fintype (stateOf p.raw) := Fintype.ofFinite _
  unfold machine
  apply Machine.oracleCost_ofPTMOps_le
  intro x
  refine ⟨_,_,_,_,_,p.runs h x, le_rfl, ?_⟩
  unfold script
  refine OracleComp.IsCostBounded.mono (n := 0 + B + 0)
    (((ProbOracleComp.isCostBounded_sample c _).bind fun s ↦ ?_).bind
      fun t ↦ ProbOracleComp.isCostBounded_sample c _) (by simp)
  unfold ask
  apply (OracleComp.isCostBounded_map_iff _ _ _).2
  apply (OracleComp.isCostBounded_map_iff _ _ _).2
  exact (ProbOracleComp.isCostBounded_query c _).mono (hc _ (by simp))

def portStates (op : Fin ops) (ports : Fin 3 ↪ Fin k) : ℕ :=
  (fun {S : Type} (_ : MultiTapePTM k Bool S (Fin ops)) ↦ Nat.card S)
    (queryPhase op true ports)

theorem states :
    p.machine.states = ((p.cap+2+1+p.before.size)+portStates p.op p.ports)+(p.after.size+2) := by
  show @Fintype.card _ (Fintype.ofFinite _) = _
  rw [Fintype.card_eq_nat_card, Nat.card_sum, Nat.card_sum, Nat.card_sum,
    Nat.card_eq_fintype_card (α := Option (Fin (p.cap+2))), Fintype.card_option, Fintype.card_fin,
    Nat.card_eq_fintype_card (α := p.before.State), Prog.card_state,
    Nat.card_eq_fintype_card (α := p.after.State ⊕ Bool), Fintype.card_sum, Fintype.card_bool,
    Prog.card_state]
  rfl

end
end SingleQuery
end SigabaNeo.Tape
