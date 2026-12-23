import MxxStd.Machines.Inline.OfPTMOps
import MxxStd.Machines.Prog.Compile
import CslibFrontier.Computability.Machines.Turing.MultiTape.Probabilistic.QueryTake

/-!
# Oracle machines from closed phases and query phases

Building blocks for machines with oracle channels (`Machine ops`), in the word-configuration
specifications of cslib-frontier (`MultiTapePTM.RunsWords`), which keep the joint law with the
state of any stateful oracle:

* `RunsWords.ofClosed`: a closed fair-coin phase (no channels, such as a compiled tape program
  `SigabaNeo.Tape.Prog.compile`) keeps its specification as a phase of a machine with channels
  (`liftClosed`), whatever the channels hold.
* `RunsWords.seqStoreO`: sequencing two phases on stores of words.
* `queryPhase op e mark`: a query phase on three tapes `e 0` (the answer), `e 1` (the request),
  `e 2` (a flag) of a larger machine: from the request `frame q ++ replicate limit true` it queries
  channel `op` on `q` once and writes the first `limit` bits of the answer (`runsWords_queryPhase`,
  `4 |q| + 3 limit + 12` steps).
* `Machine.runWith_ofPTMOps_of_runsWords`: the law of a machine from the specification of its run
  from blank tapes.
* `Machine.oracleCost_ofPTMOps_ofClosed`: a machine built from a closed machine makes no query.
-/

namespace SigabaNeo

open Cslib Turing MultiTapeMachine MultiTapePTM

variable {k : ℕ} {S O : Type} [DecidableEq O]

/-! ### Closed phases inside machines with channels -/

section Closed

variable {E : Type} [IsEmpty E] [DecidableEq E]

/-- A machine without channels (`E` is empty: `Empty`, or `Fin 0` for a `Machine`) as a machine
with the channels `O`, which it never writes nor reads. -/
def liftClosed (m : MultiTapePTM k Bool S E) : MultiTapePTM k Bool S O where
  initial := m.initial
  tr state symbol work _ bit := match m.tr state symbol work isEmptyElim bit with
    | .step action _ _ => .step action (fun _ => none) (fun _ => 0)
    | .query o _ => isEmptyElim o

/-- The closed run of a machine without channels, from a configuration. -/
noncomputable def closedRunFrom (m : MultiTapePTM k Bool S E) {x : List Bool} (fuel : ℕ)
    (c : Config k Bool S E x) : ProbComp (Config k Bool S E x) :=
  MultiTapeMachine.runConfigFrom m (fun choices => choices <$> ProbComp.uniform Bool)
    (fun o _ => isEmptyElim o) fuel c

/-- The oracle run of a machine without channels samples its closed run. -/
theorem runOracleConfigFrom_closed (m : MultiTapePTM k Bool S E) {x : List Bool} (fuel : ℕ)
    (c : Config k Bool S E x) :
    m.runOracleConfigFrom fuel c = ProbOracleComp.sample (closedRunFrom m fuel c) := by
  unfold runOracleConfigFrom MultiTapePTM.runConfigFrom closedRunFrom
  conv_rhs => rw [ProbOracleComp.sample, MultiTapeMachine.interpret_runConfigFrom]
  congr 1
  funext o
  exact isEmptyElim o

/-- A configuration of a closed machine, with the channels `ch`. -/
def withChannels {x : List Bool} (ch : O → Channel Bool) (c : Config k Bool S E x) :
    Config k Bool S O x where
  tapes := c.tapes
  channels := ch

/-- The oracle run of `ofClosed m` from a configuration samples the closed run of `m`; the
channels never change. -/
theorem runOracleConfigFrom_ofClosed (m : MultiTapePTM k Bool S E) {x : List Bool}
    (ch : O → Channel Bool) (fuel : ℕ) (c : Config k Bool S E x) :
    (liftClosed (O := O) m).runOracleConfigFrom fuel (withChannels ch c) =
      withChannels ch <$> ProbOracleComp.sample (closedRunFrom m fuel c) := by
  have hsim := MultiTapeMachine.runConfigFrom_map m (liftClosed (O := O) m)
    (fun choices => choices <$> ProbOracleComp.sample
      (spec := fun _ : O × List Bool => List Bool) (ProbComp.uniform Bool))
    (fun choices => choices <$> ProbOracleComp.sample (ProbComp.uniform Bool))
    (fun o _ => isEmptyElim o) (fun op word => ProbOracleComp.query (op, word)) (withChannels ch)
    (fun cfg => by
      cases hs : cfg.tapes.state with
      | none => simp [MultiTapeMachine.runConfigFrom, withChannels, hs]
      | some state =>
        have hanswer : cfg.answerSymbols = isEmptyElim := funext fun o => isEmptyElim o
        simp only [MultiTapeMachine.runConfigFrom, withChannels, hs, hanswer, bind_map_left,
          map_bind]
        congr 1 with bit : 1
        cases htr : m.tr state cfg.tapes.inputSymbol cfg.tapes.workTapeSymbols isEmptyElim
            bit with
        | step action symbol move =>
          simp only [liftClosed, htr, map_pure]
          congr 1
          refine Config.ext rfl ?_
          funext o
          simp only [Config.step, Option.toList_none, List.append_nil, SignType.coe_zero,
            add_zero]
          rfl
        | query o _ => exact isEmptyElim o)
    fuel c
  unfold runOracleConfigFrom MultiTapePTM.runConfigFrom
  rw [hsim]
  congr 1
  unfold closedRunFrom
  conv_rhs => rw [ProbOracleComp.sample, MultiTapeMachine.interpret_runConfigFrom]
  congr 1
  funext o
  exact isEmptyElim o

/-- **A closed phase inside a machine with channels**: `ofClosed m` realizes the specification
of `m`, against every stateful oracle (which it never calls), whatever its channels hold. -/
theorem RunsWords.ofClosed {m : MultiTapePTM k Bool S E} {x : List Bool}
    {ws₀ : Fin k → List Bool} {out₀ : List Bool} {t : ℕ} {α : Type} {A : ProbComp α}
    {ws₁ : α → Fin k → List Bool} {emit : α → List Bool}
    (h : m.RunsWords x ws₀ out₀ t (ProbOracleComp.sample A) ws₁ emit) :
    (liftClosed (O := O) m).RunsWords x ws₀ out₀ t (ProbOracleComp.sample A) ws₁ emit := by
  intro σ oracle s cfg htapes hbuf
  let c₀ : Config k Bool S E x := { tapes := cfg.tapes }
  have hcfg : cfg = withChannels cfg.channels c₀ := rfl
  have hclosed := (h Unit (fun q => isEmptyElim q.1) () c₀ htapes (fun o => isEmptyElim o)).1
  rw [runOracleConfigFrom_closed, ProbOracleComp.runWith_sample,
    ProbOracleComp.runWith_sample, PMF.map_comp, PMF.map_comp] at hclosed
  have hT : (ProbComp.eval (closedRunFrom m t c₀)).map (fun c => c.tapes) =
      (ProbComp.eval A).map (fun a => wordsCfg x none (ws₁ a) (out₀ ++ emit a)) := by
    have := congrArg (PMF.map Prod.fst) hclosed
    simp only [PMF.map_comp] at this
    exact this
  have hrun : ProbOracleComp.runWith oracle
      ((liftClosed (O := O) m).runOracleConfigFrom t cfg) s =
      (ProbComp.eval (closedRunFrom m t c₀)).map (fun c => (withChannels cfg.channels c, s)) := by
    rw [hcfg, runOracleConfigFrom_ofClosed, ProbOracleComp.runWith_map,
      ProbOracleComp.runWith_sample, PMF.map_comp]
    rfl
  refine ⟨?_, ?_⟩
  · rw [hrun, PMF.map_comp, ProbOracleComp.runWith_sample, PMF.map_comp]
    have := congrArg (PMF.map (fun c => (c, s))) hT
    simp only [PMF.map_comp] at this
    exact this
  · intro final hfinal op
    rw [hrun, PMF.support_map] at hfinal
    obtain ⟨c, -, rfl⟩ := hfinal
    exact hbuf op

end Closed

/-! ### Sequencing phases on stores -/

/-- Sequence two phases on stores of words, each realizing a program with oracle calls. -/
theorem RunsWords.seqStoreO {S₁ S₂ : Type} {M₁ : MultiTapePTM k Bool S₁ O}
    {M₂ : MultiTapePTM k Bool S₂ O} {x : List Bool} {s : Fin k → List Bool} {out₀ : List Bool}
    {t₁ t₂ : ℕ} {P : ProbOracleComp (fun _ : O × List Bool => List Bool) (Fin k → List Bool)}
    {Q : (Fin k → List Bool) → ProbOracleComp (fun _ : O × List Bool => List Bool)
      (Fin k → List Bool)}
    (h₁ : M₁.RunsWords x s out₀ t₁ P id (fun _ => []))
    (h₂ : ∀ a (σ : Type) (oracle : O × List Bool → StateT σ PMF (List Bool)) (st st' : σ),
      (a, st') ∈ (ProbOracleComp.runWith oracle P st).support →
      M₂.RunsWords x a out₀ t₂ (Q a) id (fun _ => [])) :
    (M₁.seq M₂).RunsWords x s out₀ (t₁ + t₂) (P >>= Q) id (fun _ => []) := by
  have h := (h₁.seq_bind (prog₂ := Q) (ws₂ := fun _ => id) (emit₂ := fun _ _ => [])
    (fun a b hab => by simpa using hab)
    (fun a σ oracle st st' ha => by
      rw [List.append_nil]
      exact h₂ a σ oracle st st' ha)).of_map Prod.snd id (fun _ => [])
  have heq : (Prod.snd <$> (P >>= fun a => (fun b => (a, b)) <$> Q a)) = P >>= Q := by
    simp [map_bind, Functor.map_map]
  rwa [heq] at h

/-! ### The law of a machine from the specification of its run -/

/-- **The law of a machine** whose run from blank tapes on `x` realizes `P` within `t ≤ T` steps,
emitting `emit a`: against every stateful oracle, its output and the final oracle state are
those of `P`, mapped by `emit`. -/
theorem Machine.runWith_ofPTMOps_of_runsWords {ops : ℕ} [Fintype S]
    {m : MultiTapePTM k Bool S (Fin ops)} {x : List Bool} {t T : ℕ} {α : Type}
    {P : ProbOracleComp (fun _ : Fin ops × List Bool => List Bool) α}
    {ws : α → Fin k → List Bool} {emit : α → List Bool}
    (h : m.RunsWords x (fun _ => []) [] t P ws emit) (hT : t ≤ T) {σ : Type}
    (oracle : Fin ops × List Bool → StateT σ PMF (List Bool)) (s : σ) :
    (Machine.ofPTMOps m T).runWith oracle x s =
      (ProbOracleComp.runWith oracle P s).map (fun r => (emit r.1, r.2)) := by
  rw [Machine.runWith_ofPTMOps, runOracle_eq_map, ProbOracleComp.runWith_map]
  have hinit : (m.initialConfig x).tapes = wordsCfg x (some m.initial) (fun _ => []) [] :=
    Cfg.init_eq_wordsCfg m.initial x
  have hbuf : ∀ op, ((m.initialConfig x).channels op).queryBuffer = [] := fun _ => rfl
  rw [run_interpret_runOracleConfigFrom_eq_of_halted m oracle _ hT s
    (h.halted oracle s _ hinit hbuf)]
  have hlaw := congrArg (PMF.map fun r : Cfg k Bool S x × σ => (r.1.output, r.2))
    (h σ oracle s _ hinit hbuf).1
  simp only [PMF.map_comp] at hlaw
  convert hlaw using 2
  · funext r; rfl
  · funext r; simp [wordsCfg]

/-! ### A query phase on three tapes -/

/-- **One query on tapes**: on the tapes `e 0` (the answer), `e 1` (the request) and `e 2` (a
flag) of a machine with `K` work tapes, cslib-frontier's `queryTakePTM op` reading its request
from `e 1` and writing its output on `e 0`. -/
noncomputable def queryPhase {K : ℕ} (op : O) (mark : Bool) (e : Fin 3 ↪ Fin K) :=
  ((queryTakePTM op).onWords mark).extendTapes e

theorem queryPhase_ws {K : ℕ} (e : Fin 3 ↪ Fin K) (s : Fin K → List Bool) (w a : List Bool)
    (h1 : s (e 1) = w) (h2 : s (e 2) = []) :
    (fun l => (MultiTapeTM.partialInv e l).elim (s l)
      (Function.update (Function.update (fun _ : Fin (0 + 1 + 2) => ([] : List Bool))
        (Fin.natAdd (0 + 1) (0 : Fin 2)) w) ((Fin.last 0).castAdd 2) a)) =
      Function.update s (e 0) a := by
  funext l
  rcases hl : MultiTapeTM.partialInv e l with _ | j
  · have hne : l ≠ e 0 := by
      intro hl0
      rw [hl0, MultiTapeTM.partialInv_embed] at hl
      simp at hl
    simp [hne]
  · have hej : e j = l := by
      have := MultiTapeTM.partialInv_isPartialInv e j l
      exact (this.mp hl)
    subst hej
    simp only [Option.elim_some]
    fin_cases j <;> simp [e.injective.eq_iff, Fin.ext_iff, h1, h2]

/-- The specification of a query phase: from a request `frame q ++ replicate limit true` on
`e 1` and blank tapes `e 0`, `e 2`, it queries channel `op` on `q` once and writes the first
`limit` bits of the answer on `e 0`, within `4 |q| + 3 limit + 12` steps. -/
theorem runsWords_queryPhase {K : ℕ} (op : O) (mark : Bool) (e : Fin 3 ↪ Fin K) (x : List Bool)
    (s : Fin K → List Bool) (q : List Bool) (limit : ℕ)
    (h0 : s (e 0) = []) (h1 : s (e 1) = MultiTapeTM.encPair MultiTapeTM.encBits
      MultiTapeTM.encUnary (q, limit)) (h2 : s (e 2) = []) (out₀ : List Bool) :
    (queryPhase op mark e).RunsWords x s out₀ (4 * q.length + 3 * limit + 12)
      ((fun a => Function.update s (e 0) a) <$>
        (List.take limit <$> ProbOracleComp.query (op, q))) id (fun _ => []) := by
  have hq := computesTidily_queryTakePTM op q limit
  have hl : ∀ (σ : Type) (oracle : O × List Bool → StateT σ PMF (List Bool)) (st : σ)
      (w' : List Bool) (st' : σ),
      (w', st') ∈ (ProbOracleComp.runWith oracle
        (List.take limit <$> ProbOracleComp.query (op, q)) st).support → w'.length ≤ limit := by
    intro σ oracle st w' st' hw
    rw [ProbOracleComp.runWith_map, PMF.support_map] at hw
    obtain ⟨⟨a, b⟩, -, he⟩ := hw
    cases he
    simp
  have hw := (hq.onWords_of_le (x := x) mark hl) out₀
  have hws : (fun j => s (e j)) = Function.update (fun _ => [])
      (Fin.natAdd (0 + 1) (0 : Fin 2)) (MultiTapeTM.encPair MultiTapeTM.encBits MultiTapeTM.encUnary
        (q, limit)) := by
    funext j
    fin_cases j <;> simp [Fin.ext_iff, h0, h1, h2]
  have hw' : ((queryTakePTM op).onWords mark).RunsWords x (fun j => s (e j)) out₀
      (4 * q.length + 2 * limit + 6 + limit + 6) (List.take limit <$> ProbOracleComp.query (op, q))
      (fun w' => Function.update (Function.update (fun _ => [])
        (Fin.natAdd (0 + 1) (0 : Fin 2)) (MultiTapeTM.encPair MultiTapeTM.encBits
          MultiTapeTM.encUnary (q, limit))) ((Fin.last 0).castAdd 2) w') (fun _ => []) := by
    rw [hws]; exact hw
  have hext := hw'.extendTapes e
  refine RunsWords.of_map (fun a => Function.update s (e 0) a) id (fun _ => []) ?_
  have ht : 4 * q.length + 3 * limit + 12 = 4 * q.length + 2 * limit + 6 + limit + 6 := by ring
  rw [ht]
  convert hext using 1
  · rfl
  · funext a
    exact (queryPhase_ws e s _ a h1 h2).symm

/-! ### Machines without oracles as machines with channels -/

/-- A machine without oracles as a machine with `ops` channels that it never uses. -/
def Machine.liftOps (A : Machine) (ops : ℕ) : Machine ops :=
  ⟨A.tapes, A.states, liftClosed A.machine, A.time⟩

@[simp] theorem Machine.time_liftOps (A : Machine) (ops : ℕ) : (A.liftOps ops).time = A.time :=
  rfl

@[simp] theorem Machine.tapes_liftOps (A : Machine) (ops : ℕ) :
    (A.liftOps ops).tapes = A.tapes := rfl

@[simp] theorem Machine.states_liftOps (A : Machine) (ops : ℕ) :
    (A.liftOps ops).states = A.states := rfl

theorem Machine.runOracle_liftOps (A : Machine) (ops : ℕ) (x : List Bool) :
    (A.liftOps ops).machine.runOracle (A.liftOps ops).time x =
      (fun c => c.tapes.output) <$> ProbOracleComp.sample
        (closedRunFrom A.machine A.time (A.machine.initialConfig x)) := by
  rw [runOracle_eq_map]
  have h := runOracleConfigFrom_ofClosed (O := Fin ops) A.machine (fun _ => {}) A.time
    (A.machine.initialConfig x)
  have hinit : (A.liftOps ops).machine.initialConfig x =
      withChannels (fun _ => {}) (A.machine.initialConfig x) := rfl
  simp only [Machine.time_liftOps]
  rw [hinit]
  change (fun final => final.tapes.output) <$>
    (liftClosed (O := Fin ops) A.machine).runOracleConfigFrom A.time _ = _
  rw [h, Functor.map_map]
  rfl

/-- **The law of a lifted machine**: its output is that of the machine without oracles, and the
oracle state is never changed. -/
theorem Machine.runWith_liftOps {σ : Type} (A : Machine) (ops : ℕ)
    (oracle : Fin ops × List Bool → StateT σ PMF (List Bool)) (x : List Bool) (s : σ) :
    (A.liftOps ops).runWith oracle x s = (A.run x).map (·, s) := by
  rw [Machine.runWith, Machine.runOracle_liftOps, ProbOracleComp.runWith_map,
    ProbOracleComp.runWith_sample, PMF.map_comp, Machine.run]
  have : A.machine.run (ProbComp.uniform Bool) (fun o => o.elim0) A.time x =
      (fun c => c.tapes.output) <$> closedRunFrom A.machine A.time (A.machine.initialConfig x) := by
    unfold MultiTapePTM.run MultiTapePTM.runFrom MultiTapePTM.runConfigFrom closedRunFrom
    congr 2
    funext o
    exact o.elim0
  rw [this, ProbComp.eval_map, PMF.map_comp]
  rfl

/-- A lifted deterministic machine is deterministic. -/
theorem Machine.deterministic_liftOps (A : Machine) (ops : ℕ) (h : A.Deterministic) :
    (A.liftOps ops).Deterministic := by
  intro q a w o
  simp only [Machine.liftOps, liftClosed]
  rw [h q a w isEmptyElim]

/-- A lifted machine makes no query. -/
@[simp] theorem Machine.oracleCost_liftOps (A : Machine) (ops : ℕ)
    (c : Fin ops × List Bool → ℕ) : (A.liftOps ops).oracleCost c = 0 := by
  refine Nat.eq_zero_of_le_zero (Nat.sInf_le fun x => ?_)
  show OracleComp.IsCostBounded _ _ 0
  rw [Machine.runOracle_liftOps, OracleComp.isCostBounded_map_iff]
  exact ProbOracleComp.isCostBounded_sample c _

/-- The cost of a lifted machine, whatever its queries are charged: its clock plus the description
of a machine with `ops` channels. -/
theorem Machine.costWith_liftOps (A : Machine) (ops : ℕ) (c : Fin ops × List Bool → ℕ) :
    (A.liftOps ops).costWith c =
      A.time + 6 * A.states * 3 ^ A.tapes * 3 ^ ops * Machine.entryBits A.tapes A.states ops := by
  simp [Machine.costWith, Machine.cost, Machine.descLen]

/-! ### Query budgets from laws

A program whose runs, against every scripted oracle that counts the cost of the queries, end with
a count at most `b` above the start, has the budget `b` (`isCostBounded_of_script`). Laws of
machines (`RunsWords`, `Machine.runWith`) hold against every stateful oracle, so they carry
budgets from programs to machines. -/

section Script

variable {Q α : Type}

/-- The oracle answering from a script of answers (the empty word once the script is used up),
and adding the cost of each query to a counter. -/
noncomputable def scriptOracle (cost : Q → ℕ) : Q → StateT (ℕ × List (List Bool)) PMF (List Bool) :=
  fun q st => PMF.pure (st.2.headD [], (st.1 + cost q, st.2.tail))

theorem script_mono (cost : Q → ℕ) (p : ProbOracleComp (fun _ : Q => List Bool) α) :
    ∀ (st : ℕ × List (List Bool)) r,
      r ∈ (ProbOracleComp.runWith (scriptOracle cost) p st).support → st.1 ≤ r.2.1 := by
  induction p using ProbOracleComp.induction with
  | pure a =>
    intro st r hr
    simp only [ProbOracleComp.runWith_pure, PMF.mem_support_pure_iff] at hr
    subst hr; exact le_rfl
  | sample_bind n cont ih =>
    intro st r hr
    rw [ProbOracleComp.runWith_sample_bind, PMF.mem_support_bind_iff] at hr
    obtain ⟨i, -, hr⟩ := hr
    exact ih i st r hr
  | query_bind q cont ih =>
    intro st r hr
    rw [ProbOracleComp.runWith_bind, ProbOracleComp.runWith_query, PMF.mem_support_bind_iff] at hr
    obtain ⟨a, ha, hr⟩ := hr
    simp only [scriptOracle, PMF.mem_support_pure_iff] at ha
    subst ha
    have := ih _ _ _ hr
    simp only at this
    omega

/-- Scripted runs from a larger count are shifted. -/
theorem script_shift (cost : Q → ℕ) (p : ProbOracleComp (fun _ : Q => List Bool) α) (c : ℕ) :
    ∀ (n : ℕ) (l : List (List Bool)),
      ProbOracleComp.runWith (scriptOracle cost) p (n + c, l) =
        (ProbOracleComp.runWith (scriptOracle cost) p (n, l)).map
          (fun r => (r.1, (r.2.1 + c, r.2.2))) := by
  induction p using ProbOracleComp.induction with
  | pure a => intro n l; simp
  | sample_bind m cont ih =>
    intro n l
    rw [ProbOracleComp.runWith_sample_bind, ProbOracleComp.runWith_sample_bind, PMF.map_bind]
    simp only [ih]
  | query_bind q cont ih =>
    intro n l
    rw [ProbOracleComp.runWith_bind, ProbOracleComp.runWith_query, ProbOracleComp.runWith_bind,
      ProbOracleComp.runWith_query, PMF.map_bind]
    simp only [scriptOracle, PMF.pure_bind]
    rw [show n + c + cost q = (n + cost q) + c by omega, ih]

/-- **A budget from scripted runs.** -/
theorem isCostBounded_of_script (cost : Q → ℕ) (p : ProbOracleComp (fun _ : Q => List Bool) α)
    (b : ℕ) (h : ∀ (st : ℕ × List (List Bool)) r,
      r ∈ (ProbOracleComp.runWith (scriptOracle cost) p st).support → r.2.1 ≤ st.1 + b) :
    OracleComp.IsCostBounded (Sum.elim (fun _ => 0) cost) p b := by
  induction p using ProbOracleComp.induction generalizing b with
  | pure a => exact .pure a b
  | sample_bind n cont ih =>
    rw [ProbOracleComp.sample_unifFin]
    have hc : ∀ i, OracleComp.IsCostBounded (Sum.elim (fun _ => 0) cost) (cont i) b :=
      fun i => ih i b fun st r hr => h st r (by
        rw [ProbOracleComp.runWith_sample_bind, PMF.mem_support_bind_iff]
        exact ⟨i, by simp, hr⟩)
    have := OracleComp.IsCostBounded.liftBind (cost := Sum.elim (fun _ => 0) cost)
      (spec := probOracleSpec (fun _ : Q => List Bool)) (Sum.inl n) cont b hc
    simpa using this
  | query_bind q cont ih =>
    have hq : cost q ≤ b := by
      have hsupp := (ProbOracleComp.runWith (scriptOracle cost) (cont []) (cost q, [])).support_nonempty
      obtain ⟨r, hr⟩ := hsupp
      have h1 := script_mono cost (cont []) _ r hr
      have h2 := h (0, []) r (by
        rw [ProbOracleComp.runWith_bind, ProbOracleComp.runWith_query, PMF.mem_support_bind_iff]
        exact ⟨([], (cost q, [])), by simp [scriptOracle], hr⟩)
      simp only at h1 h2
      omega
    have hc : ∀ a, OracleComp.IsCostBounded (Sum.elim (fun _ => 0) cost) (cont a) (b - cost q) :=
      fun a => ih a (b - cost q) fun st r hr => ?_
    · have := OracleComp.IsCostBounded.liftBind (cost := Sum.elim (fun _ => 0) cost)
        (spec := probOracleSpec (fun _ : Q => List Bool)) (Sum.inr q) cont (b - cost q) hc
      simp only [Sum.elim_inr, Nat.sub_add_cancel hq] at this
      exact this
    have hshift := script_shift cost (cont a) st.1 0 st.2
    simp only [zero_add] at hshift
    rw [hshift, PMF.mem_support_map_iff] at hr
    obtain ⟨r₀, hr₀, rfl⟩ := hr
    have h2 := h (0, a :: st.2) (r₀.1, (r₀.2.1 + cost q, r₀.2.2)) (by
      rw [ProbOracleComp.runWith_bind, ProbOracleComp.runWith_query, PMF.mem_support_bind_iff]
      refine ⟨(a, (cost q, st.2)), by simp [scriptOracle], ?_⟩
      have hs2 := script_shift cost (cont a) (cost q) 0 st.2
      simp only [zero_add] at hs2
      rw [hs2, PMF.mem_support_map_iff]
      exact ⟨r₀, hr₀, rfl⟩)
    simp only at h2 ⊢
    omega

/-- **A budget bounds the count of scripted runs.** -/
theorem count_le_of_isCostBounded (cost : Q → ℕ) {p : ProbOracleComp (fun _ : Q => List Bool) α}
    {b : ℕ} (h : OracleComp.IsCostBounded (Sum.elim (fun _ => 0) cost) p b)
    (st : ℕ × List (List Bool)) (r : α × (ℕ × List (List Bool)))
    (hr : r ∈ (ProbOracleComp.runWith (scriptOracle cost) p st).support) : r.2.1 ≤ st.1 + b := by
  refine h.measure_le _ Prod.fst (fun q s res s' hs => ?_) hr
  cases q with
  | inl n =>
    simp [OracleComp.sumHandler, StateT.lift] at hs
    rw [hs.2]; simp
  | inr q =>
    simp [OracleComp.sumHandler, scriptOracle] at hs
    rw [hs.2]; simp

end Script

/-- **The oracle cost of a machine from its scripted runs**: if on every input every scripted run
counts at most `b`, the queries of the machine cost at most `b`. -/
theorem Machine.oracleCost_le_of_script {ops : ℕ} (A : Machine ops)
    (c : Fin ops × List Bool → ℕ) (b : ℕ)
    (h : ∀ x (st : ℕ × List (List Bool)) r,
      r ∈ (A.runWith (scriptOracle c) x st).support → r.2.1 ≤ st.1 + b) :
    A.oracleCost c ≤ b :=
  Nat.sInf_le fun x => isCostBounded_of_script c _ b (h x)

/-- **A lower bound on the oracle cost**: a scripted run on some input that counts `b` shows that
the queries of the machine cost at least `b` in the worst case. -/
theorem Machine.le_oracleCost_of_script {ops : ℕ} (A : Machine ops)
    (c : Fin ops × List Bool → ℕ) (b : ℕ) (x : List Bool) (st : ℕ × List (List Bool))
    (r : List Bool × (ℕ × List (List Bool)))
    (hr : r ∈ (A.runWith (scriptOracle c) x st).support) (hb : st.1 + b ≤ r.2.1) :
    b ≤ A.oracleCost c := by
  have := count_le_of_isCostBounded c (A.oracleCost_spec c x) st r hr
  omega

/-- **The oracle cost of a machine from the specification of its runs**: if on every input its run
from blank tapes realizes, within its clock, a program whose queries cost at most `b`, then the
queries of the machine cost at most `b`. -/
theorem Machine.oracleCost_ofPTMOps_le {ops : ℕ} [Fintype S]
    {m : MultiTapePTM k Bool S (Fin ops)} {T : ℕ} (c : Fin ops × List Bool → ℕ) (b : ℕ)
    (h : ∀ x, ∃ (t : ℕ) (α : Type)
      (P : ProbOracleComp (fun _ : Fin ops × List Bool => List Bool) α)
      (ws : α → Fin k → List Bool) (emit : α → List Bool),
      m.RunsWords x (fun _ => []) [] t P ws emit ∧ t ≤ T ∧
        OracleComp.IsCostBounded (Sum.elim (fun _ => 0) c) P b) :
    (Machine.ofPTMOps m T).oracleCost c ≤ b := by
  refine Machine.oracleCost_le_of_script _ c b fun x st r hr => ?_
  obtain ⟨t, α, P, ws, emit, hrun, hT, hP⟩ := h x
  rw [Machine.runWith_ofPTMOps_of_runsWords hrun hT, PMF.mem_support_map_iff] at hr
  obtain ⟨r₀, hr₀, rfl⟩ := hr
  exact count_le_of_isCostBounded c hP st r₀ hr₀

end SigabaNeo
