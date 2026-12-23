import LatticeIR.Op
import LatticeIR.ReductionUtil
import SigabaNeoStd.Machines.Compose.AndThenGuard

/-! Structural compilation at a fixed parameter setting. Wiring uses finite-domain
deterministic machines, so the construction makes no polynomial description-size claim.
Opcode machines are executed directly, with their input clipped before the saved frame. -/
namespace LatticeIR
open SigabaNeo SigabaNeo.Inline

noncomputable section
abbrev Word := List Bool

/-- Fixed layouts for one instantiation. Environment encodings can use encodeTuple.
The return encoding is independent of intermediate opcode encodings. -/
structure Layout (m : Model) where
  finiteEnv : ∀ Γ, Finite (Env m.Value Γ)
  finiteValue : ∀ t, Finite (m.Value t)
  env : ∀ Γ, Env m.Value Γ ↪ Word
  arg : ∀ t, m.Value t ↪ Word
  width : Ty → ℕ
  fixed : ∀ t v, (arg t v).length = width t
  result : ∀ t, Option (m.Value t) ↪ Word

variable {m : Model} {O : Type} {s : OpSpec O} {Γ : List Ty} {t : Ty}
  {P : O → Type} (l : Layout m)

private theorem wireExists {A : Type} [Finite A] (enc : A ↪ Word) (f : A → Word) :
    ∃ M : Machine, M.Deterministic ∧ ∀ a, M.run (enc a) = PMF.pure (f a) :=
  Machine.exists_of_almostConst (encIn := enc) (encOut := Function.Embedding.refl Word)
    (f := f) ⟨[], Set.toFinite _⟩

private def wire {A : Type} [Finite A] (enc : A ↪ Word) (f : A → Word) :=
  (wireExists enc f).choose

private theorem wire_run {A : Type} [Finite A] (enc : A ↪ Word) (f : A → Word) (a : A) :
    (wire enc f).run (enc a) = PMF.pure (f a) :=
  (wireExists enc f).choose_spec.2 a

/-- Evaluate structural wiring on the encoded environment, including arbitrary projections. -/
def compileExpr (e : Expr Γ t) (emit : m.Value t → Env m.Value Γ → Word) : Machine :=
  letI := l.finiteEnv Γ
  wire (l.env Γ) fun ρ => emit (e.eval ρ) ρ

theorem compileExpr_det (e : Expr Γ t) (emit : m.Value t → Env m.Value Γ → Word) :
    (compileExpr l e emit).Deterministic := by
  let := l.finiteEnv Γ
  exact (wireExists (l.env Γ) (fun ρ => emit (e.eval ρ) ρ)).choose_spec.1

theorem compileExpr_run (e : Expr Γ t) (emit : m.Value t → Env m.Value Γ → Word)
    (ρ : Env m.Value Γ) :
    (compileExpr l e emit).run (l.env Γ ρ) = PMF.pure (emit (e.eval ρ) ρ) := by
  let := l.finiteEnv Γ
  exact wire_run (l.env Γ) (fun σ => emit (e.eval σ) σ) ρ

private def limit (Γ : List Ty) :=
  letI := l.finiteEnv Γ
  letI := Fintype.ofFinite (Env m.Value Γ)
  Finset.univ.sup fun ρ => (l.env Γ ρ).length

private theorem limit_le (ρ : Env m.Value Γ) : (l.env Γ ρ).length ≤ limit l Γ := by
  let := l.finiteEnv Γ
  let := Fintype.ofFinite (Env m.Value Γ)
  exact Finset.le_sup (f := fun (σ : Env m.Value Γ) => (l.env Γ σ).length) (Finset.mem_univ (α := Env m.Value Γ) ρ)

private def saved (e : Expr Γ t) (ρ : Env m.Value Γ) :=
  l.arg t (e.eval ρ) ++ l.env Γ ρ

private def invoke (A : Machine) (Γ : List Ty) (t : Ty) :=
  inlineOracleClip (m := 0) A Fin.elim0 (l.width t) (l.width t + limit l Γ) 0 0

private theorem invoke_run (A : Machine) (e : Expr Γ t) (ρ : Env m.Value Γ) :
    (invoke l A Γ t).run (saved l e ρ) =
      (A.run (l.arg t (e.eval ρ))).map (fun w => pairOut w (saved l e ρ)) := by
  let oracle : Fin 0 × Word → StateT Unit PMF Word := fun q => q.1.elim0
  have h : Handles A (m := 0) Fin.elim0 oracle (fun _ => saved l e ρ) (fun _ => True) 0 0 :=
    ⟨fun o => o.elim0, fun o => o.elim0, fun o => o.elim0⟩
  have bound : (saved l e ρ).length ≤ l.width t + limit l Γ := by
    rw [saved, List.length_append, l.fixed]
    exact Nat.add_le_add_left (limit_le l ρ) _
  rw [Machine.run_eq_runWith A oracle _ (), PMF.map_comp]
  exact run_inlineOracleClip A _ _ _ _ _ oracle _ _ h (fun _ _ => bound) () trivial
    _ (l.env Γ ρ) (l.fixed t _) rfl

private def frame (e : Expr Γ t) (u : Ty) :
    (Option (m.Value u) × Env m.Value Γ) ↪ Word where
  toFun p := pairOut (l.result u p.1) (saved l e p.2)
  inj' := by
    rintro ⟨v, ρ⟩ ⟨w, σ⟩ h
    obtain ⟨hv, hs⟩ := pairOut_injective h
    have he := congrArg (List.drop (l.width t)) hs
    change (saved l e ρ).drop _ = (saved l e σ).drop _ at he
    simp [saved, l.fixed] at he
    exact Prod.ext ((l.result u).injective hv) he

private def push (e : Expr Γ t) (u : Ty) : Machine :=
  letI := l.finiteEnv Γ
  letI := l.finiteValue u
  wire (frame l e u) fun
    | (none, _) => []
    | (some v, ρ) => true :: l.env (u :: Γ) (Env.push ρ v)

/-- Failure is the empty word. Success is tagged so the guard can skip the continuation. -/
def returned (t : Ty) : Option (m.Value t) → Word
  | none => []
  | some v => true :: l.arg t v

def compileGraph (tm : (o : O) → P o → Machine) :
    {Δ : List Ty} → {u : Ty} → (g : Graph s Δ u) → g.Params P → Machine
  | _, _, .ret e, _ => compileExpr l e fun v _ => returned l _ (some v)
  | Δ, _, .bind o e k, p =>
    let prep := compileExpr l e fun v ρ => l.arg _ v ++ l.env Δ ρ
    ((prep.andThen (invoke l (tm o p.1) Δ (s.dom o))).andThen
      (push l e (s.cod o))).andThenGuard (compileGraph tm k p.2)

theorem compileGraph_run (tm : (o : O) → P o → Machine) (exec : Interpreter s m)
    (ok : ∀ o p v, (tm o p).run (l.arg (s.dom o) v) =
      PMF.pure (l.result (s.cod o) (exec o v)))
    (g : Graph s Γ t) (params : g.Params P) (ρ : Env m.Value Γ) :
    (compileGraph l tm g params).run (l.env Γ ρ) = PMF.pure (returned l t (g.run exec ρ)) := by
  induction g with
  | ret e => rw [compileGraph, compileExpr_run, Graph.run]
  | @bind Δ u o e k ih =>
    let := l.finiteEnv Δ
    let := l.finiteValue (s.cod o)
    rw [compileGraph, Machine.run_andThenGuard, Machine.run_andThen, Machine.run_andThen,
      compileExpr_run, PMF.pure_bind]
    change (((invoke l _ _ _).run (saved l e ρ)).bind _).bind _ = _
    rw [invoke_run, ok, PMF.pure_map, PMF.pure_bind, Graph.run]
    generalize exec o (e.eval ρ) = y
    unfold push
    rw [show pairOut _ (saved l e ρ) = frame l e (s.cod o) (y, ρ) from rfl,
      wire_run, PMF.pure_bind]
    cases y with
    | none => rfl
    | some v => exact ih params.2 (Env.push ρ v)

/-- Parameter-sensitive semantics, including independently sampled repeated calls. -/
abbrev ParamInterpreter (s : OpSpec O) (P : O → Type) (m : Model) :=
  (o : O) → P o → m.Value (s.dom o) → PMF (Option (m.Value (s.cod o)))

def Graph.runParams (exec : ParamInterpreter s P m) :
    {Δ : List Ty} → {u : Ty} → (g : Graph s Δ u) → g.Params P →
      Env m.Value Δ → PMF (Option (m.Value u))
  | _, _, .ret e, _, ρ => PMF.pure (some (e.eval ρ))
  | _, _, .bind o e k, p, ρ => (exec o p.1 (e.eval ρ)).bind fun
    | none => PMF.pure none
    | some v => k.runParams exec p.2 (Env.push ρ v)

theorem compileGraph_runPMF (tm : (o : O) → P o → Machine) (exec : ParamInterpreter s P m)
    (ok : ∀ o p v, (tm o p).run (l.arg (s.dom o) v) =
      (exec o p v).map (l.result (s.cod o)))
    (g : Graph s Γ t) (params : g.Params P) (ρ : Env m.Value Γ) :
    (compileGraph l tm g params).run (l.env Γ ρ) =
      (g.runParams exec params ρ).map (returned l t) := by
  induction g with
  | ret e => rw [compileGraph, compileExpr_run, Graph.runParams, PMF.pure_map]
  | @bind Δ u o e k ih =>
    let := l.finiteEnv Δ
    let := l.finiteValue (s.cod o)
    rw [compileGraph, Machine.run_andThenGuard, Machine.run_andThen, Machine.run_andThen,
      compileExpr_run, PMF.pure_bind]
    change (((invoke l _ _ _).run (saved l e ρ)).bind _).bind _ = _
    rw [invoke_run, ok, PMF.map_comp, PMF.bind_map, PMF.bind_bind, Graph.runParams,
      PMF.map_bind]
    apply congrArg (PMF.bind _)
    funext y
    simp only [Function.comp_apply, push]
    rw [show pairOut _ (saved l e ρ) = frame l e (s.cod o) (y, ρ) from rfl,
      wire_run, PMF.pure_bind]
    cases y with
    | none => exact (PMF.pure_map (returned l u) none).symm
    | some v => exact ih params.2 (Env.push ρ v)

/-- A stage includes its external tuple codecs. Input ports include the parameter word.
Internal environment and opcode encodings need not use the external tuple format. -/
structure StagePlan (s : OpSpec O) (P : O → Type) where
  model : Model
  layout : Layout model
  input : Ty
  output : Ty
  body : PGraph s P [input] output
  inputs : Env model.Value [input] ↪ List Word
  outputs : Option (model.Value output) → List Word

private def returnCode (t : Ty) : Option (m.Value t) ↪ Word where
  toFun := returned l t
  inj' := by
    intro a b h
    cases a <;> cases b <;> simp_all [returned]

def StagePlan.compile (tm : (o : O) → P o → Machine) (a : StagePlan s P) : Machine :=
  letI := a.layout.finiteEnv [a.input]
  letI := a.layout.finiteValue a.output
  let enc := a.inputs.trans (⟨encodeTuple, encodeTuple_injective⟩ : List Word ↪ Word)
  let start := wire enc (a.layout.env [a.input])
  let finish := wire (returnCode a.layout a.output) (encodeTuple ∘ a.outputs)
  start.andThen ((compileGraph a.layout tm a.body.graph a.body.params).andThen finish)

theorem StagePlan.compile_run (tm : (o : O) → P o → Machine) (a : StagePlan s P)
    (exec : Interpreter s a.model)
    (ok : ∀ o p v, (tm o p).run (a.layout.arg (s.dom o) v) =
      PMF.pure (a.layout.result (s.cod o) (exec o v)))
    (ρ : Env a.model.Value [a.input]) :
    (a.compile tm).run (encodeTuple (a.inputs ρ)) =
      PMF.pure (encodeTuple (a.outputs (a.body.graph.run exec ρ))) := by
  let := a.layout.finiteEnv [a.input]
  let := a.layout.finiteValue a.output
  let enc := a.inputs.trans (⟨encodeTuple, encodeTuple_injective⟩ : List Word ↪ Word)
  rw [StagePlan.compile, Machine.run_andThen, show encodeTuple (a.inputs ρ) = enc ρ from rfl,
    wire_run, PMF.pure_bind, Machine.run_andThen, compileGraph_run _ _ exec ok, PMF.pure_bind]
  exact wire_run (returnCode a.layout a.output) (encodeTuple ∘ a.outputs) _

/-- Deterministic signature slots fix every transition coin to false. Supply deterministic
opcode machines in these slots. For a deterministic machine this is extensionally identity. -/
def fixCoins (A : Machine) : Machine :=
  { A with machine := { A.machine with tr := fun q i w o _ => A.machine.tr q i w o false } }

theorem fixCoins_eq (A : Machine) (h : A.Deterministic) : fixCoins A = A := by
  have he : (fun q i w o (_ : Bool) => A.machine.tr q i w o false) = A.machine.tr := by
    funext q i w o b
    cases b
    · rfl
    · exact (h q i w o).symm
  unfold fixCoins
  rw [he]

/-- Specialize the implicit signature and opcode indices in a submission-local definition
`def C := @compileStagesWith ...` so Audit can apply the closed constant to tmFamily and P.
Each security parameter may select different finite layouts and static opcode parameters. -/
def compileStagesWith {Alg : Type} {sig : Alg → AlgSig}
    (tm : (o : O) → P o → Machine) (design : ℕ → Alg → StagePlan s P) (κ : ℕ) : Impl sig where
  machine a :=
    let A := StagePlan.compile tm (design κ a)
    if (sig a).randomized then A else fixCoins A
  deterministic a h := by
    simp only [h, Bool.false_eq_true, ↓reduceIte]
    intro q i w o
    rfl

/-- Shared static instance vocabulary. Application-specific parameter types can instead
specialize compileStagesWith. Distribution arguments are encoded as exact natural words. -/
structure StaticParam where
  security : ℕ
  degree : ℕ
  moduli : List ℕ
  shape : List ℕ
  distribution : Option (String × List ℕ) := none
  scalars : List ℕ := []

/-- Packing the signature in the protocol eliminates all implicit arguments at the audit
boundary. Each stage chooses its own model and layout at the selected security parameter. -/
structure Protocol where
  Alg : Type
  sig : Alg → AlgSig
  plan : ℕ → Alg → StagePlan opSpec (fun _ => StaticParam)

/-- Closed two-argument entry for the shared opcode vocabulary. -/
def compileDesignWith (tm : Op → StaticParam → Machine) (protocol : Protocol) :
    (κ : ℕ) → Impl protocol.sig :=
  compileStagesWith tm protocol.plan

end
end LatticeIR
