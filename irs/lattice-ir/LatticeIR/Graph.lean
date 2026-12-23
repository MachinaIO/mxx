import SigabaNeoDSL

/-!
# Shared Typed DAG & Compiler Infrastructure (`LatticeIR.Graph`)

Implementation-agnostic typed single-assignment DAG framework parameterized by any opcode
set `Op` equipped with an `OpSpec`.

- `Graph spec Γ t`: well-typed single-assignment stage graph over `Op`.
- `Graph.congr`: per-opcode semantic equivalence lifts to the whole stage graph.
- `StageCompiler`: parametric compiler interface (`compileWith`) mapping a design and a
  per-opcode TM family `(o : Op) → ℕ → Machine 0` to a `SigabaNeo.Impl`.
- `OpSpec.extend`: cleanly composes the shared `LatticeIR.Op` with an optional minimal
  implementation-local extension (e.g., TFHE blind rotation), preserving `opId` injectivity.

-/

namespace LatticeIR

open SigabaNeo SigabaNeo.DSL

/-- Wire types for shared lattice IR graphs. -/
inductive Ty where
  | unit
  | bits
  | scalar
  | poly
  | mat
  | pair (a b : Ty)
  deriving Repr, DecidableEq

infixr:37 " ⊠ " => Ty.pair

/-- Signature and runtime identity specification for an opcode family `Op`. -/
structure OpSpec (Op : Type) where
  opId : Op → String
  dom : Op → Ty
  cod : Op → Ty
  opId_injective : Function.Injective opId

/-- Compose a base opcode family with an implementation-local extension (disjoint `opId` prefixes). -/
def OpSpec.extend {Base Ext : Type} (b : OpSpec Base) (e : OpSpec Ext)
    (hdisj : ∀ (x : Base) (y : Ext), b.opId x ≠ e.opId y) :
    OpSpec (Base ⊕ Ext) where
  opId
    | .inl x => b.opId x
    | .inr y => e.opId y
  dom
    | .inl x => b.dom x
    | .inr y => e.dom y
  cod
    | .inl x => b.cod x
    | .inr y => e.cod y
  opId_injective := by
    intro u v h
    cases u with
    | inl x =>
      cases v with
      | inl x' => exact congrArg Sum.inl (b.opId_injective h)
      | inr y' => exact absurd h (hdisj x y')
    | inr y =>
      cases v with
      | inl x' => exact absurd h.symm (hdisj x' y)
      | inr y' => exact congrArg Sum.inr (e.opId_injective h)

/-- De Bruijn typed handles into a single-assignment stage environment. -/
inductive Handle : List Ty → Ty → Type where
  | here {Γ t} : Handle (t :: Γ) t
  | prev {Γ t u} : Handle Γ t → Handle (u :: Γ) t

/-- Pure structural expressions (wiring, pairs, projections). -/
inductive Expr (Γ : List Ty) : Ty → Type where
  | unit : Expr Γ .unit
  | var {t} : Handle Γ t → Expr Γ t
  | pair {a b} : Expr Γ a → Expr Γ b → Expr Γ (a ⊠ b)
  | fst {a b} : Expr Γ (a ⊠ b) → Expr Γ a
  | snd {a b} : Expr Γ (a ⊠ b) → Expr Γ b

/-- Typed single-assignment stage graph over any opcode family `Op`. -/
inductive Graph {Op : Type} (spec : OpSpec Op) : List Ty → Ty → Type where
  | ret {Γ t} : Expr Γ t → Graph spec Γ t
  | bind {Γ t} (op : Op) :
      Expr Γ (spec.dom op) → Graph spec (spec.cod op :: Γ) t → Graph spec Γ t

/-- Typed semantic model for interpreting `Graph`. -/
structure Model where
  leaf : Ty → Type

def Model.Value (m : Model) : Ty → Type
  | .pair a b => m.Value a × m.Value b
  | .unit => Unit
  | t => m.leaf t

abbrev Env (V : Ty → Type) (Γ : List Ty) := {t : Ty} → Handle Γ t → V t

def Env.push {V : Ty → Type} {Γ : List Ty} {t : Ty} (ρ : Env V Γ) (v : V t) : Env V (t :: Γ)
  | _, .here => v
  | _, .prev h => ρ h

def Expr.eval {m : Model} {Γ : List Ty} (ρ : Env m.Value Γ) {t : Ty} : Expr Γ t → m.Value t
  | .unit => ()
  | .var h => ρ h
  | .pair x y => (x.eval ρ, y.eval ρ)
  | .fst x => (x.eval ρ).1
  | .snd x => (x.eval ρ).2

abbrev Interpreter {Op : Type} (spec : OpSpec Op) (m : Model) :=
  (op : Op) → m.Value (spec.dom op) → Option (m.Value (spec.cod op))

def Graph.ops {Op : Type} {spec : OpSpec Op} {Γ : List Ty} {t : Ty} : Graph spec Γ t → List Op
  | .ret _ => []
  | .bind o _ k => o :: k.ops

def Graph.run {Op : Type} {spec : OpSpec Op} {m : Model} (exec : Interpreter spec m)
    {Γ : List Ty} {t : Ty} :
    Graph spec Γ t → Env m.Value Γ → Option (m.Value t)
  | .ret x, ρ => some (x.eval ρ)
  | .bind o x k, ρ => (exec o (x.eval ρ)).bind fun v => k.run exec (Env.push ρ v)

/-- Per-opcode equivalence lifts automatically to whole-stage graph equivalence. -/
theorem Graph.congr {Op : Type} {spec : OpSpec Op} {m : Model}
    (a b : Interpreter spec m) {Γ : List Ty} {t : Ty}
    (g : Graph spec Γ t) (ρ : Env m.Value Γ)
    (agree : ∀ o ∈ g.ops, ∀ x, a o x = b o x) :
    g.run a ρ = g.run b ρ := by
  induction g with
  | ret => rfl
  | bind o e k ih =>
    simp only [Graph.run, agree o (by simp [Graph.ops])]
    apply congrArg (Option.bind _)
    funext x
    exact ih _ fun op h => agree op (by simp [Graph.ops, h])

/-- A staged protocol design over `Stage` and opcode family `Op`. -/
abbrev Design {Stage Op : Type} (spec : OpSpec Op)
    (stageIn stageOut : Stage → Ty) :=
  (s : Stage) → Graph spec [stageIn s] (stageOut s)

/-- Parametric compiler interface (`compileWith`) mapping a `Design` and per-opcode TM family
to a `SigabaNeo.Impl`. -/
structure StageCompiler {Stage Op Alg : Type} {spec : OpSpec Op}
    {stageIn stageOut : Stage → Ty} (sig : Alg → AlgSig) (ops : ℕ) where
  compileDesign : Design spec stageIn stageOut → ((o : Op) → ℕ → Machine 0) → (κ : ℕ) → Impl sig ops

def compileWith {Stage Op Alg : Type} {spec : OpSpec Op}
    {stageIn stageOut : Stage → Ty} {sig : Alg → AlgSig} {ops : ℕ}
    (design : Design spec stageIn stageOut)
    (c : StageCompiler (spec := spec) (stageIn := stageIn) (stageOut := stageOut) sig ops)
    (opTM : (o : Op) → ℕ → Machine 0) :
    (κ : ℕ) → Impl sig ops :=
  c.compileDesign design opTM

/-- Hardware-independent semantic projections consumed by the hardware audit. -/
structure OpSemSpec (Op : Type) where
  Param : Op → Type
  tmFamily : (o : Op) → Param o → Machine 0
  In : (o : Op) → Param o → Type
  Out : (o : Op) → Param o → Type
  fits : (o : Op) → Param o → Prop
  encIn : (o : Op) → (p : Param o) → In o p → List Bool
  encOutOpt : (o : Op) → (p : Param o) → Option (Out o p) → List Bool
  opId : Op → String
  opId_injective : Function.Injective opId

variable {O : Type} {spec : OpSpec O} {Γ : List Ty} {t : Ty} {m : Model}

/-- A dependent spine with exactly one static parameter per bind, in program order. -/
def Graph.Params (P : O → Type) : {Δ : List Ty} → {u : Ty} → Graph spec Δ u → Type
  | _, _, .ret _ => Unit
  | _, _, .bind o _ k => P o × k.Params P

structure PGraph (s : OpSpec O) (P : O → Type) (Δ : List Ty) (u : Ty) where
  graph : Graph s Δ u
  params : graph.Params P

abbrev RandInterpreter {O : Type} (s : OpSpec O) (model : Model) :=
  (o : O) → model.Value (s.dom o) → PMF (Option (model.Value (s.cod o)))

noncomputable def Graph.runPMF (exec : RandInterpreter spec m) :
    {Δ : List Ty} → {u : Ty} → Graph spec Δ u → Env m.Value Δ → PMF (Option (m.Value u))
  | _, _, .ret e, ρ => PMF.pure (some (e.eval ρ))
  | _, _, .bind o e k, ρ => (exec o (e.eval ρ)).bind fun
    | none => PMF.pure none
    | some v => k.runPMF exec (Env.push ρ v)

theorem Graph.congrPMF (a b : RandInterpreter spec m) (g : Graph spec Γ t)
    (ρ : Env m.Value Γ) (agree : ∀ o ∈ g.ops, ∀ x, a o x = b o x) :
    g.runPMF a ρ = g.runPMF b ρ := by
  induction g with
  | ret => rfl
  | bind o e k ih =>
    rw [Graph.runPMF, Graph.runPMF, agree o (by simp [Graph.ops])]
    apply congrArg (PMF.bind _)
    funext x
    cases x with
    | none => rfl
    | some v => exact ih _ fun op h => agree op (by simp [Graph.ops, h])

end LatticeIR
