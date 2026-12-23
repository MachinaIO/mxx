import SigabaNeoStd.Lattices.ModuleLWE
import SigabaNeoStd.Lattices.RingLWE
import SigabaNeoDSL

/-!
# General Circular (Module-)RLWE (`GeneralCircularRLWE`)

A single scheme-agnostic circular / key-dependent-message (KDM) Module-LWE assumption
extending upstream `SigabaNeoStd` without introducing any scheme-specific concepts
(`evk`, relinearization, rotation, bootstrapping, or key-switching keys).

A `GeneralCircularRLWE.Params` instance consists of:
- a finite family of `k` Module-LWE components `comp : Fin k → Component` (covering Ring-LWE
  when `rank = 1`, LWE when `N = 1`, and arbitrary Module-LWE shapes, with optional error
  scaling `t_i · e_i` and secret distribution `secret_i`); and
- an arbitrary public shift function `shift` mapping the secret tuple `(s_0, …, s_{k-1})` to
  an additive shift `shift s i` on each component's `b`-vector.

In the real world (`real = true`), each component `i` outputs
`(A_i, A_i · s_i + t_i · e_i + shift s i)`; in the ideal world (`real = false`), each
component outputs an independent uniform pair `(A_i, u_i)`.

Specializations provided directly by `Params.single` (`k = 1`) and `Params.pair` (`k = 2`):
- **Plain `ModuleLWE` / `RingLWE`**: `k = 1`, `errorScale = 1`, `shift = 0`
  (`realLaw_single_zero`, `decision_problem_single_zero`).
- **Single-secret circular RLWE** (e.g., automorphism keys `σ_k(s)`, quadratic keys `s²`):
  `Params.single` with the corresponding public shift function `shift : Secret c → VecB c`.
- **Multi-secret coupled circular (R)LWE** (e.g., coupled LWE/RLWE key cycles):
  `Params.pair` (or general `k`) with cross-key public shift functions.
-/

namespace SigabaNeo.Lattices

open Cslib Cslib.Probability SigabaNeo.DSL

namespace GeneralCircularRLWE

/-- One Module-LWE component inside a `GeneralCircularRLWE` instance.
Covers Ring-LWE (`rank = 1`), LWE (`N = 1`), and general Module-LWE (`N, rank`). -/
structure Component where
  /-- Underlying Module-LWE parameters `(N, rank, m, q, error, secret)`. -/
  mod : ModuleLWE.Params
  /-- Optional scalar factor multiplying every error row (`errorScale · e`, default `1`). -/
  errorScale : ℕ := 1
  /-- Secret distribution for this component (defaults to `ModuleLWE.secretLaw mod`). -/
  secret : PMF (Fin mod.rank → Fin mod.N → ZMod mod.q) :=
    ModuleLWE.secretLaw mod

instance (c : Component) : NeZero c.mod.q := ⟨c.mod.q_pos.ne'⟩

/-- Secret vector type of a component (`Fin rank → Fin N → ZMod q`). -/
abbrev Secret (c : Component) := Fin c.mod.rank → Fin c.mod.N → ZMod c.mod.q

/-- Public matrix type of a component (`Matrix (Fin m) (Fin rank) (Fin N → ZMod q)`). -/
abbrev MatrixA (c : Component) :=
  Matrix (Fin c.mod.m) (Fin c.mod.rank) (Fin c.mod.N → ZMod c.mod.q)

/-- Sample vector type of a component (`Fin m → Fin N → ZMod q`). -/
abbrev VecB (c : Component) := Fin c.mod.m → Fin c.mod.N → ZMod c.mod.q

/-- Scale every error row of component `c` by `c.errorScale`. -/
def scaleErrors (c : Component) (e : VecB c) : VecB c :=
  fun r => (c.errorScale : ZMod c.mod.q) • e r

/-- Uniform binary `{0, 1}` coefficient secret distribution for any Module-LWE shape. -/
noncomputable def binarySecretLaw (m : ModuleLWE.Params) :
    PMF (Fin m.rank → Fin m.N → ZMod m.q) :=
  (PMF.uniformOfFintype (Fin m.rank → Fin m.N → Bool)).map fun bs r j =>
    if bs r j then 1 else 0

/-- Independent product of `PMF`s indexed by `Fin k`. -/
noncomputable def pmfPi : ∀ {k : ℕ} {α : Fin k → Type}, (∀ i, PMF (α i)) → PMF (∀ i, α i)
  | 0, _, _ => PMF.pure (fun i => i.elim0)
  | _ + 1, _, f =>
    (f 0).bind fun x =>
    (pmfPi (fun i => f i.succ)).map fun xs =>
      Fin.cons x xs

private instance instHasBitsFinPi {k : ℕ} {α : Fin k → Type} [∀ i, HasBits (α i)] :
    HasBits (∀ i : Fin k, α i) :=
  ⟨⟨fun f => encodeTuple (List.ofFn fun i => bits (f i)), fun f f' h => by
    have h' := List.ofFn_injective (encodeTuple_injective h)
    funext i
    exact HasBits.bits_injective (congrFun h' i)⟩⟩

/-- Parameters for `GeneralCircularRLWE`: `k` Module-LWE components together with an arbitrary
public shift function `shift` of the secret tuple. -/
structure Params where
  /-- Number of coupled Module-LWE components (`1` for single-secret, `2` for coupled pairs, ...). -/
  k : ℕ
  /-- Component parameters, error scaling, and secret distributions. -/
  comp : Fin k → Component
  /-- Public function of the secret tuple added to each component's `b`-vector. -/
  shift : (∀ i : Fin k, Secret (comp i)) → (∀ i : Fin k, VecB (comp i))

/-- Joint secret distribution: independent draw from each component's `secret` law. -/
noncomputable def secretLaw (p : Params) : PMF (∀ i : Fin p.k, Secret (p.comp i)) :=
  pmfPi fun i => (p.comp i).secret

/-- Joint error distribution: independent draw from each component's `ModuleLWE.errorLaw`. -/
noncomputable def errorLaw (p : Params) : PMF (∀ i : Fin p.k, VecB (p.comp i)) :=
  pmfPi fun i => ModuleLWE.errorLaw (p.comp i).mod

/-- Canonical bitstring encoding of a `GeneralCircularRLWE` sample tuple:
- for `k = 1`, coincides identically with `Cslib.Crypto.ModuleLWE.encodeSample`;
- for all other `k`, encodes the `k`-tuple via `encodeTuple`. -/
def encodeSamples (p : Params) (x : ∀ i : Fin p.k, ModuleLWE.Pair (p.comp i).mod) : Bits :=
  match h : p.k with
  | 1 => Cslib.Crypto.ModuleLWE.encodeSample (x ⟨0, by omega⟩)
  | _ => encodeTuple ((List.finRange p.k).map fun i => Cslib.Crypto.ModuleLWE.encodeSample (x i))

/-- Real `GeneralCircularRLWE` distribution:
`i ↦ (A_i, A_i · s_i + t_i · e_i + shift s i)`. -/
noncomputable def sampleLaw (p : Params) :
    PMF (∀ i : Fin p.k, ModuleLWE.Pair (p.comp i).mod) := do
  let s ← secretLaw p
  let A ← PMF.uniformOfFintype (∀ i : Fin p.k, MatrixA (p.comp i))
  let e ← errorLaw p
  return fun i =>
    (A i, Cslib.Crypto.ModuleLWE.sample (A i) (s i) (scaleErrors (p.comp i) (e i)) + p.shift s i)

/-- **General Circular (Module-)RLWE assumption**: distinguish real shifted Module-LWE samples
`(A_i, A_i · s_i + t_i · e_i + shift s i)_{i < k}` from independent uniform pairs
`(A_i, u_i)_{i < k}`. -/
sigaba assumption Game where
  slots
    p : Params
  decision (real : Bool) :=
    s ← secretLaw p
    A ← $ (∀ i : Fin p.k, MatrixA (p.comp i))
    e ← errorLaw p
    u ← $ (∀ i : Fin p.k, VecB (p.comp i))
    send (encodeSamples p fun i =>
      (A i, if real then
        Cslib.Crypto.ModuleLWE.sample (A i) (s i) (scaleErrors (p.comp i) (e i)) + p.shift s i
      else u i))

/-- Encoded real distribution of `GeneralCircularRLWE.Game p`. -/
noncomputable def realLaw (p : Params) : PMF (List Bool) := (Game p).law true

/-- Encoded ideal (uniform) distribution of `GeneralCircularRLWE.Game p`. -/
noncomputable def idealLaw (p : Params) : PMF (List Bool) := (Game p).law false

theorem realLaw_eq (p : Params) :
    realLaw p = (sampleLaw p).map (encodeSamples p) := by
  simp [realLaw, DSL.AssumptionGame.law, Game, DSL.Prog.instanceLaw, sampleLaw, PMF.map_bind,
    PMF.bind_const, PMF.pure_map, DSL.uniform]

private theorem map_uniform_equiv {α β : Type} [Fintype α] [Nonempty α] [Fintype β] [Nonempty β]
    (e : α ≃ β) :
    (PMF.uniformOfFintype α).map e = PMF.uniformOfFintype β := by
  ext y
  rw [PMF.map_apply, PMF.uniformOfFintype_apply]
  rw [tsum_eq_single (e.symm y)]
  · simp only [Equiv.apply_symm_apply, ↓reduceIte, PMF.uniformOfFintype_apply,
      Fintype.card_congr e]
  · intro x hx
    have hne : e x ≠ y := fun h => hx (e.injective (h.trans (e.apply_symm_apply y).symm))
    simp [hne.symm]

/-- Ideal `GeneralCircularRLWE` equals uniform `(A_i, u_i)_{i < k}`, encoded by `encodeSamples`. -/
theorem idealLaw_eq (p : Params) :
    idealLaw p =
      (PMF.uniformOfFintype (∀ i : Fin p.k, ModuleLWE.Pair (p.comp i).mod)).map
        (encodeSamples p) := by
  have h1 : idealLaw p =
      (PMF.uniformOfFintype (∀ i : Fin p.k, MatrixA (p.comp i))).bind fun A =>
      (PMF.uniformOfFintype (∀ i : Fin p.k, VecB (p.comp i))).map fun u =>
        encodeSamples p (fun i => (A i, u i)) := by
    simp [idealLaw, DSL.AssumptionGame.law, Game, DSL.Prog.instanceLaw, PMF.map_bind,
      PMF.bind_const, PMF.pure_map, DSL.uniform]
    rfl
  let e : ((∀ i : Fin p.k, MatrixA (p.comp i)) × (∀ i : Fin p.k, VecB (p.comp i))) ≃
      (∀ i : Fin p.k, ModuleLWE.Pair (p.comp i).mod) :=
    { toFun := fun ⟨A, u⟩ i => (A i, u i)
      invFun := fun x => (fun i => (x i).1, fun i => (x i).2)
      left_inv := fun ⟨_, _⟩ => rfl
      right_inv := fun _ => rfl }
  rw [h1, ← map_uniform_equiv e, PMF.map_comp, ← PMF.uniformOfFintype_prod, PMF.map_bind]
  congr 1; funext A; rw [PMF.map_comp]; rfl

/-- Register `GeneralCircularRLWE.Game` along a shape-indexed parameter schedule. -/
noncomputable def decision {Shape : Type} (params : Shape → ℕ → Params)
    (strength : Shape → Growth) : Assumption :=
  DSL.register Shape (fun θ n => Game (params θ n)) strength

theorem decision_problem {Shape : Type} (params : Shape → ℕ → Params) (strength : Shape → Growth)
    (θ : Shape) (n : ℕ) : (decision params strength).problem θ n =
      .decision (realLaw (params θ n)) (idealLaw (params θ n)) := rfl

/-! ### Single-component specialization (`k = 1`) -/

/-- Build a 1-component `GeneralCircularRLWE.Params` with shift `shift : Secret c → VecB c`. -/
def Params.single (c : Component) (shift : Secret c → VecB c) : Params where
  k := 1
  comp := fun _ => c
  shift := fun s _ => shift (s 0)

/-- Direct 1-component sample distribution over `ModuleLWE.Pair c.mod`. -/
noncomputable def singleSampleLaw (c : Component) (shift : Secret c → VecB c) :
    PMF (ModuleLWE.Pair c.mod) := do
  let s ← c.secret
  let A ← PMF.uniformOfFintype (MatrixA c)
  let e ← ModuleLWE.errorLaw c.mod
  return (A, Cslib.Crypto.ModuleLWE.sample A s (scaleErrors c e) + shift s)

private def fin1Equiv {α : Type} : α ≃ (Fin 1 → α) where
  toFun x _ := x
  invFun f := f 0
  left_inv _ := rfl
  right_inv f := by funext i; fin_cases i; rfl

theorem realLaw_single (c : Component) (shift : Secret c → VecB c) :
    realLaw (Params.single c shift) =
      (singleSampleLaw c shift).map Cslib.Crypto.ModuleLWE.encodeSample := by
  rw [realLaw_eq]
  change
    ((c.secret.bind fun s0 => (PMF.pure (fun i : Fin 0 => i.elim0)).map fun xs => Fin.cons s0 xs).bind fun s =>
      (PMF.uniformOfFintype (Fin 1 → MatrixA c)).bind fun A =>
      ((ModuleLWE.errorLaw c.mod).bind fun e0 => (PMF.pure (fun i : Fin 0 => i.elim0)).map fun xs => Fin.cons e0 xs).bind fun e =>
      PMF.pure (fun i : Fin 1 =>
        (A i, Cslib.Crypto.ModuleLWE.sample (A i) (s i) (scaleErrors c (e i)) + shift (s 0)))).map
      (fun x => Cslib.Crypto.ModuleLWE.encodeSample (x 0)) =
    (singleSampleLaw c shift).map Cslib.Crypto.ModuleLWE.encodeSample
  rw [← map_uniform_equiv (fin1Equiv (α := MatrixA c))]
  unfold singleSampleLaw
  simp only [Bind.bind, Pure.pure, PMF.map_bind, PMF.bind_map, PMF.bind_bind,
    PMF.pure_map, PMF.pure_bind, Function.comp_apply, fin1Equiv, Equiv.coe_fn_mk, Fin.cons_zero]

theorem idealLaw_single (c : Component) (shift : Secret c → VecB c) :
    idealLaw (Params.single c shift) = ModuleLWE.idealLaw c.mod := by
  rw [idealLaw_eq, ModuleLWE.idealLaw_eq]
  change (PMF.uniformOfFintype (Fin 1 → ModuleLWE.Pair c.mod)).map
      (fun x => Cslib.Crypto.ModuleLWE.encodeSample (x 0)) = _
  rw [← map_uniform_equiv (fin1Equiv (α := ModuleLWE.Pair c.mod)), PMF.map_comp]
  rfl

/-! ### Minimality: `k = 1`, `errorScale = 1`, `shift = 0` recovers plain `ModuleLWE` / `RingLWE` -/

theorem realLaw_single_zero (m : ModuleLWE.Params) :
    realLaw (Params.single { mod := m } (fun _ => 0)) = ModuleLWE.realLaw m := by
  rw [realLaw_single, ModuleLWE.realLaw_eq]
  unfold singleSampleLaw Cslib.Crypto.ModuleLWE.sampleLaw
  have hscale : ∀ e : Fin m.m → Fin m.N → ZMod m.q,
      scaleErrors ({ mod := m } : Component) e = e := by
    intro e; funext r; simp [scaleErrors]
  simp only [hscale, add_zero]

theorem decision_problem_single_zero {S : Type} (b : S → ℕ → RingLWE.Params)
    (strength : S → Growth) (θ : S) :
    (decision (fun i n => Params.single { mod := (b i n).toModule } (fun _ => 0)) strength).problem θ =
      (RingLWE.decision b strength).problem θ := by
  funext n
  change Problem.decision (realLaw (Params.single { mod := (b θ n).toModule } (fun _ => 0)))
    (idealLaw (Params.single { mod := (b θ n).toModule } (fun _ => 0))) = _
  rw [realLaw_single_zero, idealLaw_single]
  rfl

/-! ### Two-component specialization (`k = 2`) -/

private abbrev pairComp (c0 c1 : Component) (i : Fin 2) : Component :=
  match i.val with
  | 0 => c0
  | _ => c1

/-- Build a 2-component `GeneralCircularRLWE.Params` over `(c0, c1)` with cross-secret shifts
`shift0` and `shift1`. -/
def Params.pair (c0 c1 : Component)
    (shift0 : Secret c0 → Secret c1 → VecB c0)
    (shift1 : Secret c0 → Secret c1 → VecB c1) : Params where
  k := 2
  comp := pairComp c0 c1
  shift := fun s i =>
    match i with
    | ⟨0, _⟩ => shift0 (s 0) (s 1)
    | ⟨1, _⟩ => shift1 (s 0) (s 1)

/-- Direct 2-component sample distribution over `ModuleLWE.Pair c0.mod × ModuleLWE.Pair c1.mod`. -/
noncomputable def pairSampleLaw (c0 c1 : Component)
    (shift0 : Secret c0 → Secret c1 → VecB c0)
    (shift1 : Secret c0 → Secret c1 → VecB c1) :
    PMF (ModuleLWE.Pair c0.mod × ModuleLWE.Pair c1.mod) := do
  let s0 ← c0.secret
  let s1 ← c1.secret
  let A0 ← PMF.uniformOfFintype (MatrixA c0)
  let e0 ← ModuleLWE.errorLaw c0.mod
  let A1 ← PMF.uniformOfFintype (MatrixA c1)
  let e1 ← ModuleLWE.errorLaw c1.mod
  return (
    (A0, Cslib.Crypto.ModuleLWE.sample A0 s0 (scaleErrors c0 e0) + shift0 s0 s1),
    (A1, Cslib.Crypto.ModuleLWE.sample A1 s1 (scaleErrors c1 e1) + shift1 s0 s1))

/-- Canonical encoding of a 2-component pair matching `encodeSamples` at `k = 2`. -/
def encodePair (c0 c1 : Component) (x : ModuleLWE.Pair c0.mod × ModuleLWE.Pair c1.mod) : Bits :=
  encodeTuple [Cslib.Crypto.ModuleLWE.encodeSample x.1, Cslib.Crypto.ModuleLWE.encodeSample x.2]

private def fin2PairEquiv {α : Fin 2 → Type} : (α 0 × α 1) ≃ (∀ i : Fin 2, α i) where
  toFun p i := match i with
    | ⟨0, _⟩ => p.1
    | ⟨1, _⟩ => p.2
  invFun f := (f 0, f 1)
  left_inv := fun ⟨_, _⟩ => rfl
  right_inv f := by
    funext i
    match i with
    | ⟨0, _⟩ => rfl
    | ⟨1, _⟩ => rfl

private theorem pmfPi_two {α : Fin 2 → Type} (f : ∀ i : Fin 2, PMF (α i)) :
    pmfPi f = ((f 0).bind fun x0 => (f 1).map fun x1 => (x0, x1)).map fin2PairEquiv := by
  unfold pmfPi pmfPi pmfPi
  simp only [PMF.map_bind, PMF.pure_map, PMF.map_comp, Function.comp_def]
  apply PMF.bind_congr_on_support; intro x0 _
  apply PMF.map_congr_on_support; intro x1 _
  funext i
  match i with
  | ⟨0, _⟩ => rfl
  | ⟨1, _⟩ => rfl

theorem realLaw_pair (c0 c1 : Component)
    (shift0 : Secret c0 → Secret c1 → VecB c0)
    (shift1 : Secret c0 → Secret c1 → VecB c1) :
    realLaw (Params.pair c0 c1 shift0 shift1) =
      (pairSampleLaw c0 c1 shift0 shift1).map (encodePair c0 c1) := by
  rw [realLaw_eq]
  have h1 :
      (sampleLaw (Params.pair c0 c1 shift0 shift1)).map (encodeSamples (Params.pair c0 c1 shift0 shift1)) =
      (pmfPi (fun i : Fin 2 => (pairComp c0 c1 i).secret)).bind fun s =>
      (PMF.uniformOfFintype (∀ i : Fin 2, MatrixA (pairComp c0 c1 i))).bind fun A =>
      (pmfPi (fun i : Fin 2 => ModuleLWE.errorLaw (pairComp c0 c1 i).mod)).map fun e =>
        encodePair c0 c1
          ((A 0, Cslib.Crypto.ModuleLWE.sample (A 0) (s 0) (scaleErrors c0 (e 0)) + shift0 (s 0) (s 1)),
           (A 1, Cslib.Crypto.ModuleLWE.sample (A 1) (s 1) (scaleErrors c1 (e 1)) + shift1 (s 0) (s 1))) := by
    unfold sampleLaw secretLaw errorLaw
    simp only [Bind.bind, Pure.pure, PMF.map_bind, PMF.pure_map]
    rfl
  rw [h1, pmfPi_two, pmfPi_two,
    ← map_uniform_equiv (fin2PairEquiv (α := fun i : Fin 2 => MatrixA (pairComp c0 c1 i))),
    ← PMF.uniformOfFintype_prod]
  unfold pairSampleLaw
  simp only [Bind.bind, Pure.pure, PMF.bind_map, PMF.map_bind, PMF.bind_bind, PMF.pure_map,
    PMF.map_comp, Function.comp_def, fin2PairEquiv, Equiv.coe_fn_mk]
  apply PMF.bind_congr_on_support; intro s0 _
  apply PMF.bind_congr_on_support; intro s1 _
  apply PMF.bind_congr_on_support; intro A0 _
  rw [PMF.bind_comm]
  apply PMF.bind_congr_on_support; intro e0 _
  apply PMF.bind_congr_on_support; intro A1 _
  rfl

theorem idealLaw_pair (c0 c1 : Component)
    (shift0 : Secret c0 → Secret c1 → VecB c0)
    (shift1 : Secret c0 → Secret c1 → VecB c1) :
    idealLaw (Params.pair c0 c1 shift0 shift1) =
      (PMF.uniformOfFintype (ModuleLWE.Pair c0.mod × ModuleLWE.Pair c1.mod)).map
        (encodePair c0 c1) := by
  rw [idealLaw_eq]
  change (PMF.uniformOfFintype (∀ i : Fin 2, ModuleLWE.Pair (pairComp c0 c1 i).mod)).map
      (fun x => encodePair c0 c1 (x 0, x 1)) = _
  rw [← map_uniform_equiv (fin2PairEquiv (α := fun i : Fin 2 => ModuleLWE.Pair (pairComp c0 c1 i).mod)),
    PMF.map_comp]
  rfl

end GeneralCircularRLWE

end SigabaNeo.Lattices
