import MxxStd.Lattices.RingLWE
import MxxStd.Lattices.Automorphism.Coeffs
import SigabaNeoDSL

/-!
# Circular Ring-LWE with automorphism keys

Assumption 1 of Suegami, *Implementing Predicate Encryption for Branching Programs* (ePrint
2026/2539, §3.2): over `R_q = Z_q[X]/(X^N + 1)`, for a secret `s̄ ← χ_s`, `a ← R_q^{1×m}` uniform,
and for each automorphism index `k ∈ J` a uniform `a_k ← R_q^{1×τ}`,

  `(a, s̄ a + e, (a_k, s̄ a_k − σ_k(s̄) g + e_k)_{k ∈ J}) ≈_c (a, u, (a_k, u_k)_{k ∈ J})`

with errors from `χ`, uniform `u`, `u_k`, the binary gadget `g = (1, 2, …, 2^{τ−1})` and
`σ_k : X ↦ X^k` (`SigabaNeo.Lattices.aut`, on coefficients `autCoeffs`). The key components are the
automorphism (rotation, Galois) keys of FHE schemes: key-switching keys from `σ_k(s̄)` to `s̄`,
encrypted under `s̄` itself, hence "circular".

## Concrete assumption (`SigabaNeo.Trusted.Assumption`)

* `CircularRingLWE.Params`: the underlying Ring-LWE parameters `base` (ring degree `N`, number
  `m` of plain samples, modulus `q`, error and secret laws), the list `J` of automorphism indices
  and the gadget length `τ`.
* The samples form one Ring-LWE-shaped pair with `rows = m + τ·|J|` rows (`Params.rows`): the `m`
  plain rows `(a_i, a_i s̄ + e_i)`, then for the `j`-th index `k = J[j]` and `i < τ` the row
  `(a_{k,i}, a_{k,i} s̄ − 2^i σ_k(s̄) + e_{k,i})`. They are encoded as Module-LWE pairs of rank `1`
  (`Cslib.Crypto.ModuleLWE.encodeSample`), exactly as `RingLWE.decision`.
* `CircularRingLWE.realLaw`: `s̄ ← secretLaw`, uniform `A`, errors `← errorLaw` (independent
  coefficients from the base laws), the pair `(A, A s̄ + e − keyShift s̄)`; `idealLaw`: uniform
  pairs.
* `CircularRingLWE.decision` registers the real and ideal distributions along a parameter
  schedule at the claimed growth of each shape. With no hints, the entire problem family
  coincides with decision Ring-LWE (`decision_problem_nil`, `hardAt_nil_iff`).
-/

namespace SigabaNeo.Lattices

open Cslib Cslib.Probability

namespace CircularRingLWE

/-- Concrete parameters of circular Ring-LWE with automorphism keys. -/
structure Params where
  /-- The underlying Ring-LWE parameters: ring degree `N`, `m` plain samples, modulus `q`, error
  and secret laws. -/
  base : RingLWE.Params
  /-- The automorphism indices `k` of the keys (`σ_k : X ↦ X^k`). -/
  J : List ℕ
  /-- The gadget length: `g = (1, 2, …, 2^{τ−1})`. -/
  τ : ℕ

/-- The number of rows: `m` plain samples and `τ` per automorphism key. -/
def Params.rows (p : Params) : ℕ := p.base.m + p.τ * p.J.length

/-- All rows as one Module-LWE shape of rank `1` (same ring, modulus and laws as `base`). -/
def Params.toModule (p : Params) : ModuleLWE.Params :=
  { N := p.base.N, rank := 1, m := p.rows, q := p.base.q, error := p.base.error,
    secret := p.base.secret, q_pos := p.base.q_pos }

instance (p : Params) : NeZero p.base.q := ⟨p.base.q_pos.ne'⟩

/-- The shifts of the rows: `0` on the plain rows, the coefficients of `2^i σ_k(s̄)` on row `i` of
the key of the `j`-th index `k = J[j]`. -/
def keyShift (p : Params) (s : Fin p.base.N → ZMod p.base.q) :
    Fin p.rows → Fin p.base.N → ZMod p.base.q :=
  Fin.addCases (fun _ => 0) fun t =>
    let ij := finProdFinEquiv.symm t
    ((2 : ZMod p.base.q) ^ (ij.1 : ℕ)) • autCoeffs p.base.N (p.J.get ij.2) s

/-- The secret law: one ring element with independent coefficients from the base law. -/
noncomputable def secretLaw (p : Params) : PMF (Fin 1 → Fin p.base.N → ZMod p.base.q) :=
  ModuleLWE.secretLaw p.toModule

/-- The error law: one ring element per row, with independent coefficients from the base law. -/
noncomputable def errorLaw (p : Params) : PMF (Fin p.rows → Fin p.base.N → ZMod p.base.q) :=
  ModuleLWE.errorLaw p.toModule

/-- The real samples `(A, A s̄ + e − keyShift s̄)`: plain rows `(a_i, a_i s̄ + e_i)` and key rows
`(a_{k,i}, a_{k,i} s̄ − 2^i σ_k(s̄) + e_{k,i})`. -/
noncomputable def sampleLaw (p : Params) : PMF (ModuleLWE.Pair p.toModule) := do
  let s ← secretLaw p
  let A ← PMF.uniformOfFintype (Matrix (Fin p.rows) (Fin 1) (Fin p.base.N → ZMod p.base.q))
  let e ← errorLaw p
  return (A, Cslib.Crypto.ModuleLWE.sample A s e - keyShift p (s 0))

open SigabaNeo.DSL in
/-- **Circular Ring-LWE with automorphism keys** (Assumption 1): tell the real samples
`(A, A s̄ + e − keyShift s̄)` from uniform pairs `(A, u)`, encoded as Module-LWE pairs of rank `1`. -/
sigaba assumption Game where
  slots
    p : Params
  decision (real : Bool) :=
    s ← secretLaw p
    A ← $ Matrix (Fin p.rows) (Fin 1) (Fin p.base.N → ZMod p.base.q)
    e ← errorLaw p
    u ← $ (Fin p.rows → Fin p.base.N → ZMod p.base.q)
    send (Cslib.Crypto.ModuleLWE.encodeSample
      (A, if real then Cslib.Crypto.ModuleLWE.sample A s e - keyShift p (s 0) else u))

/-- The encoded real samples: the instances of the real world of `Game`. -/
noncomputable def realLaw (p : Params) : PMF (List Bool) := (Game p).law true

/-- The encoded uniform samples: the instances of the ideal world of `Game`. -/
noncomputable def idealLaw (p : Params) : PMF (List Bool) := (Game p).law false

/-- The real samples are `sampleLaw`, encoded. -/
theorem realLaw_eq (p : Params) :
    realLaw p = (sampleLaw p).map Cslib.Crypto.ModuleLWE.encodeSample := by
  simp [realLaw, DSL.AssumptionGame.law, Game, DSL.Prog.instanceLaw, sampleLaw, PMF.map_bind,
    PMF.bind_const, PMF.pure_map, DSL.uniform]
  rfl

/-- The uniform samples are Module-LWE's at rank `1`. -/
theorem idealLaw_eq (p : Params) : idealLaw p = ModuleLWE.idealLaw p.toModule := by
  rw [ModuleLWE.idealLaw_eq]
  simp [idealLaw, DSL.AssumptionGame.law, Game, DSL.Prog.instanceLaw, PMF.map_bind,
    PMF.bind_const, PMF.pure_map, DSL.uniform]
  rw [← Cslib.Probability.PMF.uniformOfFintype_prod, PMF.map_bind]
  congr 1
  funext A
  rw [PMF.map_comp]
  rfl

/-- **The security function**: decision Ring-LWE's at the underlying parameters. -/
def H (p : Params) : ℕ := RingLWE.H p.base

/-- Register a family of decision problems with the strength schedule chosen by the registry. -/
noncomputable def decision {Shape : Type} (params : Shape → ℕ → Params)
    (strength : Shape → Growth) : Assumption :=
  DSL.register Shape (fun θ n => Game (params θ n)) strength

/-- The registered decision problem: the encoded real samples against the encoded uniform ones. -/
theorem decision_problem {Shape : Type} (params : Shape → ℕ → Params) (strength : Shape → Growth)
    (θ : Shape) (n : ℕ) : (decision params strength).problem θ n =
      .decision (realLaw (params θ n)) (idealLaw (params θ n)) := rfl

/-! ### No automorphism keys: decision Ring-LWE -/

theorem toModule_nil (b : RingLWE.Params) (τ : ℕ) :
    (⟨b, [], τ⟩ : Params).toModule = b.toModule := rfl

theorem keyShift_nil (b : RingLWE.Params) (τ : ℕ) (s : Fin b.N → ZMod b.q) :
    keyShift ⟨b, [], τ⟩ s = 0 := by
  funext r
  refine Fin.addCases (fun i => ?_) (fun t => t.elim0) r
  rw [keyShift, Fin.addCases_left]; rfl

theorem realLaw_nil (b : RingLWE.Params) (τ : ℕ) :
    realLaw ⟨b, [], τ⟩ = ModuleLWE.realLaw b.toModule := by
  rw [realLaw_eq, ModuleLWE.realLaw_eq]
  unfold sampleLaw Cslib.Crypto.ModuleLWE.sampleLaw
  simp only [keyShift_nil, sub_zero]
  rfl

/-- Removing all key hints recovers the entire family of Ring-LWE games. -/
theorem decision_problem_nil {S : Type} (b : S → ℕ → RingLWE.Params)
    (τ : S → ℕ → ℕ) (strength : S → Growth) (θ : S) :
    (decision (fun i n => ⟨b i n, [], τ i n⟩) strength).problem θ =
      (RingLWE.decision b strength).problem θ := by
  funext n
  change Problem.decision (realLaw _) (idealLaw _) = _
  rw [realLaw_nil, idealLaw_eq]
  rfl

theorem hardAt_nil_iff {S : Type} (b : S → ℕ → RingLWE.Params)
    (τ : S → ℕ → ℕ) (strength : S → Growth) (θ : S) (t : Growth) :
    (decision (fun i n => ⟨b i n, [], τ i n⟩) strength).HardAt θ t ↔
      (RingLWE.decision b strength).HardAt θ t := by
  unfold Assumption.HardAt
  rw [decision_problem_nil]

end CircularRingLWE

end SigabaNeo.Lattices
