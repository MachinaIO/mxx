import Lattices.Trapdoor
import Lattices.Prob
import CslibFrontier.Foundations.Algebra.Negacyclic
import SigabaNeoDSL.Vocab.Bits

/-!
# Parameters for adaptive private-coin evasive RLWE

Diamond iO² (November 10, 2026), §§3.1–3.3. A schedule `p : ℕ → Params` fixes the ring,
matrix dimensions and error distribution at each security parameter. The sampler and
trapdoor algorithms are separate. Their state is encoded as private bit strings.
-/

namespace SigabaNeo.Lattices.AdaptiveEvasiveRLWE

open Cslib Cslib.Crypto Cslib.Probability SigabaNeo.DSL Turing.MultiTapeTM
open scoped NNReal Matrix

/-- One parameter choice. The error law is on whole integer polynomials, so its coefficients
need not be independent. -/
structure Params where
  n : ℕ
  q : ℕ
  k : ℕ
  mB : ℕ
  m' : ℕ
  χ : PMF (Negacyclic ℤ n)
  n_pow : ∃ d : ℕ, n = 2 ^ d
  q_ge : 3 ≤ q
  q_odd : Odd q

instance (p : Params) : NeZero p.q := ⟨(lt_of_lt_of_le (by decide : 0 < 3) p.q_ge).ne'⟩

abbrev R (p : Params) := Negacyclic ℤ p.n
abbrev Rq (p : Params) := Negacyclic (ZMod p.q) p.n
abbrev Row (p : Params) (m : ℕ) := Fin m → Rq p
abbrev Mat (p : Params) (m : ℕ) := Matrix (Fin p.k) (Fin m) (Rq p)
abbrev Public (p : Params) := Mat p p.mB
abbrev Target (p : Params) := Mat p p.m'
abbrev Secret (p : Params) := Row p p.k
abbrev Preimage (p : Params) := Matrix (Fin p.mB) (Fin p.m') (R p)

scoped instance : HasBits ℤ := ⟨encIntBin⟩

scoped instance {α : Type} [HasBits α] {n : ℕ} : HasBits (Negacyclic α n) :=
  ⟨Negacyclic.coeffsEquiv.toEmbedding.trans HasBits.enc⟩

/-- Coefficientwise reduction `R → Rq`. The preimage itself stays over `R`. -/
def modQ (p : Params) (x : R p) : Rq p :=
  Negacyclic.ofCoeffs fun i ↦ (x.coeffs i : ZMod p.q)

/-- Uniform strict PPT realization of an encoded law, using one machine for all inputs. -/
def PPTLaw {α : Type} (input : α ↪ Bits) (law : α → PMF Bits) : Prop :=
  ∃ f : α → ProbComp Bits, IsPPTOn input encBits f ∧ ∀ a, ProbComp.eval (f a) = law a

/-! ## The stateful private-coin sampler -/

/-- `(P, aux₀, private state)` from `Samp₀(1^κ)`. -/
abbrev Init (p : Params) := PMF (Target p × Bits × Bits)

/-- From private state and index `j`, return `(sⱼ, auxⱼ, next private state)`. -/
abbrev Step (p : Params) := Bits → Bits → PMF (Secret p × Bits × Bits)

/-- State size is measured against the entire input so far. Polynomial time per invocation
alone would allow repeated squaring of the state length. Only fresh queries reach `Samp₁`. -/
noncomputable def states {p : Params} (init : Init p) (step : Step p) (js : List Bits) :
    PMF Bits := do
  let (_, _, st) ← init
  js.foldlM (fun s j ↦ (step s j).map fun x ↦ x.2.2) st

/-- The same sampler is used in all four worlds. Neither stage gets `B`, the trapdoor,
the preimage, or the world bit. The security parameter can be retained in the state. -/
structure Sampler (p : ℕ → Params) where
  samp₀ : (κ : ℕ) → Init (p κ)
  samp₁ : (κ : ℕ) → Step (p κ)
  init_ppt : PPTLaw encUnary fun κ ↦ (samp₀ κ).map bits
  step_ppt : PPTLaw (encPair encUnary (encPair encBits encBits)) fun (κ, st, j) ↦
    (samp₁ κ st j).map bits
  state_bound : ∃ bound : Polynomial ℕ, ∀ κ js, js.Nodup →
    ∀ st ∈ (states (samp₀ κ) (samp₁ κ) js).support,
      st.length ≤ bound.eval (κ + js.length + (js.map List.length).sum)

/-! ## Trapdoors and Gaussian preimages (§3.2) -/

/-- Coefficients of the polynomials in each column, stacked by row. -/
def stack {α : Type} {n r m : ℕ} (M : Matrix (Fin r) (Fin m) (Negacyclic α n)) :
    Matrix (Fin (r * n)) (Fin m) α :=
  Matrix.of fun i j ↦
    let (a, b) := finProdFinEquiv.symm i
    (M a j).coeffs b

/-- The `k·n × mB·n` matrix representing multiplication by `B` on stacked coefficients. -/
def expand {p : Params} (B : Public p) :
    Matrix (Fin (p.k * p.n)) (Fin (p.mB * p.n)) (ZMod p.q) :=
  Matrix.of fun i j ↦
    let (a, b) := finProdFinEquiv.symm i
    let (c, d) := finProdFinEquiv.symm j
    rotMatrix (B a c).coeffs b d

/-- `TrapGen` receives the security parameter in unary and the row count. -/
def genInput (p : ℕ → Params) : ℕ ↪ Bits :=
  ⟨fun κ ↦ encPair encUnary encNat (κ, (p κ).k), fun _ _ h ↦
    congrArg Prod.fst ((encPair encUnary encNat).injective h)⟩

/-- The chosen width and the interface to `TrapGen` and `B⁻¹`. The experiment samples the
mathematical coset Gaussians. As in `Lattices.Trapdoor.Sampler`, a strict PPT implementation
of an unbounded Gaussian law is required to approximate it up to negligible statistical error.
The `some` in `gaussian` rules out empty cosets for generated trapdoors. -/
structure Trapdoors (p : ℕ → Params) where
  σ : ℕ → ℝ
  σ_pos : ∀ κ, 0 < σ κ
  trapGen : (κ : ℕ) → PMF (Public (p κ) × Bits)
  inv : (κ : ℕ) → Bits → Target (p κ) → PMF (Preimage (p κ))
  gen_ppt : PPTLaw (genInput p) fun κ ↦ (trapGen κ).map bits
  near_uniform : ∃ ε : ℕ → ℝ≥0, Negligible ε ∧ ∀ κ,
    CloseTo ((trapGen κ).map Prod.fst) (PMF.uniformOfFintype _) (ε κ)
  gaussian : ∀ κ B td, (B, td) ∈ (trapGen κ).support → ∀ P,
    (inv κ td P).map (some ∘ stack) =
      Trapdoor.preimage (expand B) (stack P) (σ κ) (σ_pos κ)
  inv_ppt : ∃ (f : ℕ × Bits × Bits → ProbComp Bits) (ε : ℕ → ℝ≥0),
    IsPPTOn (encPair encUnary (encPair encBits encBits)) encBits f ∧ Negligible ε ∧
      ∀ κ B td, (B, td) ∈ (trapGen κ).support → ∀ P,
        CloseTo (ProbComp.eval (f (κ, td, bits P))) ((inv κ td P).map bits) (ε κ)

/-! ## The coefficient representation really enforces `B K = P` -/

private theorem preimage_mul {n m r q : ℕ} {B : Matrix (Fin n) (Fin m) (ZMod q)}
    {P : Matrix (Fin n) (Fin r) (ZMod q)} {K : Matrix (Fin m) (Fin r) ℤ}
    {σ : ℝ} {hσ : 0 < σ} (hK : some K ∈ (Trapdoor.preimage B P σ hσ).support) :
    B * intMod q K = P := by
  rw [Trapdoor.preimage, PMF.support_map] at hK
  obtain ⟨o, ho, heq⟩ := hK
  cases o with
  | none => contradiction
  | some cols =>
    have hcols := support_sampleOptList _ (some cols) ho
    have hlen : cols.length = r := by simpa using List.Forall₂.length_eq hcols
    have he := Option.some.inj heq
    subst K
    ext i j
    have hj : j.val < cols.length := by simp [hlen]
    obtain ⟨d, hd, hs⟩ := List.Forall₂.get hcols hj (by simp)
    simp only [List.get_eq_getElem, List.getElem_map, List.getElem_finRange] at hd
    change (B *ᵥ fun a ↦ ((cols.getD j.val 0) a : ZMod q)) i = P i j
    rw [List.getD_eq_getElem _ _ hj]
    exact congrFun (cosetGauss_mem_coset B (fun i ↦ P i j) σ hσ hd hs) i

/-- Every integer preimage given to the postcondition machine satisfies the ring equation.
The proof uses the coset law and negacyclic multiplication, without a correctness premise. -/
theorem Trapdoors.correct {p : ℕ → Params} (trap : Trapdoors p) {κ : ℕ}
    {B : Public (p κ)} {td : Bits} (hB : (B, td) ∈ (trap.trapGen κ).support)
    {P : Target (p κ)} {K : Preimage (p κ)} (hK : K ∈ (trap.inv κ td P).support) :
    B * K.map (modQ (p κ)) = P := by
  have h : some (stack K) ∈
      (Trapdoor.preimage (expand B) (stack P) (trap.σ κ) (trap.σ_pos κ)).support := by
    rw [← trap.gaussian κ B td hB P, PMF.support_map]
    exact ⟨K, hK, rfl⟩
  ext i j t
  have he := congrFun (congrFun (preimage_mul h) (finProdFinEquiv (i, t))) j
  rw [Matrix.mul_apply, ← (finProdFinEquiv (m := (p κ).mB) (n := (p κ).n)).sum_comp,
    Fintype.sum_prod_type] at he
  simp only [expand, intMod, stack, Matrix.map_apply, Matrix.of_apply,
    Equiv.symm_apply_apply] at he
  simp only [Matrix.mul_apply, Matrix.map_apply, Negacyclic.coeffs_sum, Finset.sum_apply,
    Negacyclic.coeffs_mul, ← rotMatrix_mulVec, modQ]
  exact he

end SigabaNeo.Lattices.AdaptiveEvasiveRLWE
