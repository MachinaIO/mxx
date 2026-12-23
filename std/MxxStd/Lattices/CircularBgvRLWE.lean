import SigabaNeoStd.Lattices.RingLWE
import SigabaNeoStd.Lattices.Automorphism.Coeffs
import SigabaNeoDSL

/-!
# Circular Ring-LWE for leveled RNS-BGV (`CircularBgvRLWE`)

Minimal cryptographic assumption for single-key BGV with hybrid RNS relinearization and
optional Galois rotation keys (Brakerski–Gentry–Vaikuntanathan, ITCS 2012 / TOCT 2014;
Kim–Polyakov–Zucca, *Revisiting Homomorphic Encryption Schemes for Finite Fields*,
ePrint 2021/204, Appendix B.2.3, matching `crates/fhe/src/bgv.rs`).

Over the extended negacyclic ring `R_{QP} = ℤ_{QP}[X] / (X^N + 1)` with plaintext modulus `t`
coprime to `QP`, a secret `s ← χ_s`, uniform `a_i ∈ R_{QP}`, and errors `e_i ← χ_e`:

1. `m` plain BGV public-key rows `(a_i, s · a_i + t · e_i)`;
2. `|relinGadget|` relinearization key rows `(a_j, s · a_j + t · e_j + g_j · s²)` encrypting
   `s²` under `s` with hybrid CRT gadget scalars `g_j = P · (Q / Q_j)`;
3. for each rotation key `(k, gadget)` in `rotKeys`, `|gadget|` rows
   `(a_{k,j}, s · a_{k,j} + t · e_{k,j} + g_j · σ_k(s))` encrypting `σ_k(s)` under `s`.

When `relinGadget = []`, `rotKeys = []`, and `t = 1`, this assumption reduces identically
to standard decision `RingLWE` (`realLaw_nil`, `decision_problem_nil`).
-/

namespace SigabaNeo.Lattices

open Cslib Cslib.Probability

namespace CircularBgvRLWE

/-- Negacyclic polynomial multiplication in `ℤ_q[X] / (X^N + 1)` on coefficient vectors. -/
def negacyclicMul {N q : ℕ} [NeZero q] (a b : Fin N → ZMod q) : Fin N → ZMod q :=
  fun k =>
    Finset.univ.sum fun i : Fin N =>
      Finset.univ.sum fun j : Fin N =>
        if i.val + j.val = k.val then a i * b j
        else if i.val + j.val = k.val + N then -(a i * b j)
        else 0

/-- Concrete parameters of circular Ring-LWE for BGV. -/
structure Params where
  /-- Underlying Ring-LWE parameters (`N`, plain rows `m`, extended modulus `q = QP`, error/secret laws). -/
  base : RingLWE.Params
  /-- Plaintext modulus `t` scaling the error terms (`t · e`). -/
  t : ℕ := 1
  /-- Hybrid RNS relinearization gadget scalars `g_j` encrypting `s²` under `s`. -/
  relinGadget : List ℕ := []
  /-- Optional Galois rotation keys `(k, gadget)` encrypting `σ_k(s)` under `s`. -/
  rotKeys : List (ℕ × List ℕ) := []

/-- Flattened list of `(automorphism index, gadget scalar)` pairs for rotation keys. -/
def Params.rotEntries (p : Params) : List (ℕ × ℕ) :=
  p.rotKeys.flatMap fun (k, gs) => gs.map fun g => (k, g)

/-- Total number of Ring-LWE rows: plain PK rows + relinearization rows + rotation rows. -/
def Params.rows (p : Params) : ℕ :=
  p.base.m + (p.relinGadget.length + p.rotEntries.length)

/-- All rows viewed as one Module-LWE shape of rank `1`. -/
def Params.toModule (p : Params) : ModuleLWE.Params :=
  { N := p.base.N, rank := 1, m := p.rows, q := p.base.q,
    error := p.base.error, secret := p.base.secret, q_pos := p.base.q_pos }

instance (p : Params) : NeZero p.base.q := ⟨p.base.q_pos.ne'⟩

/-- Per-row circular payload shift:
- `0` on the `m` plain public-key rows;
- `g_j · s²` on the relinearization rows;
- `g_j · σ_k(s)` on the rotation key rows. -/
def keyShift (p : Params) (s : Fin p.base.N → ZMod p.base.q) :
    Fin p.rows → Fin p.base.N → ZMod p.base.q :=
  Fin.addCases (fun _ => 0) <|
    Fin.addCases
      (fun j => ((p.relinGadget.get j : ZMod p.base.q)) • negacyclicMul s s)
      (fun r =>
        let entry := p.rotEntries.get r
        ((entry.2 : ZMod p.base.q)) • autCoeffs p.base.N entry.1 s)

/-- Scale every error row by the plaintext modulus `t`. -/
def scaleErrors (p : Params) (e : Fin p.rows → Fin p.base.N → ZMod p.base.q) :
    Fin p.rows → Fin p.base.N → ZMod p.base.q :=
  fun r => (p.t : ZMod p.base.q) • e r

/-- Secret distribution: one ring element with independent coefficients from `p.base.secret`. -/
noncomputable def secretLaw (p : Params) : PMF (Fin 1 → Fin p.base.N → ZMod p.base.q) :=
  ModuleLWE.secretLaw p.toModule

/-- Error distribution: `p.rows` ring elements with independent coefficients from `p.base.error`. -/
noncomputable def errorLaw (p : Params) : PMF (Fin p.rows → Fin p.base.N → ZMod p.base.q) :=
  ModuleLWE.errorLaw p.toModule

/-- Real BGV circular Ring-LWE distribution `(A, A s + t · e + keyShift p s)`. -/
noncomputable def sampleLaw (p : Params) : PMF (ModuleLWE.Pair p.toModule) := do
  let s ← secretLaw p
  let A ← PMF.uniformOfFintype (Matrix (Fin p.rows) (Fin 1) (Fin p.base.N → ZMod p.base.q))
  let e ← errorLaw p
  return (A, Cslib.Crypto.ModuleLWE.sample A s (scaleErrors p e) + keyShift p (s 0))

open SigabaNeo.DSL in
/-- **Circular Ring-LWE for BGV**: distinguish `(A, A s + t · e + keyShift p s)` from uniform `(A, u)`. -/
sigaba assumption Game where
  slots
    p : Params
  decision (real : Bool) :=
    s ← secretLaw p
    A ← $ Matrix (Fin p.rows) (Fin 1) (Fin p.base.N → ZMod p.base.q)
    e ← errorLaw p
    u ← $ (Fin p.rows → Fin p.base.N → ZMod p.base.q)
    send (Cslib.Crypto.ModuleLWE.encodeSample
      (A, if real then Cslib.Crypto.ModuleLWE.sample A s (scaleErrors p e) + keyShift p (s 0) else u))

noncomputable def realLaw (p : Params) : PMF (List Bool) := (Game p).law true
noncomputable def idealLaw (p : Params) : PMF (List Bool) := (Game p).law false

theorem realLaw_eq (p : Params) :
    realLaw p = (sampleLaw p).map Cslib.Crypto.ModuleLWE.encodeSample := by
  simp [realLaw, DSL.AssumptionGame.law, Game, DSL.Prog.instanceLaw, sampleLaw, PMF.map_bind,
    PMF.bind_const, PMF.pure_map, DSL.uniform]
  rfl

theorem idealLaw_eq (p : Params) : idealLaw p = ModuleLWE.idealLaw p.toModule := by
  rw [ModuleLWE.idealLaw_eq]
  simp [idealLaw, DSL.AssumptionGame.law, Game, DSL.Prog.instanceLaw, PMF.map_bind,
    PMF.bind_const, PMF.pure_map, DSL.uniform]
  rw [← Cslib.Probability.PMF.uniformOfFintype_prod, PMF.map_bind]
  congr 1
  funext A
  rw [PMF.map_comp]
  rfl

/-- Register `CircularBgvRLWE.Game` along a shape-indexed parameter schedule. -/
noncomputable def decision {Shape : Type} (params : Shape → ℕ → Params)
    (strength : Shape → Growth) : Assumption :=
  DSL.register Shape (fun θ n => Game (params θ n)) strength

theorem decision_problem {Shape : Type} (params : Shape → ℕ → Params) (strength : Shape → Growth)
    (θ : Shape) (n : ℕ) : (decision params strength).problem θ n =
      .decision (realLaw (params θ n)) (idealLaw (params θ n)) := rfl

/-! ### Minimality: removing circular keys and setting `t = 1` recovers plain Ring-LWE -/

theorem toModule_nil (b : RingLWE.Params) :
    (⟨b, 1, [], []⟩ : Params).toModule = b.toModule := rfl

theorem keyShift_nil (b : RingLWE.Params) (s : Fin b.N → ZMod b.q) :
    keyShift ⟨b, 1, [], []⟩ s = 0 := by
  funext r
  refine Fin.addCases (fun i => ?_) (fun t => t.elim0) r
  rw [keyShift, Fin.addCases_left]; rfl

theorem scaleErrors_one (b : RingLWE.Params)
    (e : Fin (⟨b, 1, [], []⟩ : Params).rows → Fin b.N → ZMod b.q) :
    scaleErrors ⟨b, 1, [], []⟩ e = e := by
  funext r; simp [scaleErrors]

theorem realLaw_nil (b : RingLWE.Params) :
    realLaw ⟨b, 1, [], []⟩ = ModuleLWE.realLaw b.toModule := by
  rw [realLaw_eq, ModuleLWE.realLaw_eq]
  unfold sampleLaw Cslib.Crypto.ModuleLWE.sampleLaw
  simp only [keyShift_nil, add_zero, scaleErrors_one]
  rfl

theorem decision_problem_nil {S : Type} (b : S → ℕ → RingLWE.Params)
    (strength : S → Growth) (θ : S) :
    (decision (fun i n => ⟨b i n, 1, [], []⟩) strength).problem θ =
      (RingLWE.decision b strength).problem θ := by
  funext n
  change Problem.decision (realLaw _) (idealLaw _) = _
  rw [realLaw_nil, idealLaw_eq]
  rfl

end CircularBgvRLWE

end SigabaNeo.Lattices
