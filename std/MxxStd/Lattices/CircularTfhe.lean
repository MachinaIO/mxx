import SigabaNeoStd.Lattices.LWE
import SigabaNeoStd.Lattices.RingLWE
import SigabaNeoDSL

/-!
# Joint Circular LWE + RLWE for TFHE Bootstrapping & Key Switching (`CircularTfhe`)

Minimal cryptographic assumption for CGGI TFHE with bootstrapping and key switching
(Chillotti–Gama–Georgieva–Izabachène, ASIACRYPT 2016 / J. Cryptology 2020,
ePrint 2018/421 §§3–4, matching `crates/fhe/src/tfhe.rs`).

TFHE links two secrets in a circular 2-cycle `(s ↔ S)`:
- an LWE secret `s ∈ ℤ_q^n` (binary in `crates/fhe/src/tfhe.rs`), and
- an RLWE secret `S ∈ R_Q = ℤ_Q[X]/(X^N + 1)` (binary in `crates/fhe/src/tfhe.rs`).

The public evaluation key `evk = (BK, KSK)` together with `m` fresh LWE encryption samples
consists of:
1. **Bootstrapping key `BK`**: for each `i < n` and gadget digit `g_k ∈ bkGadget`, two RLWE
   samples under `S` forming `RGSW_S(s_i)`:
   - `(a⁰_{i,k}, S · a⁰_{i,k} + e⁰_{i,k} + g_k · s_i)` (encrypting constant polynomial `g_k · s_i`)
   - `(a¹_{i,k}, S · a¹_{i,k} + e¹_{i,k} - g_k · s_i · S)` (encrypting `-g_k · s_i · S`);
2. **Key-switching key `KSK`**: for each coefficient `j < N` of `S` and gadget digit
   `h_k ∈ ksGadget`, an LWE sample under `s`:
   `(a^{ks}_{j,k}, ⟨a^{ks}_{j,k}, s⟩ + e^{ks}_{j,k} + h_k · S_j) mod q`;
3. **Fresh LWE samples**: `m` standard LWE samples `(a_r, ⟨a_r, s⟩ + e_r) mod q` under `s`
   (supporting symmetric IND-CPA encryption oracle queries and challenge ciphertexts).

Because `BK` encrypts `s` under `S` and `KSK` encrypts `S` under `s`, standard LWE and RLWE
alone cannot break the cycle; joint circular security of `(BK, KSK, LWE)` is the minimal
standard assumption in CGGI16/CGGI20. When `bkGadget = []` and `ksGadget = []`, the assumption
reduces to plain decision `LWE`.
-/

namespace SigabaNeo.Lattices

open Cslib Cslib.Probability SigabaNeo.DSL

namespace CircularTfhe

/-- Concrete parameters of joint circular LWE + RLWE for TFHE. -/
structure Params where
  /-- LWE parameters (`n` secret dim, `m` fresh encryption samples, modulus `q`, error/secret laws). -/
  lwe : LWE.Params
  /-- RLWE parameters (`N` ring degree, `m` unused/ignored here, modulus `Q`, error/secret laws). -/
  rlwe : RingLWE.Params
  /-- RGSW bootstrapping gadget powers `B_g^k` encrypting `s_i` under `S`. -/
  bkGadget : List ℕ := []
  /-- LWE key-switching gadget powers `B_{ks}^k` encrypting `S_j` under `s`. -/
  ksGadget : List ℕ := []

instance (p : Params) : NeZero p.lwe.q := ⟨p.lwe.q_pos.ne'⟩
instance (p : Params) : NeZero p.rlwe.q := ⟨p.rlwe.q_pos.ne'⟩

/-- Number of RLWE rows in the bootstrapping key (`2 * n * |bkGadget|`). -/
def Params.bkRows (p : Params) : ℕ := p.lwe.n * (2 * p.bkGadget.length)

/-- Number of LWE rows in the key-switching key plus fresh LWE samples (`N * |ksGadget| + m`). -/
def Params.lweTotalRows (p : Params) : ℕ := p.rlwe.N * p.ksGadget.length + p.lwe.m

/-- Module-LWE view of the RLWE bootstrapping-key rows (rank `1`, degree `N`, modulus `Q`). -/
def Params.bkModule (p : Params) : ModuleLWE.Params :=
  { N := p.rlwe.N, rank := 1, m := p.bkRows, q := p.rlwe.q,
    error := p.rlwe.error, secret := p.rlwe.secret, q_pos := p.rlwe.q_pos }

/-- Module-LWE view of the LWE rows (KSK + fresh LWE samples: degree `1`, rank `n`, modulus `q`). -/
def Params.lweModule (p : Params) : ModuleLWE.Params :=
  { N := 1, rank := p.lwe.n, m := p.lweTotalRows, q := p.lwe.q,
    error := p.lwe.error, secret := p.lwe.secret, q_pos := p.lwe.q_pos }

/-- Constant polynomial `c` in `ℤ_Q[X]/(X^N + 1)` (coefficient 0 is `c`, others `0`). -/
def constPoly {N Q : ℕ} [NeZero Q] (c : ZMod Q) : Fin N → ZMod Q :=
  fun j => if j.val = 0 then c else 0

/-- Circular RGSW shift on each bootstrapping-key row:
for `i < n`, `side ∈ Fin 2`, `k < |bkGadget|`:
- `side = 0`: `+ g_k · s_i` (as a constant polynomial in `R_Q`);
- `side = 1`: `- g_k · s_i · S` (scalar multiple of the RLWE secret `S`). -/
def bkShift (p : Params)
    (s : Fin p.lwe.n → Fin 1 → ZMod p.lwe.q)
    (S : Fin p.rlwe.N → ZMod p.rlwe.q) :
    Fin p.bkRows → Fin p.rlwe.N → ZMod p.rlwe.q :=
  fun row =>
    let pair := finProdFinEquiv.symm row
    let si : ℕ := (s pair.1 0).val
    let sideIdx := finProdFinEquiv.symm pair.2
    let g : ℕ := p.bkGadget.get sideIdx.2
    let sc : ZMod p.rlwe.q := (g * si : ℕ)
    if sideIdx.1.val = 0 then constPoly sc else -(sc • S)

/-- Circular key-switching shift on the LWE rows:
- First `N * |ksGadget|` rows (KSK): `h_k · S_j` embedded into `ℤ_q`;
- Last `m` rows (fresh LWE samples): `0`. -/
def lweShift (p : Params) (S : Fin p.rlwe.N → ZMod p.rlwe.q) :
    Fin p.lweTotalRows → Fin 1 → ZMod p.lwe.q :=
  Fin.addCases
    (fun r =>
      let jk := finProdFinEquiv.symm r
      let Sj : ℕ := (S jk.1).val
      let h : ℕ := p.ksGadget.get jk.2
      fun _ => (h * Sj : ℕ))
    (fun _ => 0)

/-- Binary `{0, 1}` coefficient distribution embedded in `ZMod q`. -/
noncomputable def binaryCoeff (q : ℕ) [NeZero q] : PMF (ZMod q) :=
  (PMF.uniformOfFintype Bool).map fun b => if b then (1 : ZMod q) else 0

/-- Binary LWE secret law `s ∈ {0, 1}^n` (matching `crates/fhe/src/tfhe.rs`). -/
noncomputable def lweSecretLaw (p : Params) : PMF (Fin p.lwe.n → Fin 1 → ZMod p.lwe.q) :=
  (PMF.uniformOfFintype (Fin p.lwe.n → Bool)).map fun bs i _ => if bs i then 1 else 0

/-- Binary RLWE secret law `S ∈ {0, 1}^N` (matching `crates/fhe/src/tfhe.rs`). -/
noncomputable def rlweSecretLaw (p : Params) : PMF (Fin 1 → Fin p.rlwe.N → ZMod p.rlwe.q) :=
  (PMF.uniformOfFintype (Fin p.rlwe.N → Bool)).map fun bs _ j => if bs j then 1 else 0

/-- Joint real sample `(BK, KSK || LWE)`. -/
noncomputable def sampleLaw (p : Params) :
    PMF (ModuleLWE.Pair p.bkModule × ModuleLWE.Pair p.lweModule) := do
  let s ← lweSecretLaw p
  let S ← rlweSecretLaw p
  let Abk ← PMF.uniformOfFintype (Matrix (Fin p.bkRows) (Fin 1) (Fin p.rlwe.N → ZMod p.rlwe.q))
  let ebk ← ModuleLWE.errorLaw p.bkModule
  let Alwe ← PMF.uniformOfFintype (Matrix (Fin p.lweTotalRows) (Fin p.lwe.n) (Fin 1 → ZMod p.lwe.q))
  let elwe ← ModuleLWE.errorLaw p.lweModule
  let bk : ModuleLWE.Pair p.bkModule :=
    (Abk, Cslib.Crypto.ModuleLWE.sample Abk S ebk + bkShift p s (S 0))
  let lwe : ModuleLWE.Pair p.lweModule :=
    (Alwe, Cslib.Crypto.ModuleLWE.sample Alwe s elwe + lweShift p (S 0))
  return (bk, lwe)

/-- Canonical bitstring encoding of a joint `(BK, KSK || LWE)` sample. -/
def encodeJoint (p : Params) (x : ModuleLWE.Pair p.bkModule × ModuleLWE.Pair p.lweModule) : Bits :=
  encodeTuple [Cslib.Crypto.ModuleLWE.encodeSample x.1, Cslib.Crypto.ModuleLWE.encodeSample x.2]

/-- **Joint Circular TFHE assumption**: distinguish real `(BK, KSK || LWE)` from independent uniform pairs. -/
sigaba assumption Game where
  slots
    p : Params
  decision (real : Bool) :=
    s ← lweSecretLaw p
    S ← rlweSecretLaw p
    Abk ← $ Matrix (Fin p.bkRows) (Fin 1) (Fin p.rlwe.N → ZMod p.rlwe.q)
    ebk ← ModuleLWE.errorLaw p.bkModule
    ubk ← $ (Fin p.bkRows → Fin p.rlwe.N → ZMod p.rlwe.q)
    Alwe ← $ Matrix (Fin p.lweTotalRows) (Fin p.lwe.n) (Fin 1 → ZMod p.lwe.q)
    elwe ← ModuleLWE.errorLaw p.lweModule
    ulwe ← $ (Fin p.lweTotalRows → Fin 1 → ZMod p.lwe.q)
    send (encodeJoint p (
      (Abk, if real then Cslib.Crypto.ModuleLWE.sample Abk S ebk + bkShift p s (S 0) else ubk),
      (Alwe, if real then Cslib.Crypto.ModuleLWE.sample Alwe s elwe + lweShift p (S 0) else ulwe)))

noncomputable def realLaw (p : Params) : PMF (List Bool) := (Game p).law true
noncomputable def idealLaw (p : Params) : PMF (List Bool) := (Game p).law false

theorem realLaw_eq (p : Params) :
    realLaw p = (sampleLaw p).map (encodeJoint p) := by
  simp [realLaw, DSL.AssumptionGame.law, Game, DSL.Prog.instanceLaw, sampleLaw, PMF.map_bind,
    PMF.bind_const, PMF.pure_map, DSL.uniform]

/-- Register `CircularTfhe.Game` along a shape-indexed parameter schedule. -/
noncomputable def decision {Shape : Type} (params : Shape → ℕ → Params)
    (strength : Shape → Growth) : Assumption :=
  DSL.register Shape (fun θ n => Game (params θ n)) strength

theorem decision_problem {Shape : Type} (params : Shape → ℕ → Params) (strength : Shape → Growth)
    (θ : Shape) (n : ℕ) : (decision params strength).problem θ n =
      .decision (realLaw (params θ n)) (idealLaw (params θ n)) := rfl

end CircularTfhe

end SigabaNeo.Lattices
