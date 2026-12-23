import SigabaNeoDSL
import SigabaNeoStd.Lattices.RingLWE
import MxxStd.Lattices.GeneralCircularRLWE

/-!
# Fully Homomorphic Encryption (`FHE`) problems: Leveled BGV and Bootstrapped TFHE

Defines two SigabaNeo primitives and two closed problems for `mxx`'s FHE schemes:

1. **`PublicKeyFHE` & `BgvFHE`**: leveled public-key BGV over the negacyclic plaintext ring
   `R_3 = ℤ_3[X]/(X^N + 1)` with binary gates `{add, sub, mul}`, hybrid relinearization, and
   modulus switching, proving standard `PublicKeyFHE.IndCPASecure` from:
   - `GeneralCircularRLWE.Game` (single-component RLWE over `R_{QP}` with quadratic shift `g_j · s²`),
   - `RingLWE.Game` (2-sample Ring-LWE over `R_Q` for encryption randomness).
2. **`SecretKeyFHE` & `TfheFHE`**: bootstrapped symmetric-key CGGI TFHE over `Bool` with the
   universal `NAND` gate, proving standard `SecretKeyFHE.IndCPASecure` from:
   - `GeneralCircularRLWE.Game` (two-component coupled RLWE/LWE instance with public shifts
     `(g_k · s_i, -g_k · s_i · S)` and `h_k · S_j`).

All parameters grow polynomially in the security parameter `κ`, with zero `partial` definitions.
-/

namespace MxxFHEPrimitive

open SigabaNeo SigabaNeo.DSL SigabaNeo.Lattices

/-! ## Primitives -/

/-- Public-key leveled/fully homomorphic encryption for a class of 2-input circuits. -/
sigaba primitive PublicKeyFHE where
  types
    PK SK Evk Msg CT
    Circ ⊆ (Msg × Msg) → Msg
  given (unary κ)

  algorithms
    KeyGen ()                                        → (pk : PK, sk : SK, evk : Evk) randomized
    Enc    (pk : PK, μ : Msg)                        → (ct : CT)                     randomized
    Eval   (evk : Evk, C : Circ, ct₁ : CT, ct₂ : CT) → (ct : CT)
    Dec    (sk : SK, ct : CT)                        → (μ : Msg)

  game EvalError :=
    ((C : Circ), (μ₁ : Msg), (μ₂ : Msg)) ← receive
    (pk, sk, evk) ← KeyGen
    ct₁ ← Enc pk μ₁
    ct₂ ← Enc pk μ₂
    ct  ← Eval evk C ct₁ ct₂
    μ'  ← Dec sk ct
    return μ' ≠ C (μ₁, μ₂)

  game IndCPA (b : Bool) :=
    (pk, _, evk) ← KeyGen
    send (pk, evk)
    oracle Challenge (μ₀ : Msg, μ₁ : Msg) once := Enc pk (if b then μ₁ else μ₀)

  requirement Correct (δ : ℝ) := Pr[EvalError] ≤ δ
  requirement IndCPASecure (t : Growth) := DecisionHard IndCPA at t

/-- Secret-key bootstrapped homomorphic encryption for a class of 2-input circuits. -/
sigaba primitive SecretKeyFHE where
  types
    SK Evk Msg CT
    Circ ⊆ (Msg × Msg) → Msg
  given (unary κ)

  algorithms
    KeyGen ()                                        → (sk : SK, evk : Evk) randomized
    Enc    (sk : SK, μ : Msg)                        → (ct : CT)            randomized
    Eval   (evk : Evk, C : Circ, ct₁ : CT, ct₂ : CT) → (ct : CT)
    Dec    (sk : SK, ct : CT)                        → (μ : Msg)

  game EvalError :=
    ((C : Circ), (μ₁ : Msg), (μ₂ : Msg)) ← receive
    (sk, evk) ← KeyGen
    ct₁ ← Enc sk μ₁
    ct₂ ← Enc sk μ₂
    ct  ← Eval evk C ct₁ ct₂
    μ'  ← Dec sk ct
    return μ' ≠ C (μ₁, μ₂)

  game IndCPA (qEnc : ℕ → ℕ) (b : Bool) :=
    (sk, evk) ← KeyGen
    send evk
    oracle EncO (μ : Msg) limit (qEnc κ) := Enc sk μ
    oracle Challenge (μ₀ : Msg, μ₁ : Msg) once := Enc sk (if b then μ₁ else μ₀)

  requirement Correct (t : Growth) := Pr[EvalError] ≤ 1 / t
  requirement IndCPASecure (qEnc : ℕ → ℕ) (t : Growth) := DecisionHard (IndCPA qEnc) at t

/-! ## BGV Plaintext Ring, Gates, and Parameters -/

/-- Plaintext modulus `t = 3` (coprime to every power-of-two ciphertext modulus `2^K`). -/
abbrev bgvT : ℕ := 3

/-- Power-of-two ring dimension `N(κ) = 2^{⌈log₂(κ+2)⌉}`, linear in `κ`. -/
def bgvN (κ : ℕ) : ℕ := 2 ^ Nat.size (κ + 1)

/-- Half bit-width of the post-modulus-switching ciphertext modulus `Q_low = 4^{bgvLowHalf κ}`. -/
def bgvLowHalf (κ : ℕ) : ℕ := 10 + 4 * Nat.size (κ + 1)

/-- Half bit-width of the dropped modulus-switching factor `q_drop = 4^{bgvDropHalf κ}`. -/
def bgvDropHalf (κ : ℕ) : ℕ := 10 + 4 * Nat.size (κ + 1)

/-- Half bit-width of the fresh ciphertext modulus `Q = Q_low · q_drop = 4^{bgvQHalf κ}`. -/
def bgvQHalf (κ : ℕ) : ℕ := bgvLowHalf κ + bgvDropHalf κ

/-- Half bit-width of the hybrid relinearization auxiliary modulus `P = 4^{bgvPHalf κ}`. -/
def bgvPHalf (κ : ℕ) : ℕ := 8 + 3 * Nat.size (κ + 1)

def bgvWLow (κ : ℕ) : ℕ := 2 * bgvLowHalf κ
def bgvWDrop (κ : ℕ) : ℕ := 2 * bgvDropHalf κ
def bgvWQ (κ : ℕ) : ℕ := 2 * bgvQHalf κ
def bgvWP (κ : ℕ) : ℕ := 2 * bgvPHalf κ
def bgvWQP (κ : ℕ) : ℕ := bgvWQ κ + bgvWP κ

def bgvQLow (κ : ℕ) : ℕ := 2 ^ bgvWLow κ
def bgvQDrop (κ : ℕ) : ℕ := 2 ^ bgvWDrop κ
def bgvQ (κ : ℕ) : ℕ := 2 ^ bgvWQ κ
def bgvP (κ : ℕ) : ℕ := 2 ^ bgvWP κ
def bgvQP (κ : ℕ) : ℕ := 2 ^ bgvWQP κ

/-- CBD error parameter `η(κ) = κ + 1`. -/
def bgvEta (κ : ℕ) : ℕ := κ + 1

/-- Negacyclic polynomial multiplication in `ℤ_q[X] / (X^N + 1)` on coefficient vectors. -/
def negacyclicMul {N q : ℕ} [NeZero q] (a b : Fin N → ZMod q) : Fin N → ZMod q :=
  fun k =>
    Finset.univ.sum fun i : Fin N =>
      Finset.univ.sum fun j : Fin N =>
        if i.val + j.val = k.val then a i * b j
        else if i.val + j.val = k.val + N then -(a i * b j)
        else 0

/-- Hybrid relinearization gadget scalars `g_j = P · 2^j` (`j < bgvWQ κ`). -/
def bgvRelinGadget (κ : ℕ) : List ℕ :=
  (List.range (bgvWQ κ)).map (fun j => bgvP κ * 2 ^ j)

/-- Total Ring-LWE rows in `bgvCircParams`: `1` plain row + `bgvWQ κ` quadratic-shifted rows. -/
def bgvCircRows (κ : ℕ) : ℕ := 1 + (bgvRelinGadget κ).length

/-- Underlying rank-1 Module-LWE shape over `R_{QP}` for `bgvCircParams`. -/
def bgvCircMod (κ : ℕ) : ModuleLWE.Params where
  N := bgvN κ
  rank := 1
  m := bgvCircRows κ
  q := bgvQP κ
  error := .cbd (bgvEta κ)
  secret := .cbd 1
  q_pos := by unfold bgvQP; positivity

/-- Single `GeneralCircularRLWE` component for BGV (`R_{QP}`, error scale `t = 3`). -/
noncomputable abbrev bgvCircComp (κ : ℕ) : GeneralCircularRLWE.Component :=
  { mod := bgvCircMod κ, errorScale := bgvT }

/-- Public shift function for BGV: `0` on row `0`, `g_j · s²` on row `1 + j`. -/
def bgvCircShift (κ : ℕ) (s : Fin 1 → Fin (bgvN κ) → ZMod (bgvQP κ)) :
    Fin (bgvCircRows κ) → Fin (bgvN κ) → ZMod (bgvQP κ) :=
  letI : NeZero (bgvQP κ) := ⟨by unfold bgvQP; positivity⟩
  Fin.addCases (fun _ => 0) fun j =>
    (((bgvRelinGadget κ).get j : ℕ) : ZMod (bgvQP κ)) • negacyclicMul (s 0) (s 0)

/-- General Circular RLWE parameters for BGV over `R_{QP}` (`1` plain row + `wQ` shifted rows). -/
noncomputable def bgvCircParams (κ : ℕ) : GeneralCircularRLWE.Params :=
  GeneralCircularRLWE.Params.single (bgvCircComp κ) (bgvCircShift κ)

/-- 2-sample Ring-LWE parameters over `R_Q` for BGV encryption randomness `(u, e₁, e₂)`. -/
def bgvEncParams (κ : ℕ) : RingLWE.Params where
  N := bgvN κ
  m := 2
  q := bgvQ κ
  error := .cbd (bgvEta κ)
  secret := .cbd 1
  q_pos := by unfold bgvQ; positivity

/-- Plaintext polynomial in `R_3 = ℤ_3[X] / (X^N + 1)` with fixed 2-bit-per-coefficient encoding. -/
structure BgvPoly (N : ℕ) where
  coeffs : Fin N → ZMod bgvT
  deriving DecidableEq

/-- Fixed 2-bit encoding of a residue in `ℤ_3`: `0 ↦ 00`, `1 ↦ 10`, `2 ↦ 01`. -/
def encodeZMod3 (x : ZMod bgvT) : List Bool :=
  match x.val with
  | 0 => [false, false]
  | 1 => [true, false]
  | _ => [false, true]

theorem encodeZMod3_injective : Function.Injective encodeZMod3 := by
  intro a b h
  have ha : a.val < 3 := a.val_lt
  have hb : b.val < 3 := b.val_lt
  apply ZMod.val_injective 3
  unfold encodeZMod3 at h
  rcases a with ⟨av, hav⟩
  rcases b with ⟨bv, hbv⟩
  simp only [ZMod.val_natCast, Nat.mod_eq_of_lt hav, Nat.mod_eq_of_lt hbv] at h ⊢
  match av, hav, bv, hbv with
  | 0, _, 0, _ => rfl
  | 1, _, 1, _ => rfl
  | 2, _, 2, _ => rfl
  | 0, _, 1, _ | 0, _, 2, _ | 1, _, 0, _ | 1, _, 2, _ | 2, _, 0, _ | 2, _, 1, _ => cases h

@[simp] theorem encodeZMod3_length (x : ZMod bgvT) : (encodeZMod3 x).length = 2 := by
  have hx : x.val < 3 := x.val_lt
  rcases (show x.val = 0 ∨ x.val = 1 ∨ x.val = 2 by omega) with h | h | h <;>
    simp [encodeZMod3, h]

private theorem flatMap_fixed_inj {α : Type} {f : α → List Bool} {k : ℕ}
    (hf : Function.Injective f) (hl : ∀ x, (f x).length = k) :
    ∀ {xs ys : List α}, xs.length = ys.length → xs.flatMap f = ys.flatMap f → xs = ys
  | [], [], _, _ => rfl
  | x :: xs, y :: ys, hlen, h => by
    simp only [List.flatMap_cons] at h
    have hxy : f x = f y ∧ xs.flatMap f = ys.flatMap f :=
      List.append_inj h ((hl x).trans (hl y).symm)
    rw [hf hxy.1, flatMap_fixed_inj hf hl (by simpa using hlen) hxy.2]

instance {N : ℕ} : HasBits (BgvPoly N) where
  enc :=
    ⟨fun p => (List.ofFn p.coeffs).flatMap encodeZMod3, by
      intro p q h
      cases p; cases q
      congr 1
      have hlist := flatMap_fixed_inj encodeZMod3_injective encodeZMod3_length
        (by simp) h
      exact List.ofFn_injective hlist⟩

/-- Supported homomorphic binary gates in `BgvFHE`. -/
inductive BgvGate where
  | add
  | sub
  | mul
  deriving DecidableEq, Repr

instance : HasBits BgvGate where
  enc :=
    ⟨fun g => match g with
      | .add => [false, false]
      | .sub => [true, false]
      | .mul => [false, true],
     by intro a b h; cases a <;> cases b <;> simp at h ⊢⟩

/-- Homomorphic evaluation of a BGV gate on `R_3 × R_3`. -/
def BgvGate.eval {N : ℕ} : BgvGate → BgvPoly N × BgvPoly N → BgvPoly N
  | .add, (p, q) => ⟨fun i => p.coeffs i + q.coeffs i⟩
  | .sub, (p, q) => ⟨fun i => p.coeffs i - q.coeffs i⟩
  | .mul, (p, q) => ⟨negacyclicMul p.coeffs q.coeffs⟩

/-- Function class of binary arithmetic gates over `R_3 = ℤ_3[X]/(X^N + 1)`. -/
def bgvCirc (κ : ℕ) : FunctionClass (BgvPoly (bgvN κ) × BgvPoly (bgvN κ)) (BgvPoly (bgvN κ)) where
  Desc := BgvGate
  eval := BgvGate.eval

/-- **Closed SigabaNeo problem for leveled RNS-BGV**: exact homomorphic evaluation of
`{add, sub, mul}` over `R_3` and exponential IND-CPA security from `GeneralCircularRLWE` + `RingLWE`. -/
sigaba problem BgvFHE : PublicKeyFHE where
  Msg := BgvPoly (bgvN κ)
  Circ := bgvCirc κ
  PK SK Evk CT := ?
  implementation := ?
  Correct.δ := 0
  IndCPASecure.t := growth(2 ^ κ)
  cost KeyGen Enc Eval Dec := ?
  assumptions
    CircRLWE := GeneralCircularRLWE.Game
      p := bgvCircParams κ
      strength growth(2 ^ (32 * κ))
    EncRLWE := RingLWE.Game
      p := bgvEncParams κ
      strength growth(2 ^ (32 * κ))

/-! ## TFHE Parameters and Problem -/

/-- LWE secret dimension `n(κ) = κ + 1`. -/
def tfheN (κ : ℕ) : ℕ := κ + 1

/-- Power-of-two RLWE ring dimension `N(κ) = 2^{⌈log₂(4(κ+2)+1)⌉}`, satisfying `4(n+1) < N`. -/
def tfheRingN (κ : ℕ) : ℕ := 2 ^ Nat.size (4 * (κ + 2))

/-- Modulus bit-width `K(κ) = 16 + 6 · ⌈log₂(κ+2)⌉` (`q = Q = 2^K`). -/
def tfheW (κ : ℕ) : ℕ := 16 + 6 * Nat.size (κ + 1)

def tfheQ (κ : ℕ) : ℕ := 2 ^ tfheW κ
def tfheDelta (κ : ℕ) : ℕ := 2 ^ (tfheW κ - 3)
def tfheEta (κ : ℕ) : ℕ := κ + 1

/-- Encryption oracle query bound in `SecretKeyFHE.IndCPA`. -/
def tfheEncQueries (κ : ℕ) : ℕ := κ

/-- Base-2 gadget powers `[1, 2, ..., 2^{K-1}]` for bootstrapping and key switching. -/
def tfheGadget (κ : ℕ) : List ℕ :=
  (List.range (tfheW κ)).map (fun k => 2 ^ k)

/-- Number of RLWE rows in TFHE's first `GeneralCircularRLWE` component (`2 * n * |gadget|`). -/
def tfheBkRows (κ : ℕ) : ℕ := tfheN κ * (2 * (tfheGadget κ).length)

/-- Number of LWE rows in TFHE's second `GeneralCircularRLWE` component (`N * |gadget| + qEnc + 1`). -/
def tfheLweTotalRows (κ : ℕ) : ℕ := tfheRingN κ * (tfheGadget κ).length + (tfheEncQueries κ + 1)

/-- Module-LWE shape for TFHE's RLWE component (`rank = 1`, degree `N`, modulus `Q`). -/
def tfheBkMod (κ : ℕ) : ModuleLWE.Params where
  N := tfheRingN κ
  rank := 1
  m := tfheBkRows κ
  q := tfheQ κ
  error := .cbd (tfheEta κ)
  secret := .bounded 1
  q_pos := by unfold tfheQ; positivity

/-- Module-LWE shape for TFHE's LWE component (`N = 1`, rank `n`, modulus `Q`). -/
def tfheLweMod (κ : ℕ) : ModuleLWE.Params where
  N := 1
  rank := tfheN κ
  m := tfheLweTotalRows κ
  q := tfheQ κ
  error := .cbd (tfheEta κ)
  secret := .bounded 1
  q_pos := by unfold tfheQ; positivity

/-- First `GeneralCircularRLWE` component for TFHE (RLWE with binary secret `S ∈ {0,1}^N`). -/
noncomputable abbrev tfheBkComp (κ : ℕ) : GeneralCircularRLWE.Component :=
  { mod := tfheBkMod κ, secret := GeneralCircularRLWE.binarySecretLaw (tfheBkMod κ) }

/-- Second `GeneralCircularRLWE` component for TFHE (LWE with binary secret `s ∈ {0,1}^n`). -/
noncomputable abbrev tfheLweComp (κ : ℕ) : GeneralCircularRLWE.Component :=
  { mod := tfheLweMod κ, secret := GeneralCircularRLWE.binarySecretLaw (tfheLweMod κ) }

/-- Constant polynomial `c` in `ℤ_Q[X]/(X^N + 1)` (coefficient 0 is `c`, others `0`). -/
def tfheConstPoly {N Q : ℕ} [NeZero Q] (c : ZMod Q) : Fin N → ZMod Q :=
  fun j => if j.val = 0 then c else 0

/-- Public shift function on TFHE's RLWE component:
for `i < n`, `side ∈ Fin 2`, `k < |gadget|`:
- `side = 0`: `+ 2^k · s_i` (as a constant polynomial in `R_Q`);
- `side = 1`: `- 2^k · s_i · S`. -/
def tfheBkShift (κ : ℕ)
    (S : Fin 1 → Fin (tfheRingN κ) → ZMod (tfheQ κ))
    (s : Fin (tfheN κ) → Fin 1 → ZMod (tfheQ κ)) :
    Fin (tfheBkRows κ) → Fin (tfheRingN κ) → ZMod (tfheQ κ) :=
  letI : NeZero (tfheQ κ) := ⟨by unfold tfheQ; positivity⟩
  fun row =>
    let pair := finProdFinEquiv.symm row
    let si : ℕ := (s pair.1 0).val
    let sideIdx := finProdFinEquiv.symm pair.2
    let g : ℕ := (tfheGadget κ).get sideIdx.2
    let sc : ZMod (tfheQ κ) := (g * si : ℕ)
    if sideIdx.1.val = 0 then tfheConstPoly sc else -(sc • S 0)

/-- Public shift function on TFHE's LWE component:
- First `N * |gadget|` rows: `2^k · S_j`;
- Last `qEnc + 1` rows: `0`. -/
def tfheLweShift (κ : ℕ)
    (S : Fin 1 → Fin (tfheRingN κ) → ZMod (tfheQ κ))
    (_ : Fin (tfheN κ) → Fin 1 → ZMod (tfheQ κ)) :
    Fin (tfheLweTotalRows κ) → Fin 1 → ZMod (tfheQ κ) :=
  Fin.addCases
    (fun r =>
      let jk := finProdFinEquiv.symm r
      let Sj : ℕ := (S 0 jk.1).val
      let h : ℕ := (tfheGadget κ).get jk.2
      fun _ => (h * Sj : ℕ))
    (fun _ => 0)

/-- General Circular RLWE parameters for bootstrapped TFHE (2-component coupled RLWE + LWE). -/
noncomputable def tfheCircParams (κ : ℕ) : GeneralCircularRLWE.Params :=
  GeneralCircularRLWE.Params.pair (tfheBkComp κ) (tfheLweComp κ) (tfheBkShift κ) (tfheLweShift κ)

/-- Universal Boolean `NAND` gate class for bootstrapped TFHE. -/
def tfheNandCirc : FunctionClass (Bool × Bool) Bool where
  Desc := Unit
  eval _ p := !(p.1 && p.2)

/-- **Closed SigabaNeo problem for bootstrapped CGGI TFHE**: `NAND` evaluation with failure
probability at most `1 / 2^κ` and exponential IND-CPA security from `GeneralCircularRLWE`. -/
sigaba problem TfheFHE : SecretKeyFHE where
  Msg := Bool
  Circ := tfheNandCirc
  SK Evk CT := ?
  implementation := ?
  Correct.t := growth(2 ^ κ)
  IndCPASecure.qEnc := tfheEncQueries
  IndCPASecure.t := growth(2 ^ κ)
  cost KeyGen Enc Eval Dec := ?
  assumptions
    CircTFHE := GeneralCircularRLWE.Game
      p := tfheCircParams κ
      strength growth(2 ^ (32 * κ))

end MxxFHEPrimitive
