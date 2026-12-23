import SigabaNeoDSL
import SigabaNeoStd.Lattices.RingLWE
import MxxStd.Lattices.CircularQuadRLWE
import MxxStd.Lattices.CircularRGSW

/-!
# Fully Homomorphic Encryption (`FHE`) problems: Leveled BGV and Bootstrapped TFHE

Defines two SigabaNeo primitives and two closed problems corresponding to `mxx`'s concrete
FHE implementations (`crates/fhe/src/bgv.rs` and `crates/fhe/src/tfhe.rs`):

1. **`PublicKeyFHE` & `BgvFHE`**: leveled public-key BGV over the negacyclic plaintext ring
   `R_3 = ℤ_3[X]/(X^N + 1)` with binary gates `{add, sub, mul}`, hybrid relinearization, and
   modulus switching, backed by minimal standard-model assumptions:
   - `CircularQuadRLWE.Game` (public key + hybrid relinearization key over `R_{QP}`),
   - `RingLWE.Game` (2-sample Ring-LWE over `R_Q` for encryption randomness).
2. **`SecretKeyFHE` & `TfheFHE`**: bootstrapped symmetric-key CGGI TFHE over `Bool` with the
   universal `NAND` gate, backed by the minimal standard-model assumption:
   - `CircularRGSW.Game` (joint circular bootstrapping key `BK = RGSW_S(s_i)`, key-switching
     key `KSK = LWE_s(2^k S_j)`, and fresh LWE encryption samples).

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

/-- Hybrid relinearization gadget scalars `g_j = P · 2^j` (`j < bgvWQ κ`). -/
def bgvRelinGadget (κ : ℕ) : List ℕ :=
  (List.range (bgvWQ κ)).map (fun j => bgvP κ * 2 ^ j)

/-- Circular Ring-LWE parameters for BGV `(pk, rk)` over `R_{QP}` (`1` plain row + `wQ` relin rows). -/
def bgvCircParams (κ : ℕ) : CircularQuadRLWE.Params where
  base := {
    N := bgvN κ
    m := 1
    q := bgvQP κ
    error := .cbd (bgvEta κ)
    secret := .cbd 1
    q_pos := by unfold bgvQP; positivity
  }
  t := bgvT
  relinGadget := bgvRelinGadget κ
  rotKeys := []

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
  | .mul, (p, q) => ⟨CircularQuadRLWE.negacyclicMul p.coeffs q.coeffs⟩

/-- Function class of binary arithmetic gates over `R_3 = ℤ_3[X]/(X^N + 1)`. -/
def bgvCirc (κ : ℕ) : FunctionClass (BgvPoly (bgvN κ) × BgvPoly (bgvN κ)) (BgvPoly (bgvN κ)) where
  Desc := BgvGate
  eval := BgvGate.eval

/-- **Closed SigabaNeo problem for leveled RNS-BGV**: exact homomorphic evaluation of
`{add, sub, mul}` over `R_3` and exponential IND-CPA security from `CircularQuadRLWE` + `RingLWE`. -/
sigaba problem BgvFHE : PublicKeyFHE where
  Msg := BgvPoly (bgvN κ)
  Circ := bgvCirc κ
  PK SK Evk CT := ?
  implementation := ?
  Correct.δ := 0
  IndCPASecure.t := growth(2 ^ κ)
  cost KeyGen Enc Eval Dec := ?
  assumptions
    CircRLWE := CircularQuadRLWE.Game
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

/-- Joint Circular TFHE parameters (`BK`, `KSK`, and `κ + 1` fresh LWE samples). -/
def tfheCircParams (κ : ℕ) : CircularRGSW.Params where
  lwe := {
    n := tfheN κ
    m := tfheEncQueries κ + 1
    q := tfheQ κ
    error := .cbd (tfheEta κ)
    secret := .bounded 1
    q_pos := by unfold tfheQ; positivity
  }
  rlwe := {
    N := tfheRingN κ
    m := 0
    q := tfheQ κ
    error := .cbd (tfheEta κ)
    secret := .bounded 1
    q_pos := by unfold tfheQ; positivity
  }
  bkGadget := tfheGadget κ
  ksGadget := tfheGadget κ

/-- Universal Boolean `NAND` gate class for bootstrapped TFHE. -/
def tfheNandCirc : FunctionClass (Bool × Bool) Bool where
  Desc := Unit
  eval _ p := !(p.1 && p.2)

/-- **Closed SigabaNeo problem for bootstrapped CGGI TFHE**: `NAND` evaluation with failure
probability at most `1 / 2^κ` and exponential IND-CPA security from `CircularRGSW`. -/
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
    CircTFHE := CircularRGSW.Game
      p := tfheCircParams κ
      strength growth(2 ^ (32 * κ))

end MxxFHEPrimitive
