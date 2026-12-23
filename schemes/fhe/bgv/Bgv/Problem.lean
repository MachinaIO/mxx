import FHE
import Lattices.RingLWE
import Lattices.GeneralCircularRLWE

/-!
# Leveled RNS-BGV Problem (`Bgv.Problem`)

Concrete lattice parameters, plaintext ring `R_3 = ℤ_3[X]/(X^N + 1)`, binary gate class
`{add, sub, mul}`, and closed SigabaNeo problem `Bgv.BgvFHE : FHE.PublicKeyFHE` backed by
`GeneralCircularRLWE` and `RingLWE`.
-/

namespace Bgv

open FHE SigabaNeo SigabaNeo.DSL SigabaNeo.Lattices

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

end Bgv
