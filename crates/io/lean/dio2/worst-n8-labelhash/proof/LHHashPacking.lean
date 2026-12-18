import LHStepInput

/-!
# Arithmetic of the exported four-bit label packing

The exported recurrence uses the literal coefficient two. Its normalization must be
accounted for before using the monomial field of `StepInput`. These algebraic facts do not
assert that a complete exported run realizes any particular hash state.
-/

set_option autoImplicit false

namespace LHProof

open Mxx.Primitives MxxRuntime MxxExponentLut

/-- The literal recurrence in the label-hash export, at one scalar matrix entry. -/
def hashPack {R : Type*} [CommRing R] (p chi x : R) : R :=
  2 * (p + p * x) + (chi - chi * x)

/-- A positive signed chi value contributes a factor four and the zero bit. -/
theorem hashPack_pos {R : Type*} [CommRing R] (p x : R) :
    hashPack p (2 * p) x = 4 * p := by
  unfold hashPack
  ring

/-- A negative signed chi value contributes a factor four and the set bit. -/
theorem hashPack_neg {R : Type*} [CommRing R] (p x : R) :
    hashPack p (-2 * p) x = 4 * p * x := by
  unfold hashPack
  ring

/-- The chi polynomial on three signs is a signed two. -/
theorem hashChi_sign {R : Type*} [CommRing R] (a b c : R)
    (ha : a = 1 ∨ a = -1) (hb : b = 1 ∨ b = -1) (hc : c = 1 ∨ c = -1) :
    a - b + a * c + b * c = 2 ∨ a - b + a * c + b * c = -2 := by
  rcases ha with rfl | rfl <;> rcases hb with rfl | rfl <;>
    rcases hc with rfl | rfl <;> norm_num

/-- Four consecutive packing operations retain the scale `4^4 = 256`. -/
theorem hashPack_four {R : Type*} [CommRing R] (x : R) (b0 b1 b2 b3 : Bool) :
    let p0 : R := 1
    let p1 := hashPack p0 ((if b0 then -2 else 2) * p0) x
    let p2 := hashPack p1 ((if b1 then -2 else 2) * p1) (x ^ 2)
    let p3 := hashPack p2 ((if b2 then -2 else 2) * p2) (x ^ 4)
    hashPack p3 ((if b3 then -2 else 2) * p3) (x ^ 8) =
      256 * x ^ (b0.toNat + 2 * b1.toNat + 4 * b2.toNat + 8 * b3.toNat) := by
  cases b0 <;> cases b1 <;> cases b2 <;> cases b3 <;>
    norm_num [hashPack] <;> ring

/-- Normalization cancels the four retained scale factors. -/
theorem hashPack_normalized {R : Type*} [CommRing R] (c x : R)
    (hc : c * 256 = 1) (b0 b1 b2 b3 : Bool) :
    let p0 : R := 1
    let p1 := hashPack p0 ((if b0 then -2 else 2) * p0) x
    let p2 := hashPack p1 ((if b1 then -2 else 2) * p1) (x ^ 2)
    let p3 := hashPack p2 ((if b2 then -2 else 2) * p2) (x ^ 4)
    c * hashPack p3 ((if b3 then -2 else 2) * p3) (x ^ 8) =
      x ^ (b0.toNat + 2 * b1.toNat + 4 * b2.toNat + 8 * b3.toNat) := by
  dsimp only
  rw [hashPack_four, ← mul_assoc, hc, one_mul]

end LHProof
