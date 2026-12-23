import MxxImplPEExpLUT.Core.RingBTVW.Params.NoiseGen
import Mathlib.Data.Nat.Log
import Mathlib.Tactic

/-! Dyadic lattice sizes, sampler widths, and coefficient counts at a scale index. -/

namespace AdvancedEncryption.RingBTVW.Family

def roundLog (n : ℕ) := Nat.clog 2 ((n+127)/128)
def scale (n : ℕ) := 2 ^ roundLog n
def modulusBits (n : ℕ) := 2 ^ (27 + 2 * roundLog n)
def degree (n : ℕ) := 2 ^ (36 + 4 * roundLog n)
def columns (n : ℕ) := 2 ^ (65 + 6 * roundLog n)
def digits (n : ℕ) := modulusBits n + 1
def shiftBits (n : ℕ) := 51055984 * (scale n)^2
def boxBits (n : ℕ) := 51056224 * (scale n)^2
def floodBits (n : ℕ) := 768 * scale n

theorem scale_pos (n : ℕ) : 0 < scale n := Nat.two_pow_pos _
theorem index_le (n : ℕ) : n ≤ 128 * scale n := by
  have h : (n+127)/128 ≤ scale n := Nat.le_pow_clog (by decide) _
  omega

theorem scale_le (n : ℕ) : scale n ≤ 2 * (n+1) := by
  let m := (n+127)/128
  by_cases hm : m ≤ 1
  · have : roundLog n = 0 := Nat.eq_zero_of_le_zero (Nat.clog_le_of_le_pow (by simpa [m] using hm : (n+127)/128 ≤ 2^0))
    simp [scale, this]; omega
  · have hm' : 1 < m := by omega
    have he : 0 < Nat.clog 2 m := Nat.clog_pos (by decide) hm'
    have hp : 2 ^ (Nat.clog 2 m - 1) < m :=
      Nat.pow_lt_of_lt_clog (by omega)
    change 2 ^ Nat.clog 2 m ≤ _
    rw [show Nat.clog 2 m = (Nat.clog 2 m - 1) + 1 by omega, pow_succ]
    have : m ≤ n+1 := by dsimp [m]; omega
    omega

theorem modulusBits_eq (n : ℕ) : modulusBits n = 2^27 * (scale n)^2 := by
  unfold modulusBits scale
  rw [pow_add, Nat.mul_comm 2, pow_mul]

theorem degree_eq (n : ℕ) : degree n = 2^36 * (scale n)^4 := by
  unfold degree scale
  rw [pow_add, Nat.mul_comm 4, pow_mul]

theorem columns_eq (n : ℕ) : columns n = 2^65 * (scale n)^6 := by
  unfold columns scale
  rw [pow_add, Nat.mul_comm 6, pow_mul]

theorem log_le_scale (n : ℕ) : roundLog n + 1 ≤ scale n := Nat.lt_two_pow_self

theorem digits_le (n : ℕ) : digits n ≤ 2 ^ (28 * scale n) := by
  have h := log_le_scale n
  have hn : 1 ≤ 2^(27 + 2*roundLog n) := Nat.one_le_two_pow
  calc digits n ≤ 2^(27 + 2*roundLog n + 1) := by unfold digits modulusBits; rw [pow_succ]; omega
       _ ≤ _ := Nat.pow_le_pow_right (by decide) (by omega)

theorem degree_le (n : ℕ) : degree n ≤ 2^(36*scale n) :=
  Nat.pow_le_pow_right (by decide) (by have := log_le_scale n; omega)

theorem columns_le (n : ℕ) : columns n ≤ 2^(65*scale n) :=
  Nat.pow_le_pow_right (by decide) (by have := log_le_scale n; omega)

theorem hash_entropy (n : ℕ) : 2*(modulusBits n * degree n) + 1000 * scale n ≤ columns n := by
  rw [modulusBits_eq, degree_eq, columns_eq]
  have hs := scale_pos n
  have : scale n ≤ (scale n)^6 := Nat.le_self_pow (by decide) _
  nlinarith only [this]

open SigabaNeo.Lattices AdvancedEncryption.RingBTVW.Fresh

variable (n : ℕ)

theorem digit_capacity : 2^(modulusBits n) < 2^(digits n) :=
  Nat.pow_lt_pow_right (by decide) (Nat.lt_succ_self _)

theorem wn_le : Fintype.card (Col (digits n)) * degree n ≤ 2^(65*scale n) :=
  Params.Gen.WN_le (digits_le n) (degree_le n) (by have := scale_pos n; omega)

theorem row_le : Fintype.card (Fin 1 × Col (digits n) × Fin (digits n) × Fin (degree n)) *
    (Fintype.card (Col (digits n)) * degree n) + 1 ≤ 2^(159*scale n) :=
  Params.Gen.RW_le (digits_le n) (degree_le n) (by have := scale_pos n; omega)

end AdvancedEncryption.RingBTVW.Family
