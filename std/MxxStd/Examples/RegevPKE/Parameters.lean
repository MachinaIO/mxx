import MxxStd.Lattices.LWE

/-!
# Parameters for the Regev example

All sizes grow with the security parameter. The error in a coordinate is the
difference of two independent binomial counts. The width leaves room for the
sum of even the largest possible errors. The extra rows supply entropy for the
leftover hash lemma.
-/

namespace SigabaNeo.Examples.RegevPKE
open SigabaNeo.DSL SigabaNeo.Lattices

def dim (κ : ℕ) := (κ + 1) ^ 3
def width (κ : ℕ) := 20 + 6 * Nat.size (κ + 1)
def noise (κ : ℕ) := κ + 1
def rows (κ : ℕ) := (dim κ + 1) * width κ + κ + 8
def matrixBits (κ : ℕ) := rows κ * dim κ * width κ

/-- The game uses the registry's degree-one Module-LWE encoding. -/
def parameters (κ : ℕ) : LWE.Params where
  n := dim κ
  m := rows κ
  q := 2 ^ width κ
  q_pos := by positivity
  secret := .uniform
  error := .cbd (noise κ)

theorem dim_pos (κ : ℕ) : 1 ≤ dim κ := Nat.one_le_iff_ne_zero.mpr (by unfold dim; positivity)
theorem width_ge (κ : ℕ) : 2 ≤ width κ := by unfold width; omega
theorem rows_pos (κ : ℕ) : 1 ≤ rows κ := by unfold rows; omega

theorem width_le (κ : ℕ) : width κ ≤ 26 * (κ + 1) := by
  have h : Nat.size (κ+1) ≤ κ+1 := Nat.size_le.mpr Nat.lt_two_pow_self
  unfold width
  omega

theorem rows_le (κ : ℕ) : rows κ ≤ 60 * (κ + 1) ^ 4 := by
  have h₁ : 1 ≤ (κ+1)^3 := dim_pos κ
  have h₂ := Nat.pow_le_pow_right (n := κ+1) (by omega) (by decide : 1 ≤ 4)
  rw [pow_one] at h₂
  calc
    _ ≤ 2 * (κ+1)^3 * (26 * (κ+1)) + κ + 8 := by
      unfold rows dim
      gcongr
      · omega
      · exact width_le κ
    _ = 52 * (κ+1)^4 + κ + 8 := by ring
    _ ≤ _ := by omega

/-- This bound holds even at index zero and for every choice of encryption coins. -/
theorem noise_margin (κ : ℕ) :
    4 * (noise κ * rows κ) + 2 < 2 ^ width κ := by
  have h := Nat.lt_size_self (κ+1)
  have hp : (κ+1)^5 ≤ (2^Nat.size (κ+1))^6 :=
    (Nat.pow_le_pow_left h.le 5).trans (Nat.pow_le_pow_right (by positivity) (by decide))
  have h₁ : 1 ≤ (κ+1)^5 := by exact Nat.one_le_iff_ne_zero.mpr (by positivity)
  unfold width noise
  rw [pow_add, mul_comm 6, pow_mul]
  calc
    _ ≤ 4 * ((κ+1) * (60 * (κ+1)^4)) + 2 := by gcongr; exact rows_le κ
    _ = 240 * (κ+1)^5 + 2 := by ring
    _ < _ := by norm_num; omega

end SigabaNeo.Examples.RegevPKE
