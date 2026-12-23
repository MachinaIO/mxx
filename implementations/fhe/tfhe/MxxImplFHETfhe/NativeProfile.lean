import MxxImplFHETfhe.Algebra

/-! Integer arithmetic for TFHE_LIB_PARAMETERS. Bounds below are deterministic
bookkeeping bounds, independent of the power-of-two submission family. -/
namespace MxxImplFHETfhe.NativeProfile

abbrev Q : ℤ := 65537 * 79873
abbrev q : ℤ := 4294967296

def nearest (x source target : ℤ) := (x * target + source / 2) / source
def modSwitchRound (x source target : ℤ) := nearest x source target % target

theorem exponent_round (x : ℤ) :
    |q * nearest x q 2048 - x * 2048| ≤ q / 2 := by
  unfold nearest q
  rw [abs_le]; omega

theorem extract_round (x : ℤ) :
    |Q * nearest x Q q - x * q| ≤ Q / 2 := by
  unfold nearest Q q
  rw [abs_le]; omega

/-- The final residue may wrap at the top of the interval. -/
theorem modSwitchRound_error (x : ℤ) :
    ∃ k : ℤ, |Q * (modSwitchRound x Q q + q * k) - x * q| ≤ Q / 2 := by
  refine ⟨nearest x Q q / q, ?_⟩
  unfold modSwitchRound
  rw [Int.emod_add_mul_ediv]
  exact extract_round x

def digit (x : ℤ) := (x + 32) % 64 - 32
def carry (x : ℤ) := (x + 32) / 64

theorem balanced (x : ℤ) : -32 ≤ digit x ∧ digit x < 32 ∧
    digit x + 64 * carry x = x := by unfold digit carry; omega

def expansion : ℕ → ℤ → ℤ
  | 0, _ => 0
  | n + 1, x => digit x + 64 * expansion n (carry x)

theorem six_digits (x : ℤ) (h : |x| ≤ Q / 2) : expansion 6 x = x := by
  rw [abs_le] at h
  unfold Q at h
  simp only [expansion, digit, carry]
  omega

def crt (a b : ℤ) : ℤ := (a * 4486466410 + b * 748170392 + Q / 2) % Q - Q / 2

theorem crt_digits (a b : ℤ) :
    expansion 6 (crt a b) % 65537 = a % 65537 ∧
    expansion 6 (crt a b) % 79873 = b % 79873 := by
  rw [six_digits]
  · unfold crt Q; omega
  · rw [abs_le]; unfold crt Q; omega

def top16 (x : ℤ) := (x + 32768) / 65536 % 65536

theorem top16_error (x : ℤ) :
    ∃ k : ℤ, |65536 * top16 x + q * k - x| ≤ 32768 := by
  refine ⟨(x + 32768) / 65536 / 65536, ?_⟩
  rw [abs_le]; unfold top16 q; omega

/-- Eight radix-four digits in low-to-high key order. -/
def recompose : ℕ → ℤ → ℤ
  | 0, _ => 0
  | n + 1, x => x % 4 + 4 * recompose n (x / 4)

theorem keySwitch_digits (x : ℤ) : recompose 8 (top16 x) = top16 x := by
  simp only [recompose, top16]
  omega

/-- Native sample extraction and eight unsigned base-four key-switch digits. -/
def noiseBudget (ringError keyError : ℤ) :=
  nearest ringError Q q + 1025 + keyError * 1024 * 8 * 3 + 1024 * 32768

theorem noiseBudget_le (r k : ℤ) :
    Q * noiseBudget r k ≤ r * q + Q / 2 + Q * (1025 + 24576 * k + 33554432) := by
  unfold noiseBudget nearest Q q; omega

/-- Sum the key contributions and the errors from discarding sixteen low bits.
Each key error is multiplied by a digit between zero and three. -/
theorem keySwitch_budget (r k extracted : ℤ)
    (digits errors : Fin (1024 * 8) → ℤ) (rounding : Fin 1024 → ℤ)
    (he : |extracted| ≤ nearest r Q q + 1025)
    (hd : ∀ i, |digits i| ≤ 3) (hk : ∀ i, |errors i| ≤ k)
    (hr : ∀ i, |rounding i| ≤ 32768) :
    |extracted - (∑ i, digits i * errors i) + ∑ i, rounding i| ≤ noiseBudget r k := by
  have hs : |∑ i, digits i * errors i| ≤ 8192 * (3 * k) := by
    calc
      _ ≤ ∑ i, |digits i * errors i| := Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ _i : Fin (1024 * 8), 3 * k := Finset.sum_le_sum fun i _ => by
        rw [abs_mul]
        exact mul_le_mul (hd i) (hk i) (abs_nonneg _) (by decide)
      _ = _ := by simp
  have ht : |∑ i, rounding i| ≤ 1024 * 32768 := by
    calc
      _ ≤ ∑ i, |rounding i| := Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ _i : Fin 1024, (32768 : ℤ) := Finset.sum_le_sum fun i _ => hr i
      _ = _ := by simp
  rw [abs_le] at he hs ht ⊢
  unfold noiseBudget
  omega

/-- The configured 16σ cutoff alone cannot certify a deterministic Δ margin. -/
theorem cutoff_exceeds_delta : q / 8 < noiseBudget 0 (16 * 131072) := by decide

end MxxImplFHETfhe.NativeProfile
