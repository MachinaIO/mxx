import MxxImplFHETfhe.Algebra

/-! Integer arithmetic for the native `TFHE_LIB_PARAMETERS` GPU profile (`n = 630`,
`N = 1024`, `Q = [65537, 79873]`, `base = 2^6`, 3 digits per CRT tower, 12 gadget rows).
These identities certify the native GPU digit decomposition, CRT modulus switching, and
key-switch noise bookkeeping independently of the proved deterministic power-of-two
submission TM family (`MxxImplFHETfhe.Correct`). -/
namespace MxxImplFHETfhe.NativeProfile

abbrev q0 : ℤ := 65537
abbrev q1 : ℤ := 79873
abbrev Q : ℤ := q0 * q1
abbrev q : ℤ := 4294967296

def nearest (x source target : ℤ) := (x * target + source / 2) / source
def modSwitchRound (x source target : ℤ) := nearest x source target % target

theorem exponent_round (x : ℤ) :
    |q * nearest x q 2048 - x * 2048| ≤ q / 2 := by
  unfold nearest q
  rw [abs_le]; omega

theorem extract_round (x : ℤ) :
    |Q * nearest x Q q - x * q| ≤ Q / 2 := by
  unfold nearest Q q0 q1 q
  rw [abs_le]; omega

/-- The final residue may wrap at the top of the interval. -/
theorem modSwitchRound_error (x : ℤ) :
    ∃ k : ℤ, |Q * (modSwitchRound x Q q + q * k) - x * q| ≤ Q / 2 := by
  refine ⟨nearest x Q q / q, ?_⟩
  unfold modSwitchRound
  rw [Int.emod_add_mul_ediv]
  exact extract_round x

/-- Center a CRT tower residue `v ∈ [0, q)` to `(-q/2, q/2]`, matching
`if (2 * static_cast<int64_t>(value) > tower_modulus) value -= tower_modulus;` in
`implementations/fhe/tfhe/cuda/tfhe_blind_rotation_abi_v1.cu`. -/
def centerTower (m v : ℤ) : ℤ :=
  if 2 * v > m then v - m else v

/-- One balanced radix-64 step with round-half-to-even tie-breaking (`±32`), matching
`tfhe_blind_rotation_abi_v1.cu` (`remainder == 32 => (quotient & 1) == 0 ? +32 : -32`). -/
def cudaStep (x : ℤ) : ℤ × ℤ :=
  let quot := x / 64
  let rem := x % 64
  if rem < 32 then (rem, quot)
  else if rem > 32 then (rem - 64, quot + 1)
  else if quot % 2 == 0 then (32, quot)
  else (-32, quot + 1)

def cudaDigit (x : ℤ) : ℤ := (cudaStep x).1
def cudaCarry (x : ℤ) : ℤ := (cudaStep x).2

/-- At `x = 32`, `quotient = 0` is even, so CUDA selects digit `+32` with carry `0`. -/
theorem cudaStep_32 : cudaStep 32 = (32, 0) := by decide

theorem cuda_balanced (x : ℤ) :
    -32 ≤ cudaDigit x ∧ cudaDigit x ≤ 32 ∧ cudaDigit x + 64 * cudaCarry x = x := by
  dsimp only [cudaDigit, cudaCarry, cudaStep]
  split_ifs <;> omega

def cudaExpansion : ℕ → ℤ → ℤ
  | 0, _ => 0
  | n + 1, x => cudaDigit x + 64 * cudaExpansion n (cudaCarry x)

/-- Extract digit at position `pos ∈ {0, 1, 2}` for one CRT tower, matching the loop
`for (uint32_t step = 0; step <= position; ++step)` in `tfhe_blind_rotation_abi_v1.cu`. -/
def towerDigit : ℕ → ℤ → ℤ
  | 0, x => cudaDigit x
  | n + 1, x => towerDigit n (cudaCarry x)

/-- Flat 12-row gadget index in `tfhe_blind_rotation_abi_v1.cu`:
`source_row ∈ {0, 1}` (RLWE `a`/`b`), `tower ∈ {0, 1}` (`q0`/`q1`), `position ∈ {0, 1, 2}`. -/
def gadgetRow (sourceRow tower position : ℕ) : ℕ :=
  sourceRow * 6 + tower * 3 + position

theorem cudaExpansion_three (x : ℤ) :
    cudaExpansion 3 x =
      towerDigit 0 x + 64 * towerDigit 1 x + 4096 * towerDigit 2 x := by
  simp only [cudaExpansion, towerDigit]; ring

/-- Per-tower 3-digit radix-64 decomposition is exact for both TFHE CRT primes
`q0 = 65537` and `q1 = 79873` (`|centerTower m v| ≤ 39936 < 64^3 / 2 = 131072`). -/
theorem tower_three_digits (m v : ℤ) (hm : m = q0 ∨ m = q1) (hv0 : 0 ≤ v) (hv1 : v < m) :
    cudaExpansion 3 (centerTower m v) = centerTower m v ∧
    cudaExpansion 3 (centerTower m v) % m = v % m := by
  have hc : -39936 ≤ centerTower m v ∧ centerTower m v ≤ 39936 := by
    rcases hm with rfl | rfl <;> simp only [centerTower, q0, q1] at * <;> split_ifs <;> omega
  have hexp : cudaExpansion 3 (centerTower m v) = centerTower m v := by
    generalize centerTower m v = x at hc ⊢
    have h0 := cuda_balanced x
    have h1 := cuda_balanced (cudaCarry x)
    have h2 := cuda_balanced (cudaCarry (cudaCarry x))
    have hz : cudaCarry (cudaCarry (cudaCarry x)) = 0 := by omega
    simp only [cudaExpansion]
    omega
  refine ⟨hexp, ?_⟩
  rw [hexp]
  rcases hm with rfl | rfl <;> simp only [centerTower, q0, q1] at * <;> split_ifs <;> omega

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
  unfold noiseBudget nearest Q q0 q1 q; omega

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

/-- The configured 16σ cutoff alone cannot certify a deterministic Δ margin; native
`TFHE_LIB_PARAMETERS` relies on standard Gaussian tail bounds rather than worst-case
deterministic zero-error bounds. -/
theorem cutoff_exceeds_delta : q / 8 < noiseBudget 0 (16 * 131072) := by decide

end MxxImplFHETfhe.NativeProfile
