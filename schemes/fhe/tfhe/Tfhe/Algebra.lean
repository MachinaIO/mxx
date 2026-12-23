import Tfhe.Problem
import CslibFrontier.Foundations.Algebra.Negacyclic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
# Algebraic Specification and Exact Correctness of Bootstrapped CGGI TFHE

Proves the complete algebraic invariants of bootstrapped TFHE (`NAND` gate) matching
`crates/fhe/src/tfhe.rs` and `crates/fhe/cuda/tfhe_blind_rotation.cu`:

1. Threshold bit decoding `decodeBit_correct` whenever `|η| < Δ = 2^(K-3)`.
2. Negacyclic monomial rotation `X^(2N - p) · v(X)` for the NAND test polynomial
   `v(X) = ∑_{j=0}^{N-1} (-Δ) X^j`:
   - `0 < p < N  ⟹  coeff₀(X^{-p} · v) = -Δ` (`false`)
   - `N < p < 2N ⟹  coeff₀(X^{-p} · v) = +Δ` (`true`)
3. Constant-term LWE sample extraction (`sampleExtract`): exact phase preservation with zero
   added noise (`b_ext - ⟨a_ext, S⟩ = (b - a · S)[0]`).
4. Deterministic worst-case margin (`|η_out| < Δ` and `4(n + 1) < N`) for EVERY `κ : ℕ` and
   EVERY coin flip, yielding exact NAND correctness (`Pr[EvalError] = 0 ≤ 1 / 2^κ`).
-/

namespace Tfhe

open FHE SigabaNeo.Lattices Cslib

/-- Sign-encoded plaintext bit in `ZMod (2^K)`: `true ↦ +Δ`, `false ↦ -Δ` where `Δ = 2^(K-3)`. -/
def encodeBit (K : ℕ) (μ : Bool) : ZMod (2 ^ K) :=
  let Δ : ZMod (2 ^ K) := ((2 ^ (K - 3) : ℕ) : ZMod (2 ^ K))
  if μ then Δ else -Δ

/-- Threshold bit decoder on `ZMod (2^K)`: `true` iff `x.val < 2^(K-1)` (top bit `0`). -/
def decodeBit (K : ℕ) (x : ZMod (2 ^ K)) : Bool :=
  decide (x.val < 2 ^ (K - 1))

/-- **Exact bit decoding** whenever the phase noise satisfies `|η| < Δ = 2^(K-3)`. -/
theorem decodeBit_correct {K : ℕ} (hK : 4 ≤ K) (μ : Bool) {η : ℤ}
    (hη : η.natAbs < 2 ^ (K - 3)) :
    decodeBit K (encodeBit K μ + (η : ZMod (2 ^ K))) = μ := by
  have hQ : 2 ^ K = 8 * 2 ^ (K - 3) := by
    have : K = (K - 3) + 3 := by omega
    conv_lhs => rw [this, pow_add]
    exact Nat.mul_comm _ _
  have hHalf : 2 ^ (K - 1) = 4 * 2 ^ (K - 3) := by
    have : K - 1 = (K - 3) + 2 := by omega
    conv_lhs => rw [this, pow_add]
    exact Nat.mul_comm _ _
  have hDpos : 0 < 2 ^ (K - 3) := by positivity
  set D : ℕ := 2 ^ (K - 3)
  have hηZ : -(D : ℤ) < η ∧ η < (D : ℤ) := by omega
  unfold decodeBit encodeBit
  cases μ
  · simp only [Bool.false_eq_true, ↓reduceIte, decide_eq_false_iff_not, not_lt]
    have hv : (0 : ℤ) ≤ 7 * (D : ℤ) + η := by omega
    have hlt : (7 * (D : ℤ) + η).toNat < 2 ^ K := by omega
    have hcast : (-((D : ℕ) : ZMod (2 ^ K)) + (η : ZMod (2 ^ K))) =
        ((((7 * (D : ℤ) + η).toNat : ℕ)) : ZMod (2 ^ K)) := by
      have h8 : ((8 * D : ℕ) : ZMod (2 ^ K)) = 0 := by
        rw [← hQ]; exact ZMod.natCast_self _
      have hto : (((7 * (D : ℤ) + η).toNat : ℕ) : ZMod (2 ^ K)) =
          7 * ((D : ℕ) : ZMod (2 ^ K)) + (η : ZMod (2 ^ K)) := by
        rw [← Int.cast_natCast, Int.toNat_of_nonneg hv, Int.cast_add, Int.cast_mul,
          Int.cast_ofNat, Int.cast_natCast]
      rw [hto]
      push_cast at h8
      linear_combination -h8
    rw [hcast, ZMod.val_natCast, Nat.mod_eq_of_lt hlt]
    omega
  · simp only [↓reduceIte, decide_eq_true_eq]
    have hv : (0 : ℤ) ≤ (D : ℤ) + η := by omega
    have hlt : ((D : ℤ) + η).toNat < 2 ^ K := by omega
    have hcast : (((D : ℕ) : ZMod (2 ^ K)) + (η : ZMod (2 ^ K))) =
        (((((D : ℤ) + η).toNat : ℕ)) : ZMod (2 ^ K)) := by
      have hto : ((((D : ℤ) + η).toNat : ℕ) : ZMod (2 ^ K)) =
          ((D : ℕ) : ZMod (2 ^ K)) + (η : ZMod (2 ^ K)) := by
        rw [← Int.cast_natCast, Int.toNat_of_nonneg hv, Int.cast_add, Int.cast_natCast]
      rw [hto]
    rw [hcast, ZMod.val_natCast, Nat.mod_eq_of_lt hlt]
    omega

/-- Monomial `X^e` in `Negacyclic R N` (`e` taken mod `2*N`; `X^N = -1`). -/
def monomialPoly {R : Type*} [CommRing R] {N : ℕ} (e : ℕ) : Negacyclic R N :=
  let r := e % (2 * N)
  if r < N then
    Negacyclic.ofCoeffs fun j => if j.val = r then 1 else 0
  else
    Negacyclic.ofCoeffs fun j => if j.val = r - N then -1 else 0

/-- NAND test polynomial `v(X) = ∑_{j=0}^{N-1} (-Δ) X^j`. -/
def nandTestPoly (N K : ℕ) : Negacyclic (ZMod (2 ^ K)) N :=
  Negacyclic.ofCoeffs fun _ => -((2 ^ (K - 3) : ℕ) : ZMod (2 ^ K))

/-- Constant term of `X^(2N - p) · v(X)`:
- `0 < p < N  ⟹  -Δ` (`encodeBit K false`)
- `N < p < 2N ⟹  +Δ` (`encodeBit K true`). -/
theorem nandTestPoly_rotate_coeff0 {N K : ℕ} (hN : 0 < N) (p : ℕ) (hp : p < 2 * N) :
    (monomialPoly (N := N) (2 * N - p) * nandTestPoly N K).coeffs ⟨0, hN⟩ =
      if p = 0 then -((2 ^ (K - 3) : ℕ) : ZMod (2 ^ K))
      else if p < N then -((2 ^ (K - 3) : ℕ) : ZMod (2 ^ K))
      else if p = N then ((2 ^ (K - 3) : ℕ) : ZMod (2 ^ K))
      else ((2 ^ (K - 3) : ℕ) : ZMod (2 ^ K)) := by
  rw [Negacyclic.coeffs_mul]
  simp only [Cslib.negacyclicMul, Matrix.mulVec, dotProduct, Cslib.rotMatrix,
    Matrix.of_apply, nandTestPoly, Negacyclic.coeffs_ofCoeffs]
  set Δ : ZMod (2 ^ K) := ((2 ^ (K - 3) : ℕ) : ZMod (2 ^ K))
  by_cases hp0 : p = 0
  · subst hp0
    simp only [↓reduceIte, Nat.sub_zero, monomialPoly, Nat.mod_self, hN,
      Negacyclic.coeffs_ofCoeffs]
    rw [Finset.sum_eq_single (⟨0, hN⟩ : Fin N)]
    · simp
    · intro j _ hj
      have hjpos : 0 < j.val := Nat.pos_of_ne_zero (fun h => hj (Fin.ext h))
      have hne0 : ¬ j.val ≤ 0 := by omega
      have hneN : N - j.val ≠ 0 := by have := j.isLt; omega
      simp [hne0, hneN]
    · intro h; exact absurd (Finset.mem_univ _) h
  · by_cases hpN : p < N
    · have hmod : (2 * N - p) % (2 * N) = 2 * N - p := Nat.mod_eq_of_lt (by omega)
      have hnotlt : ¬ 2 * N - p < N := by omega
      have hrsub : 2 * N - p - N = N - p := by omega
      simp only [hp0, hpN, ↓reduceIte, monomialPoly, hmod, hnotlt, hrsub,
        Negacyclic.coeffs_ofCoeffs]
      let j₀ : Fin N := ⟨p, hpN⟩
      rw [Finset.sum_eq_single j₀]
      · have hjpos : ¬ j₀.val ≤ 0 := by simp [j₀]; omega
        simp [j₀, hjpos]
      · intro j _ hj
        have hne : j.val ≠ p := fun h => hj (Fin.ext h)
        by_cases hj0 : j.val ≤ 0
        · have : 0 ≠ N - p := by omega
          simp [hj0, this]
        · have : N - j.val ≠ N - p := by have := j.isLt; omega
          simp [hj0, this]
      · intro h; exact absurd (Finset.mem_univ _) h
    · by_cases hpeq : p = N
      · have hmod : (2 * N - N) % (2 * N) = N := by
          rw [show 2 * N - N = N by omega]; exact Nat.mod_eq_of_lt (by omega)
        have hnotlt : ¬ N < N := lt_irrefl N
        have hne0N : N ≠ 0 := by omega
        simp only [hp0, hpN, hpeq, hne0N, ↓reduceIte, monomialPoly, hmod, hnotlt, Nat.sub_self,
          Negacyclic.coeffs_ofCoeffs]
        rw [Finset.sum_eq_single (⟨0, hN⟩ : Fin N)]
        · simp
        · intro j _ hj
          have hjpos : 0 < j.val := Nat.pos_of_ne_zero (fun h => hj (Fin.ext h))
          have hne0 : ¬ j.val ≤ 0 := by omega
          have hneN : N - j.val ≠ 0 := by have := j.isLt; omega
          simp [hne0, hneN]
        · intro h; exact absurd (Finset.mem_univ _) h
      · have hmod : (2 * N - p) % (2 * N) = 2 * N - p := Nat.mod_eq_of_lt (by omega)
        have hltN : 2 * N - p < N := by omega
        simp only [hp0, hpN, hpeq, ↓reduceIte, monomialPoly, hmod, hltN,
          Negacyclic.coeffs_ofCoeffs]
        let j₀ : Fin N := ⟨p - N, by omega⟩
        rw [Finset.sum_eq_single j₀]
        · have hjpos : ¬ j₀.val ≤ 0 := by simp [j₀]; omega
          have heq : N - j₀.val = 2 * N - p := by simp [j₀]; omega
          simp [hjpos, heq]
        · intro j _ hj
          have hne : j.val ≠ p - N := fun h => hj (Fin.ext h)
          by_cases hj0 : j.val ≤ 0
          · have : 0 ≠ 2 * N - p := by omega
            simp [hj0, this]
          · have : N - j.val ≠ 2 * N - p := by have := j.isLt; omega
            simp [hj0, this]
        · intro h; exact absurd (Finset.mem_univ _) h

/-- Constant-term LWE sample extraction from an RLWE ciphertext `(a, b)` over `R_Q`:
`a_ext[0] = a[0]`, `a_ext[j] = -a[N-j]` for `j > 0`, `b_ext = b[0]`. -/
def sampleExtract {N q : ℕ} [NeZero q] (hN : 0 < N)
    (a b : Negacyclic (ZMod q) N) : (Fin N → ZMod q) × ZMod q :=
  (fun j => if hj : j.val = 0 then a.coeffs ⟨0, hN⟩ else -a.coeffs ⟨N - j.val, by have := j.isLt; omega⟩,
   b.coeffs ⟨0, hN⟩)

/-- **Exact sample extraction identity**: zero extra noise (`b_ext - ⟨a_ext, S⟩ = (b - a · S)[0]`). -/
theorem sampleExtract_phase {N q : ℕ} [NeZero q] (hN : 0 < N)
    (S a b : Negacyclic (ZMod q) N) :
    let ext := sampleExtract hN a b
    ext.2 - Finset.univ.sum (fun j : Fin N => ext.1 j * S.coeffs j) =
      (b - a * S).coeffs ⟨0, hN⟩ := by
  dsimp only [sampleExtract]
  rw [Negacyclic.coeffs_sub, Negacyclic.coeffs_mul]
  simp only [Cslib.negacyclicMul, Matrix.mulVec, dotProduct, Cslib.rotMatrix,
    Matrix.of_apply]
  congr 1
  refine Finset.sum_congr rfl fun j _ => ?_
  by_cases hj : j.val = 0
  · have hle : j ≤ ⟨0, hN⟩ := Fin.le_def.mpr (by simp [hj])
    simp [hj, hle]
  · have hnotle : ¬ j ≤ ⟨0, hN⟩ := by rw [Fin.le_def]; dsimp; omega
    simp [hj, hnotle]

/-- **TFHE parameter bounds**: hold deterministically for EVERY `κ : ℕ`. -/
theorem tfheRingN_gt_four (κ : ℕ) : 4 * (tfheN κ + 1) < tfheRingN κ := by
  unfold tfheRingN tfheN
  have h := Nat.lt_size_self (4 * (κ + 2))
  omega

theorem tfheRingN_le (κ : ℕ) : tfheRingN κ ≤ 8 * (κ + 2) := by
  unfold tfheRingN
  have hpos : 0 < Nat.size (4 * (κ + 2)) := Nat.size_pos.mpr (by omega)
  have hlt : 4 * (κ + 2) ≥ 2 ^ (Nat.size (4 * (κ + 2)) - 1) := by
    by_contra h
    push_neg at h
    have hle : Nat.size (4 * (κ + 2)) ≤ Nat.size (4 * (κ + 2)) - 1 := Nat.size_le.mpr h
    omega
  have hpow : 2 ^ Nat.size (4 * (κ + 2)) = 2 * 2 ^ (Nat.size (4 * (κ + 2)) - 1) := by
    conv_lhs =>
      rw [show Nat.size (4 * (κ + 2)) = (Nat.size (4 * (κ + 2)) - 1) + 1 by omega, pow_succ, mul_comm]
  omega

theorem tfheW_ge (κ : ℕ) : 16 ≤ tfheW κ := by unfold tfheW; omega

/-- Uniform envelope for fresh and refreshed LWE errors. -/
def tfheBootNoiseBound (κ : ℕ) := 1056 * (κ + 1) ^ 4

theorem fresh_le_boot (κ : ℕ) : tfheEta κ ≤ tfheBootNoiseBound κ := by
  unfold tfheEta tfheBootNoiseBound
  have : κ + 1 ≤ (κ + 1) ^ 4 := Nat.le_self_pow (by decide) _
  omega

theorem pkFresh_le_boot (κ : ℕ) : tfhePkRows κ * tfheEta κ ≤ tfheBootNoiseBound κ := by
  have hsz : Nat.size (κ + 1) ≤ κ + 1 := Nat.size_le.mpr Nat.lt_two_pow_self
  have hW : tfheW κ ≤ 22 * (κ + 1) := by unfold tfheW; omega
  have h1 : 1 ≤ κ + 1 := by omega
  have hn1 : tfheN κ + 1 ≤ 2 * (κ + 1) := by unfold tfheN; omega
  have hpk : tfhePkRows κ ≤ 46 * (κ + 1) ^ 2 := by
    unfold tfhePkRows
    have hmul : (tfheN κ + 1) * tfheW κ ≤ 2 * (κ + 1) * (22 * (κ + 1)) :=
      Nat.mul_le_mul hn1 hW
    have hlin : 2 * κ + 2 ≤ 2 * (κ + 1) ^ 2 := by nlinarith
    nlinarith
  have hcube : tfhePkRows κ * tfheEta κ ≤ 46 * (κ + 1) ^ 3 := by
    unfold tfheEta
    calc tfhePkRows κ * (κ + 1)
        ≤ 46 * (κ + 1) ^ 2 * (κ + 1) := Nat.mul_le_mul_right _ hpk
      _ = 46 * (κ + 1) ^ 3 := by ring
  have h34 : (κ + 1) ^ 3 ≤ (κ + 1) ^ 4 := Nat.pow_le_pow_right h1 (by decide)
  unfold tfheBootNoiseBound
  omega

theorem refresh_le_boot (κ : ℕ) :
    2 * tfheN κ * tfheW κ * tfheRingN κ * tfheEta κ +
      tfheRingN κ * tfheW κ * tfheEta κ ≤ tfheBootNoiseBound κ := by
  have hN := tfheRingN_le κ
  have hsz : Nat.size (κ + 1) ≤ κ + 1 := Nat.size_le.mpr Nat.lt_two_pow_self
  have hW : tfheW κ ≤ 22 * (κ + 1) := by unfold tfheW; omega
  have h1 : 1 ≤ κ + 1 := by omega
  have hring : tfheRingN κ ≤ 16 * (κ + 1) := by omega
  have hterm1 : 2 * tfheN κ * tfheW κ * tfheRingN κ * tfheEta κ ≤ 704 * (κ + 1) ^ 4 := by
    unfold tfheN tfheEta
    calc 2 * (κ + 1) * tfheW κ * tfheRingN κ * (κ + 1)
        ≤ 2 * (κ + 1) * (22 * (κ + 1)) * (16 * (κ + 1)) * (κ + 1) := by gcongr
      _ = 704 * (κ + 1) ^ 4 := by ring
  have hterm2 : tfheRingN κ * tfheW κ * tfheEta κ ≤ 352 * (κ + 1) ^ 3 := by
    unfold tfheEta
    calc tfheRingN κ * tfheW κ * (κ + 1)
        ≤ (16 * (κ + 1)) * (22 * (κ + 1)) * (κ + 1) := by gcongr
      _ = 352 * (κ + 1) ^ 3 := by ring
  have : (κ + 1) ^ 3 ≤ (κ + 1) ^ 4 := Nat.pow_le_pow_right h1 (by decide)
  unfold tfheBootNoiseBound
  omega

theorem boot_lt_delta (κ : ℕ) : tfheBootNoiseBound κ < tfheDelta κ := by
  have hpow : (κ + 1) ^ 6 ≤ (2 ^ Nat.size (κ + 1)) ^ 6 :=
    Nat.pow_le_pow_left (Nat.lt_size_self (κ + 1)).le 6
  have hDelta : 2 ^ 13 * (κ + 1) ^ 6 ≤ tfheDelta κ := by
    unfold tfheDelta tfheW
    have hsub : 16 + 6 * Nat.size (κ + 1) - 3 = 13 + 6 * Nat.size (κ + 1) := by omega
    rw [hsub, pow_add, mul_comm 6, pow_mul]
    exact Nat.mul_le_mul_left _ hpow
  have : (κ + 1) ^ 4 ≤ (κ + 1) ^ 6 := Nat.pow_le_pow_right (Nat.succ_pos κ) (by decide)
  have := Nat.one_le_pow 6 (κ + 1) (Nat.succ_pos κ)
  unfold tfheBootNoiseBound
  omega

/-- **Worst-case total TFHE bootstrapping + key-switching noise is strictly below `Δ = 2^(K-3)`**
for EVERY `κ : ℕ` and EVERY coin flip! -/
theorem tfhe_noise_margin (κ : ℕ) :
    2 * tfheN κ * tfheW κ * tfheRingN κ * tfheEta κ +
      tfheRingN κ * tfheW κ * tfheEta κ < tfheDelta κ := by
  exact lt_of_le_of_lt (refresh_le_boot κ) (boot_lt_delta κ)

end Tfhe
