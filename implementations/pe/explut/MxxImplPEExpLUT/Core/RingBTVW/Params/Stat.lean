import MxxImplPEExpLUT.Core.RingBTVW.Params.Conf
import MxxImplPEExpLUT.Core.RingBTVW.AHMath

/-! Statistical bounds on the numbers of columns and samples as functions of the ring parameters. -/

namespace AdvancedEncryption.RingBTVW.Params

open SigabaNeo SigabaNeo.Lattices Matrix AdvancedEncryption.RingBTVW.Fresh Cslib Cslib.Probability
open AdvancedEncryption.PE AdvancedEncryption.PE.BranchingProgram AdvancedEncryption.PE.Gates
open AdvancedEncryption.PE.Gates.BPCircuit AdvancedEncryption.PE.Gates.BPWord
open AdvancedEncryption.RingBTVW.Concrete (pow_mul_le' pow_mul_le pow_le_pow')
open AdvancedEncryption.RingBTVW.Params.Gen (card_col)
open scoped ENNReal

/-! ### Generic bounds

The cardinalities and the statistical bounds for variable sizes, through exponents. -/

theorem card_ctBits_eq {N q k n : ℕ} [NeZero q] (hk : q < 2 ^ k) :
    Fintype.card (ringSetting N q k hk (Fin n)).ctBits.Index = 2 * (2 * k * (k * N)) := by
  show Fintype.card (Fin 2 × Col k × Fin k × Fin N) = _
  simp only [Fintype.card_prod, Fintype.card_fin]

theorem card_JC_eq {N q k n : ℕ} [NeZero q] (hk : q < 2 ^ k) :
    Fintype.card (JC (ringSetting N q k hk (Fin n))) = n * (8 * k ^ 3) * N := by
  show Fintype.card ((Fin n × (ringSetting N q k hk (Fin n)).ctBits.Index) × Col k) = _
  rw [Fintype.card_prod, Fintype.card_prod, Fintype.card_fin, card_ctBits_eq,
    Fintype.card_prod, Fintype.card_fin, Fintype.card_fin]
  ring

/-- `|JC| = 8 n k³ N ≤ 2^e`. -/
theorem card_JC_le {N q k n en c3 eN e : ℕ} [NeZero q] (hk : q < 2 ^ k) (hn : n ≤ 2 ^ en)
    (hk3 : 8 * k ^ 3 ≤ 2 ^ c3) (hN : N ≤ 2 ^ eN) (he : en + c3 + eN ≤ e) :
    Fintype.card (JC (ringSetting N q k hk (Fin n))) ≤ 2 ^ e := by
  rw [card_JC_eq]
  exact (pow_mul_le (pow_mul_le hn hk3) hN).trans (pow_le_pow' he)

/-- `|HC| = 2 n k + |JC| ≤ 2^(c + 1)`. -/
theorem card_HC_le {N q k n c : ℕ} [NeZero q] (hk : q < 2 ^ k)
    (hJC : Fintype.card (JC (ringSetting N q k hk (Fin n))) ≤ 2 ^ c) (hn : n * (2 * k) ≤ 2 ^ c) :
    Fintype.card (HC (ringSetting N q k hk (Fin n))) ≤ 2 ^ (c + 1) := by
  show Fintype.card ((Fin n × Col k) ⊕ ((Fin n × (ringSetting N q k hk (Fin n)).ctBits.Index) ×
    Col k)) ≤ _
  rw [Fintype.card_sum, Fintype.card_prod, Fintype.card_fin, card_col, pow_succ]
  have h3 : Fintype.card ((Fin n × (ringSetting N q k hk (Fin n)).ctBits.Index) × Col k) ≤ 2 ^ c :=
    hJC
  omega

/-- The inverse power of two in `ℝ≥0∞`. -/
theorem ofReal_inv_two_pow (n : ℕ) : ENNReal.ofReal (((2 : ℝ) ^ n)⁻¹) = ((2 : ℝ≥0∞) ^ n)⁻¹ := by
  rw [ENNReal.ofReal_inv_of_pos (by positivity), ENNReal.ofReal_pow (by norm_num),
    ENNReal.ofReal_ofNat]

/-- `A / 2^w ≤ 2^{-b}` when `A ≤ 2^a` and `a + b ≤ w`. -/
theorem rpow_div_le {A a b w : ℕ} (hA : A ≤ 2 ^ a) (h : a + b ≤ w) :
    (A : ℝ) / ((2 ^ w : ℕ) : ℝ) ≤ ((2 : ℝ) ^ b)⁻¹ := by
  rw [div_le_iff₀ (by positivity), Nat.cast_pow, Nat.cast_ofNat]
  have h1 : (A : ℝ) ≤ 2 ^ a := by exact_mod_cast hA
  have e : (2 : ℝ) ^ w = 2 ^ (w - b) * 2 ^ b := by rw [← pow_add]; congr 1; omega
  calc (A : ℝ) ≤ 2 ^ a := h1
    _ ≤ 2 ^ (w - b) := pow_le_pow_right₀ (by norm_num) (by omega)
    _ = ((2 : ℝ) ^ b)⁻¹ * 2 ^ w := by
        rw [e, mul_comm ((2 : ℝ) ^ (w - b)), ← mul_assoc, inv_mul_cancel₀ (by positivity),
          one_mul]

/-- **The leftover hash bound** with a slack `s`: `C · √(2^a / 2^d) / 2 ≤ 2^{-t}` when
`C ≤ 2^c`, `a + 2 s ≤ d` and `c + t ≤ s + 1`. -/
theorem lhl_le_gen {C a d c s t : ℕ} (hC : C ≤ 2 ^ c) (had : a + 2 * s ≤ d) (hcst : c + t ≤ s + 1) :
    (C : ℝ) * (Real.sqrt ((2 : ℝ) ^ a * ((2 : ℝ) ^ d)⁻¹) / 2) ≤ ((2 : ℝ) ^ t)⁻¹ := by
  have h1 : (2 : ℝ) ^ a * ((2 : ℝ) ^ d)⁻¹ ≤ (((2 : ℝ) ^ s) ^ 2)⁻¹ := by
    have e : (2 : ℝ) ^ d = 2 ^ a * 2 ^ (d - a) := by rw [← pow_add]; congr 1; omega
    rw [e, mul_inv, ← mul_assoc, mul_inv_cancel₀ (by positivity), one_mul, ← pow_mul]
    exact inv_anti₀ (by positivity) (pow_le_pow_right₀ (by norm_num) (by omega))
  have h2 : Real.sqrt ((2 : ℝ) ^ a * ((2 : ℝ) ^ d)⁻¹) ≤ ((2 : ℝ) ^ s)⁻¹ := by
    calc Real.sqrt ((2 : ℝ) ^ a * ((2 : ℝ) ^ d)⁻¹) ≤ Real.sqrt ((((2 : ℝ) ^ s) ^ 2)⁻¹) :=
          Real.sqrt_le_sqrt h1
      _ = ((2 : ℝ) ^ s)⁻¹ := by
          rw [Real.sqrt_inv, Real.sqrt_sq (by positivity)]
  have hC' : (C : ℝ) ≤ 2 ^ c := by exact_mod_cast hC
  calc (C : ℝ) * (Real.sqrt ((2 : ℝ) ^ a * ((2 : ℝ) ^ d)⁻¹) / 2)
      ≤ 2 ^ c * (((2 : ℝ) ^ s)⁻¹ / 2) := by gcongr
    _ = ((2 : ℝ) ^ (s + 1 - c))⁻¹ := by
        have e : (2 : ℝ) ^ s * 2 = 2 ^ c * 2 ^ (s + 1 - c) := by
          rw [← pow_succ, ← pow_add]; congr 1; omega
        rw [div_eq_mul_inv, ← mul_inv, e, mul_inv, ← mul_assoc, mul_inv_cancel₀ (by positivity),
          one_mul]
    _ ≤ ((2 : ℝ) ^ t)⁻¹ := inv_anti₀ (by positivity) (pow_le_pow_right₀ (by norm_num) (by omega))

end AdvancedEncryption.RingBTVW.Params
