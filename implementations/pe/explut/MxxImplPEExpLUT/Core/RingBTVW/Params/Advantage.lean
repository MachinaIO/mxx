import MxxImplPEExpLUT.Core.RingBTVW.Params.Stat

/-! Cardinality and distinguishing-advantage bounds for finite attribute sets. -/

namespace AdvancedEncryption.RingBTVW.Params

open SigabaNeo SigabaNeo.Lattices Matrix AdvancedEncryption.RingBTVW.Fresh Cslib Cslib.Probability
open AdvancedEncryption.PE AdvancedEncryption.PE.BranchingProgram AdvancedEncryption.PE.Gates
open AdvancedEncryption.PE.Gates.BPCircuit AdvancedEncryption.PE.Gates.BPWord
open scoped ENNReal

theorem two_pow_mul_inv (a b : ℕ) :
    (2 : ℝ≥0∞) ^ a * ((2 : ℝ≥0∞) ^ (a + b))⁻¹ = ((2 : ℝ≥0∞) ^ b)⁻¹ := by
  rw [pow_add, ENNReal.mul_inv (Or.inl (pow_ne_zero _ two_ne_zero))
    (Or.inl (ENNReal.pow_ne_top ENNReal.ofNat_ne_top)), ← mul_assoc,
    ENNReal.mul_inv_cancel (pow_ne_zero _ two_ne_zero) (ENNReal.pow_ne_top ENNReal.ofNat_ne_top),
    one_mul]

/-- A term summed over a set of at most `2^a` elements: `|A| · 2^{-(a + t)} ≤ 2^{-t'}` for
`t' ≤ t`. -/
theorem card_mul_le {A : Type*} [Fintype A] {a t t' : ℕ} (hA : (Fintype.card A : ℝ≥0∞) ≤ 2 ^ a)
    (ht : t' ≤ t) {δ : ℝ≥0∞} (h : δ ≤ ((2 : ℝ≥0∞) ^ (a + t))⁻¹) :
    (Fintype.card A : ℝ≥0∞) * δ ≤ ((2 : ℝ≥0∞) ^ t')⁻¹ :=
  calc (Fintype.card A : ℝ≥0∞) * δ ≤ 2 ^ a * ((2 : ℝ≥0∞) ^ (a + t))⁻¹ := by gcongr
    _ = ((2 : ℝ≥0∞) ^ t)⁻¹ := two_pow_mul_inv a t
    _ ≤ ((2 : ℝ≥0∞) ^ t')⁻¹ := ENNReal.inv_le_inv.mpr (pow_le_pow_right₀ (by norm_num) ht)

end AdvancedEncryption.RingBTVW.Params
