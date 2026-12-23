import MxxImplPEExpLUT.Core.ExpLUT.Prog.Words
import SigabaNeoStd.Lattices.Decode

/-! Decoding a bit with a bounded coefficient error in the Mersenne ring. -/
namespace AdvancedEncryption.ExpLUT.Prog

open SigabaNeo SigabaNeo.Lattices Matrix Cslib

noncomputable def coefficientNorm (D : Dims) : NormSpec (setting D) :=
  cnormSpec D.e D.b _ (two_pow_mul_two_pow_sub_mersenne D.hb) D.N_pos D.W_dvd D.hlt D.h2 D.q_le

/-! ### Decoding -/

/-- **Exact decoding of the machine's `decodeBit`**: `half · μ + e` decodes to `μ` for
`4 ‖e‖ + 4 ≤ 2^K`. -/
theorem decodeBit_half_add (D : Dims) (μ : Bool) (e : Rg D) (C : ℕ) (he : cnorm e ≤ C)
    (hC : 4 * C + 4 ≤ 2 ^ D.K) : decodeBit D (half D * msgR D μ + e) = μ := by
  have hK := D.hK
  set P : ℕ := 2 ^ (D.K - 2) with hP
  have h4 : 2 ^ D.K = 4 * P := by
    rw [hP, show (4 : ℕ) = 2 ^ 2 from rfl, ← pow_add]; congr 1; omega
  have h2 : 2 ^ (D.K - 1) = 2 * P := by
    rw [hP, ← pow_succ']; congr 1; omega
  have hq : (D.q : ℤ) = 4 * P - 1 := by
    simp only [Dims.q]; rw [h4]; have : 1 ≤ 4 * P := by have : 0 < P := Nat.two_pow_pos _; omega
    push_cast [Nat.cast_sub this]; ring
  set c := e.coeffs ⟨0, D.N_pos⟩ with hc
  set n := c.valMinAbs with hn
  have hnC : n.natAbs ≤ C := (zabs_coeffs_le_cnorm e _).trans he
  have hcn : c = (n : ZMod D.q) := (ZMod.coe_valMinAbs c).symm
  have hco : (half D * msgR D μ + e).coeffs ⟨0, D.N_pos⟩ =
      (((if μ then (2 * P : ℤ) else 0) + n : ℤ) : ZMod D.q) := by
    rw [Negacyclic.coeffs_add, Pi.add_apply, ← hc, hcn]
    cases μ
    · simp [msgR]
    · simp only [msgR, ite_true, mul_one, half, Negacyclic.coeffs_algebraMap]
      rw [show (2 : ZMod D.q) ^ (D.K - 1) = ((2 ^ (D.K - 1) : ℕ) : ZMod D.q) by push_cast; rfl, h2]
      push_cast; ring
  unfold decodeBit
  rw [hco]
  have hv := ZMod.val_intCast (n := D.q) ((if μ then (2 * P : ℤ) else 0) + n)
  have hnl : -(C : ℤ) ≤ n := by omega
  have hnu : n ≤ (C : ℤ) := by omega
  have hCP : (4 * C + 4 : ℤ) ≤ 4 * P := by exact_mod_cast h4 ▸ hC
  cases μ
  · simp only [Bool.false_eq_true, ite_false, zero_add] at hv ⊢
    rcases le_or_gt 0 n with h0 | h0
    · rw [Int.emod_eq_of_lt h0 (by omega)] at hv
      apply decide_eq_false; omega
    · rw [← Int.add_emod_right, Int.emod_eq_of_lt (by omega) (by omega)] at hv
      apply decide_eq_false; omega
  · simp only [ite_true] at hv ⊢
    rw [Int.emod_eq_of_lt (by omega) (by omega)] at hv
    apply decide_eq_true; omega

end AdvancedEncryption.ExpLUT.Prog
