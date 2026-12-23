import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerSimulation
import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerHashLoss
import MxxImplPEExpLUT.Core.ExpLUT.AH.RedGame

namespace AdvancedEncryption.ExpLUT.LayerFamily
open SigabaNeo SigabaNeo.Lattices Prog Cslib Cslib.Probability
open scoped ENNReal

/-- Ring elements sampled in both setups, the simulated ciphertext and both reduction secrets. -/
private def samples (D : Dims) (n : ℕ) :=
  let col := 2*D.K
  let dig := 2*col*D.K
  let helpers := (D.b*2)*col
  let positions := (n+D.b)*dig*col
  let secret := D.mb+D.K+helpers+1
  let setup := D.mb+(D.mb+D.K)+2*helpers+n*col+2*col+2*positions+2
  let cipher := secret+n*col+col+positions
  2*setup+cipher+2*secret

noncomputable def samplingLoss (D : Dims) (n : ℕ) :=
  2*setupSamplingLoss D n + ciphertextSamplingLoss D n + 2*epsRed D

private theorem sampling_count (D : Dims) (n : ℕ) :
    samplingLoss D n = (samples D n*D.N : ℕ)*((2 : ℝ≥0∞)^D.K)⁻¹ := by
  simp only [samplingLoss,setupSamplingLoss,ciphertextSamplingLoss,epsRed,epsU,samples,Wb,Jh,
    Col,Dig,BCol,Fintype.card_fin,Fintype.card_prod,Fintype.card_sum,Nat.cast_mul,Nat.cast_add,Nat.cast_ofNat,
    Nat.cast_one]
  ring

private theorem sampling_numerator (b : ℕ) :
    PolyCost (fun n => samples (dimensions b n) n * (dimensions b n).N) 9 := by
  let D := dimensions b
  have hn : PolyCost (fun n => (D n).N) 2 := ⟨_,ring_size_upper b⟩
  have hu : PolyCost (unitSize b) 1 := ⟨b+16,fun n => by simp [unitSize]⟩
  have hk : PolyCost (fun n => (D n).K) 2 := (PolyCost.const 1024).mul (hu.pow 2)
  have hm : PolyCost (fun n => (D n).mb) 4 :=
    ((PolyCost.const 3).mul (hn.mul hk)).add ((PolyCost.const 408).mul hu)
  let two := PolyCost.const 2
  let col := two.mul hk
  let dig := (two.mul col).mul hk
  let helpers := (PolyCost.const (b*2)).mul col
  let pos := (((PolyCost.index.add (PolyCost.const b)).mul dig).mul col)
  let sec := (((hm.add hk).add helpers).add (PolyCost.const 1))
  let setup := ((((((hm.add (hm.add hk)).add (two.mul helpers)).add (PolyCost.index.mul col)).add
    (two.mul col)).add (two.mul pos)).add two)
  let ct := ((sec.add (PolyCost.index.mul col)).add col).add pos
  exact (((two.mul setup).add ct).add (two.mul sec)).mul hn

/-- Finite-bit implementation errors after accounting for every possible selected attribute. -/
theorem attribute_sampling_loss (b : ℕ) : ∀ᶠ n : ℕ in Filter.atTop,
    (Fintype.card (PE.BranchingProgram.Growing.Attribute n) : ℝ≥0∞) *
      samplingLoss (dimensions b n) n ≤ ((2 : ℝ≥0∞)^(2*n+3))⁻¹ := by
  have h := ((sampling_numerator b).costLe (by decide)).eventually_bound_of_lt
    (show Growth.polynomial 9 (by decide) < Growth.linearExponent by decide +kernel)
  filter_upwards [h] with n hn
  let D := dimensions b n
  have r : ((samples D n * D.N : ℕ) : ℝ) ≤ 2^n := by
    simpa [Growth.linearExponent,Growth.scale,Growth.bound,D] using hn
  have t : samples D n * D.N ≤ 2^n := by exact_mod_cast r
  have s : ((samples D n * D.N : ℕ) : ℝ≥0∞) ≤ 2^n := by exact_mod_cast t
  have card : (Fintype.card (PE.BranchingProgram.Growing.Attribute n) : ℝ≥0∞) = 2^(8*n) := by
    simp only [PE.BranchingProgram.Growing.Attribute,PE.BranchingProgram.Symbol,Fintype.card_fun,Fintype.card_fin]
    change (↑((2^8 : ℕ)^n) : ℝ≥0∞) = _
    push_cast
    rw [pow_mul]
    norm_num
  have ex : 9*n+(2*n+3) ≤ D.K := by
    have u : n+1 ≤ unitSize b n := Nat.le_mul_of_pos_left _ (by omega : 0 < b+16)
    change _ ≤ 1024*(unitSize b n)^2
    have square : unitSize b n ≤ (unitSize b n)^2 := by
      simpa only [pow_one] using Nat.pow_le_pow_right (show 0 < unitSize b n by omega) (show 1 ≤ 2 by decide)
    omega
  rw [card,sampling_count,←mul_assoc]
  calc _ ≤ (2:ℝ≥0∞)^(8*n)*2^n*((2:ℝ≥0∞)^D.K)⁻¹ := by gcongr
       _ ≤ (2:ℝ≥0∞)^(9*n)*((2:ℝ≥0∞)^(9*n+(2*n+3)))⁻¹ := by
         rw [←pow_add,show 8*n+n=9*n by omega]
         gcongr <;> first | exact ex | norm_num
       _ = _ := by
         rw [pow_add,ENNReal.mul_inv (Or.inl (pow_ne_zero _ two_ne_zero)) (Or.inr (pow_ne_zero _ two_ne_zero)),
           ←mul_assoc,ENNReal.mul_inv_cancel (pow_ne_zero _ two_ne_zero) (ENNReal.pow_ne_top ENNReal.ofNat_ne_top),one_mul]

end AdvancedEncryption.ExpLUT.LayerFamily
