import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerParameters
import MxxImplPEExpLUT.Core.ExpLUT.Hybrid5
import MxxImplPEExpLUT.Core.ExpLUT.FloodBound
import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerCorrect
import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerKeySize
import SigabaNeoStd.Machines.Prog.FamilyCost
import MxxImplPEExpLUT.Core.RingBTVW.Params.Stat

namespace AdvancedEncryption.ExpLUT.LayerFamily
open SigabaNeo SigabaNeo.Lattices Prog
open scoped ENNReal
set_option maxRecDepth 8192
set_option maxHeartbeats 800000

private theorem hash_columns (b n : ℕ) :
    Fintype.card (PrI (setting (dimensions b n)) (Fin n)) ≤ 2^(20*unitSize b n) := by
  let u := unitSize b n
  let X := 2^(3*u)
  let K := (dimensions b n).K
  have hk : K ≤ X := digits_upper b n
  have hu := base_le b n
  have hn : n ≤ u := (Nat.le_succ _).trans (Nat.le_mul_of_pos_left _ (by omega : 0 < b+16))
  have huX : u ≤ X := (Nat.lt_two_pow_self (n := u)).le.trans
    (Nat.pow_le_pow_right (by decide) (by omega))
  have hnX := hn.trans huX
  have hbX : b ≤ X := (show b ≤ u by dsimp [u]; omega).trans huX
  simp only [PrI,Col,Dig,Fintype.card_sum,Fintype.card_prod,Fintype.card_fin]
  change n*(2*K)+(2*K+(n*((2*((2*K)*K))*(2*K))+b*((2*((2*K)*K))*(2*K)))) ≤ _
  calc
    _ ≤ X*(2*X)+(2*X+(X*((2*((2*X)*X))*(2*X))+X*((2*((2*X)*X))*(2*X)))) := by gcongr
    _ ≤ 32*X^4 := by
      have h : 1 ≤ X := Nat.two_pow_pos _
      nlinarith [Nat.pow_le_pow_right h (show 2 ≤ 4 by decide),
        Nat.pow_le_pow_right h (show 1 ≤ 4 by decide)]
    _ = 2^(5+3*u*4) := by simp only [X,pow_add,pow_mul]; norm_num
    _ ≤ _ := Nat.pow_le_pow_right (by decide) (by dsimp [u]; omega)

private theorem hash_loss (b n r I : ℕ) (hr : r ≤ 3) (hi : I ≤ 2^(20*unitSize b n)) :
    let D := dimensions b n
    ENNReal.ofReal ((I : ℝ)*(Real.sqrt ((Fintype.card (Fin r → Rg D) : ℝ)*
      ((2 : ℝ)^D.mb)⁻¹)/2)) ≤ ((2 : ℝ≥0∞)^(184*unitSize b n))⁻¹ := by
  intro D
  let e := r*(D.K*D.N)
  have count : Fintype.card (Fin r → Rg D) ≤ 2^e := by
    rw [Fintype.card_fun,Fintype.card_fin]
    change _ ≤ 2^(r*(D.K*D.N))
    rw [Nat.mul_comm r,pow_mul]
    exact Nat.pow_le_pow_left (Params.card_negacyclic_le _ _ D.q_le) _
  have realCount : (Fintype.card (Fin r → Rg D) : ℝ) ≤ (2:ℝ)^e := by exact_mod_cast count
  have entropy : e+2*(204*unitSize b n) ≤ D.mb := by
    have h := Nat.mul_le_mul_right (D.K*D.N) hr
    rw [Nat.mul_comm D.K D.N] at h
    dsimp only [e]
    rw [Nat.mul_comm D.K D.N]
    change _ ≤ 3*(D.N*D.K)+408*unitSize b n
    omega
  rw [← AdvancedEncryption.RingBTVW.Params.ofReal_inv_two_pow]
  apply ENNReal.ofReal_le_ofReal
  apply le_trans _ (AdvancedEncryption.RingBTVW.Params.lhl_le_gen hi entropy (by omega))
  gcongr

/-- Statistical distances of the two public-hash hybrids and the trapdoor hybrid,
with one independent position for each layer. -/
theorem layer_hash_losses (b n : ℕ) :
    let D := dimensions b n
    let ε := ((2 : ℝ≥0∞)^(184*unitSize b n))⁻¹
    delta1 (setting D) (Wb D) (Fin n) ≤ ε ∧ delta5 (setting D) (Wb D) (Fin n) ≤ ε ∧
      deltaT (setting D) (Wb D) ≤ ε := by
  intro D ε
  have col := hash_columns b n
  have τ := (digits_upper b n).trans (Nat.pow_le_pow_right (by decide) (show 3*unitSize b n ≤ 20*unitSize b n by omega))
  refine ⟨?_,?_,?_⟩
  · simpa only [delta1,Wb,Fintype.card_fin] using hash_loss b n 2 _ (by decide) col
  · simpa only [delta5,Wb,Fintype.card_fin] using hash_loss b n 3 _ (by decide) col
  · rw [deltaT,Fintype.card_fin (setting D).τ,Fintype.card_fin D.mb,setting_τ]
    exact hash_loss b n 2 _ (by decide) τ

/-- The ideal-sampling chain pays for the trapdoor hybrid twice. -/
noncomputable def hashFloodLoss (b n : ℕ) : ℝ≥0∞ :=
  let D := dimensions b n
  delta1 (setting D) (Wb D) (Fin n) + (((2 : ℝ≥0∞)^(10*n+8))⁻¹) +
    deltaT (setting D) (Wb D) + delta5 (setting D) (Wb D) (Fin n) + deltaT (setting D) (Wb D)

/-- The five errors still fit the statistical budget after a union over all 8n-bit attributes. -/
theorem attribute_hash_flood_loss (b n : ℕ) :
    (Fintype.card (PE.BranchingProgram.Growing.Attribute n) : ℝ≥0∞)*hashFloodLoss b n ≤
      ((2 : ℝ≥0∞)^(n+1))⁻¹ := by
  obtain ⟨h1,h5,hT⟩ := layer_hash_losses b n
  have hu : n+1 ≤ unitSize b n := Nat.le_mul_of_pos_left _ (by omega : 0 < b+16)
  let ε := ((2 : ℝ≥0∞)^(10*n+8))⁻¹
  have reduce : ((2 : ℝ≥0∞)^(184*unitSize b n))⁻¹ ≤ ε :=
    ENNReal.inv_le_inv.mpr (pow_le_pow_right₀ (by norm_num) (by omega : 10*n+8 ≤ 184*unitSize b n))
  have sum : hashFloodLoss b n ≤ 5*ε := by
    unfold hashFloodLoss
    calc _ ≤ ε+ε+ε+ε+ε := add_le_add (add_le_add (add_le_add (add_le_add (h1.trans reduce) le_rfl)
            (hT.trans reduce)) (h5.trans reduce)) (hT.trans reduce)
         _ = _ := by ring
  have card : (Fintype.card (PE.BranchingProgram.Growing.Attribute n) : ℝ≥0∞) = (2 : ℝ≥0∞)^(8*n) := by
    simp only [PE.BranchingProgram.Growing.Attribute,PE.BranchingProgram.Symbol,Fintype.card_fun,Fintype.card_fin]
    change (↑((2^8 : ℕ)^n) : ℝ≥0∞) = _
    push_cast
    rw [pow_mul]
    norm_num
  rw [card]
  calc (2:ℝ≥0∞)^(8*n)*hashFloodLoss b n ≤ (2:ℝ≥0∞)^(8*n)*(5*ε) := by gcongr
       _ ≤ (2:ℝ≥0∞)^(8*n)*(2^3*ε) := by gcongr <;> norm_num
       _ = (2:ℝ≥0∞)^(8*n+3)*ε := by rw [pow_add,mul_assoc]
       _ ≤ _ := by
         unfold ε
         rw [show 10*n+8 = (8*n+3)+(2*n+5) by omega,pow_add (2:ℝ≥0∞) (8*n+3) (2*n+5),ENNReal.mul_inv (Or.inl (pow_ne_zero _ two_ne_zero)) (Or.inr (pow_ne_zero _ two_ne_zero))]
         rw [←mul_assoc,ENNReal.mul_inv_cancel (pow_ne_zero _ two_ne_zero) (ENNReal.pow_ne_top ENNReal.ofNat_ne_top),one_mul]
         exact ENNReal.inv_le_inv.mpr (pow_le_pow_right₀ (by norm_num) (by omega))

private noncomputable def floodNumerator (b n : ℕ) :=
  let D := dimensions b n
  floodCount (setting D) (Fin n) * (D.N*(D.mb*16))

private theorem numerator_degree (b : ℕ) : PolyCost (floodNumerator b) 13 := by
  let D := dimensions b
  have hn : PolyCost (fun n => (D n).N) 2 := ⟨_,ring_size_upper b⟩
  have hu : PolyCost (unitSize b) 1 := ⟨b+16,fun n => by simp [unitSize]⟩
  have hk : PolyCost (fun n => (D n).K) 2 := (PolyCost.const 1024).mul (hu.pow 2)
  have hm : PolyCost (fun n => (D n).mb) 4 :=
    ((PolyCost.const 3).mul (hn.mul hk)).add ((PolyCost.const 408).mul hu)
  let col := (PolyCost.const 2).mul hk
  let dig := ((PolyCost.const 2).mul col).mul hk
  unfold floodNumerator
  simp only [floodCount_eq,setting_τ,setting_b,Fintype.card_fin]
  exact (((((PolyCost.const b).mul dig).mul col).add (PolyCost.index.mul col)).add
    ((PolyCost.index.mul dig).mul col) |>.add col).mul (hn.mul (hm.mul (PolyCost.const 16)))

private theorem flood_at (D : Dims) (n e : ℕ) :
    ∀ eb ∈ (iidLaw (cbdR D 16) (BCol (Wb D) (setting D).τ)).support,
      ∀ zr : PrI (setting D) (Fin n) → Wb D → Bool,
      Cslib.Probability.CloseTo
        ((floodLaw (setting D) (Fin n) (floodR D e)).map (· + floodShift eb zr))
        (floodLaw (setting D) (Fin n) (floodR D e))
        (floodCount (setting D) (Fin n) * (((D.N*(D.mb*16) : ℕ) : ℝ≥0∞) / (2^e : ℕ))) := by
  let : NeZero (2^e) := ⟨by positivity⟩
  have law : floodR D e = floodRing D.N D.q (2^e) := rfl
  rw [law]
  simpa only [Wb,Fintype.card_fin] using hflood_floodRing (Pos := Fin n) (coefficientNorm D)
    (fun _ => rfl) (Wb := Wb D) (2^e) (cbd_short D)

/-- Flooding loss for the implemented sampler and all fresh positions. The bound leaves
room to sum over all 2^(8n) possible attributes in a selective-to-adaptive reduction. -/
theorem layer_flood_loss (b : ℕ) : ∀ᶠ n : ℕ in Filter.atTop,
    let D := dimensions b n
    ∀ eb ∈ (iidLaw (cbdR D 16) (BCol (Wb D) (setting D).τ)).support,
      ∀ zr : PrI (setting D) (Fin n) → Wb D → Bool,
      Cslib.Probability.CloseTo
        ((floodLaw (setting D) (Fin n) (floodR D (floodBits b n))).map (· + floodShift eb zr))
        (floodLaw (setting D) (Fin n) (floodR D (floodBits b n)))
        (((2 : ℝ≥0∞)^(10*n+8))⁻¹) := by
  have H := ((numerator_degree b).costLe (by decide)).eventually_bound_of_lt
    (show Growth.polynomial 13 (by decide) < Growth.linearExponent by decide +kernel)
  filter_upwards [H] with n hn
  have realBound : (floodNumerator b n : ℝ) ≤ 2^n := by
    simpa [Growth.linearExponent,Growth.bound,Growth.scale] using hn
  have integerBound : floodNumerator b n ≤ 2^n := by exact_mod_cast realBound
  intro D eb he zr
  let W := 2^floodBits b n
  apply (flood_at D n (floodBits b n) eb he zr).mono
  rw [←mul_div_assoc]
  change (floodCount (setting D) (Fin n) : ℝ≥0∞) * ↑(D.N*(D.mb*16)) / ↑W ≤ _
  rw [←Nat.cast_mul]
  apply ENNReal.div_le_of_le_mul
  have hw : floodNumerator b n * 2^(10*n+8) ≤ W := by
    apply (Nat.mul_le_mul_right _ integerBound).trans
    rw [←pow_add]
    apply Nat.pow_le_pow_right (by decide)
    have := Nat.le_mul_of_pos_left (n+1) (by omega : 0 < b+16)
    dsimp [W,floodBits,unitSize]
    nlinarith
  have h : (floodNumerator b n : ℝ≥0∞) * (2:ℝ≥0∞)^(10*n+8) ≤ ↑W := by exact_mod_cast hw
  have ne : (2:ℝ≥0∞)^(10*n+8) ≠ 0 := pow_ne_zero _ two_ne_zero
  have finite : (2:ℝ≥0∞)^(10*n+8) ≠ ⊤ := ENNReal.pow_ne_top ENNReal.ofNat_ne_top
  change (floodNumerator b n : ℝ≥0∞) ≤ _
  calc _ = (floodNumerator b n * (2:ℝ≥0∞)^(10*n+8))*((2:ℝ≥0∞)^(10*n+8))⁻¹ := by
             rw [mul_assoc,ENNReal.mul_inv_cancel ne finite,mul_one]
       _ ≤ W * ((2:ℝ≥0∞)^(10*n+8))⁻¹ := mul_le_mul_left h _
       _ = _ := mul_comm _ _

end AdvancedEncryption.ExpLUT.LayerFamily
