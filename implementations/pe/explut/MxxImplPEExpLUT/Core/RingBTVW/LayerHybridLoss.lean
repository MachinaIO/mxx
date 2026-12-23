import MxxImplPEExpLUT.Core.RingBTVW.LayerRegistry
import SigabaNeoStd.Crypto.QuadLoss
import MxxImplPEExpLUT.Core.RingBTVW.LayerSampling
import MxxImplPEExpLUT.Core.RingBTVW.LayerEncryptionCoins
import MxxImplPEExpLUT.Core.RingBTVW.Params.Advantage

/-! Leftover-hash losses for all eight fresh input wires of every layer. -/
namespace AdvancedEncryption.RingBTVW.LayerProgram

open SigabaNeo SigabaNeo.Lattices Matrix Fresh Family Cslib Cslib.Probability
open Concrete (pow_mul_le)
open scoped ENNReal

private theorem input_le {S : ℕ} (hS : 0 < S) (n : ℕ) :
    n*8 ≤ 2^scale (parameterIndex S n) := by
  apply le_trans _ (show scale (parameterIndex S n) < 2^scale (parameterIndex S n) from Nat.lt_two_pow_self).le
  have h := index_le (parameterIndex S n)
  change 128*(3+n*(S*1020)) ≤ 128*scale (parameterIndex S n) at h
  have u := Nat.mul_le_mul_left n (show 8 ≤ S*1020 by omega)
  omega

private theorem jc_bound {S : ℕ} (hS : 0 < S) (n : ℕ) :
    let m := parameterIndex S n
    Fintype.card (JC (ringAt m n)) ≤ 2^(130*scale m) := by
  intro m
  have hs := scale_pos m
  have cube : 8*(digits m)^3 ≤ 2^(3 + 28*scale m*3) := by
    rw [pow_add,pow_mul]
    exact Nat.mul_le_mul_left _ (Nat.pow_le_pow_left (digits_le m) _)
  exact Params.card_JC_le (digit_capacity m) (input_le hS n) cube (degree_le m) (by dsimp only [m] at *; omega)

private theorem hc_bound {S : ℕ} (hS : 0 < S) (n : ℕ) :
    let m := parameterIndex S n
    Fintype.card (HC (ringAt m n)) ≤ 2^(131*scale m) := by
  intro m
  have hs := scale_pos m
  refine (Params.card_HC_le (digit_capacity m) (jc_bound hS n) ?_).trans
    (Nat.pow_le_pow_right (by decide) (show 130*scale m+1 ≤ 131*scale m by omega))
  have h := pow_mul_le (input_le hS n) (pow_mul_le (le_refl (2^1)) (digits_le m))
  exact h.trans (Nat.pow_le_pow_right (by decide) (by dsimp only [m] at *; omega))

private theorem ring_card (m : ℕ) :
    Fintype.card (Rg (degree m) (modulusBits m)) = 2^(modulusBits m * degree m) := by
  rw [Fintype.card_congr Negacyclic.coeffsEquiv,Fintype.card_fun,Fintype.card_fin,ZMod.card,← pow_mul]

/-- The loss for hybrid one at the ring parameters used by the submitted machines. -/
theorem layer_delta_one {S : ℕ} (hS : 0 < S) (n : ℕ) :
    let m := parameterIndex S n
    delta1 (ringAt m n) (Fin (columns m)) ≤ ((2 : ℝ≥0∞)^(368*scale m))⁻¹ := by
  intro m
  rw [← Params.ofReal_inv_two_pow,delta1]
  apply ENNReal.ofReal_le_ofReal
  have hc : (Fintype.card (Fin 1 → Rg (degree m) (modulusBits m)) : ℝ) =
      (2 : ℝ)^(modulusBits m * degree m) := by
    rw [Fintype.card_fun,ring_card,Fintype.card_fin,pow_one]; push_cast; rfl
  rw [hc,Fintype.card_fin]
  apply Params.lhl_le_gen (jc_bound hS n) (s := 500*scale m)
  · have := hash_entropy m; omega
  · dsimp only [m] at *; omega

/-- The two-ring-element hash in hybrid six uses the same growing attribute set. -/
theorem layer_delta_six {S : ℕ} (hS : 0 < S) (n : ℕ) :
    let m := parameterIndex S n
    delta6 (ringAt m n) (Fin (columns m)) ≤ ((2 : ℝ≥0∞)^(368*scale m))⁻¹ := by
  intro m
  rw [← Params.ofReal_inv_two_pow,delta6]
  apply ENNReal.ofReal_le_ofReal
  have hc : (Fintype.card (Fin 2 → Rg (degree m) (modulusBits m)) : ℝ) =
      (2 : ℝ)^(2*(modulusBits m * degree m)) := by
    rw [Fintype.card_fun,ring_card,Fintype.card_fin,←pow_mul,mul_comm _ 2]; push_cast; rfl
  rw [hc,Fintype.card_fin]
  exact Params.lhl_le_gen (hc_bound hS n) (s := 500*scale m) (by have := hash_entropy m; omega) (by dsimp only [m] at *; omega)

/-- Shifting the actual encryption flood by a short error row in hybrid four. -/
theorem layer_flood {S : ℕ} (hS : 0 < S) (n L : ℕ) :
    let m := parameterIndex S n
    let c := config m L
    ∀ v ∈ (Encryption.rest (digit_capacity m) c n).support,
      ∀ w : JC (ringAt m n) → (Fin c.d → Bool),
        CloseTo ((Encryption.flood (digit_capacity m) c n).map fun e j => e j + v.2.1 * wMat w j)
          (Encryption.flood (digit_capacity m) c n) (((2 : ℝ≥0∞)^(490*scale m))⁻¹) := by
  intro m c v hv w
  have he : rnorm v.2.1 ≤ 16 := by
    simp only [Encryption.rest,lawRestNF,PMF.monad_bind_eq_bind,PMF.monad_pure_eq_pure,
      PMF.mem_support_bind_iff,PMF.mem_support_pure_iff] at hv
    obtain ⟨_, -, _, -, e, he, _, -, _, -, _, -, _, -, rfl⟩ := hv
    exact rowLaw_short (fun _ ha => polyOf_short (error_short m L) ha) he
  have : NeZero (2^c.w) := ⟨by positivity⟩
  apply CloseTo.mono (flood_hyp (S := ringAt m n) (2^c.w) 16 v.2.1 he w)
  rw [← Params.ofReal_inv_two_pow]
  apply ENNReal.ofReal_le_ofReal
  have hA := pow_mul_le (pow_mul_le (jc_bound hS n) (degree_le m))
    (pow_mul_le (pow_mul_le (columns_le m) (degree_le m)) (le_refl (2^4)))
  have hb := Params.rpow_div_le hA (b := 490*scale m) (w := floodBits m)
    (by unfold floodBits; have := scale_pos m; dsimp only [m] at *; omega)
  rw [Fintype.card_fin]
  push_cast at hb ⊢
  exact hb

/-- Sum of the five statistical terms after summing over the stage-one attribute choice. -/
noncomputable def hybridStat (S n : ℕ) : ℝ≥0∞ :=
  let m := parameterIndex S n
  let h := (Fintype.card (PE.BranchingProgram.Growing.Attribute n) : ℝ≥0∞)
  let a := delta1 (ringAt m n) (Fin (columns m))
  let b := delta6 (ringAt m n) (Fin (columns m))
  h*a + h*((2 : ℝ≥0∞)^(490*scale m))⁻¹ + h*b + h*a + h*a

theorem hybridStat_le {S : ℕ} (hS : 0 < S) (n : ℕ) :
    hybridStat S n ≤ ((2 : ℝ≥0∞)^(n+1))⁻¹ := by
  let m := parameterIndex S n
  have hs := scale_pos m
  have hi := index_le m
  change 128*(3+n*(S*1020)) ≤ 128*scale m at hi
  have hn := Nat.mul_le_mul_left n (show 9 ≤ S*1020 by omega)
  have card : (Fintype.card (PE.BranchingProgram.Growing.Attribute n) : ℝ≥0∞) ≤ 2^(8*n) := by
    simp only [PE.BranchingProgram.Growing.Attribute,PE.BranchingProgram.Symbol,Fintype.card_fun,Fintype.card_fin]
    change (↑((2^8 : ℕ)^n) : ℝ≥0∞) ≤ _
    push_cast
    rw [pow_mul]
    norm_num
  let x := ((2 : ℝ≥0∞)^(n+1+3))⁻¹
  have term {δ : ℝ≥0∞} (h : δ ≤ ((2 : ℝ≥0∞)^(368*scale m))⁻¹) :
      (Fintype.card (PE.BranchingProgram.Growing.Attribute n) : ℝ≥0∞)*δ ≤ x := by
    have ex : 8*n+(n+1+3) ≤ 368*scale m := by omega
    exact Params.card_mul_le (a := 8*n) (t := n+1+3) card le_rfl
      (h.trans (ENNReal.inv_le_inv.mpr (pow_le_pow_right₀ (by norm_num) ex)))
  have d1 := term (layer_delta_one hS n)
  have d6 := term (layer_delta_six hS n)
  have df := term (ENNReal.inv_le_inv.mpr (pow_le_pow_right₀ (by norm_num : (1 : ℝ≥0∞) ≤ 2)
    (show 368*scale m ≤ 490*scale m by omega)))
  unfold hybridStat
  calc _ ≤ x+x+x+x+x := add_le_add (add_le_add (add_le_add (add_le_add d1 df) d6) d1) d1
       _ = 5*x := by ring
       _ ≤ 2^3*x := by gcongr; norm_num
       _ = _ := by unfold x; rw [Nat.add_comm (n+1) 3]; exact Params.two_pow_mul_inv 3 _

/-- Squared statistical loss at the internal two-bits-per-index target. -/
theorem hybridStat_squared {S : ℕ} (hS : 0 < S) (n : ℕ) :
    4*(2 : ℝ)^(2*n)*(hybridStat S n).toReal^2 ≤ 1 := by
  have h := ENNReal.toReal_mono (ENNReal.inv_ne_top.mpr (pow_ne_zero _ two_ne_zero))
    (hybridStat_le hS n)
  rw [ENNReal.toReal_inv,ENNReal.toReal_pow,ENNReal.toReal_ofNat] at h
  calc
    _ ≤ 4*(2 : ℝ)^(2*n)*(((2 : ℝ)^(n+1))⁻¹)^2 :=
      mul_le_mul_of_nonneg_left (pow_le_pow_left₀ ENNReal.toReal_nonneg h 2) (by positivity)
    _ = 1 := by rw [pow_succ,show 2*n = n*2 by omega,pow_mul]; field_simp; ring

/-- Combine the three distinguishing gaps once their machines have been constructed.
Both the real and ideal third-hybrid reductions use the same registered instance. -/
theorem hybrid_gain_bound {S : ℕ} (hS : 0 < S)
    (three : (premise S .three).Holds) (five : (premise S .five).Holds)
    {C : ℕ → ℕ} {u : Growth} (hc : CostLe C u) (hu : u < Growth.linearExponent) :
    ∀ᶠ n in Filter.atTop, ∀ (budget : ℕ) (g : ℝ) (R₃ R₅ Rᵢ : Machine),
      let gap := fun j R => Real.sqrt ((decisionProblem (latticeParameters (S,j) n)).gain R)
      1 ≤ budget → 0 < C n → g^2 ≤ 1 →
      (∀ R ∈ [R₃,R₅,Rᵢ], (R.cost : ℝ) ≤ C n * (budget : ℝ)^2) →
      |g| ≤ (hybridStat S n).toReal + gap .three R₃ + gap .five R₅ + gap .three Rᵢ →
      (2 : ℝ)^(2*n)*g^2 ≤ budget := by
  filter_upwards [pointwise_budget S .three three,pointwise_budget S .five five,
    PE.eventually_quad_budget hc hu] with n h3 h5 hn
  intro budget g R₃ R₅ Rᵢ gap hb hC hg1 cost hg
  have room : 64*((2 : ℝ)^(2*n))^2*C n ≤ 2^(7*n) := by
    calc _ = (64*((2 : ℝ)^n)^2*C n)*2^(2*n) := by rw [show 2*n = n+n by omega,pow_add]; ring
         _ ≤ (2 : ℝ)^(4*n)*2^(2*n) := by gcongr
         _ ≤ _ := by rw [← pow_add]; exact pow_le_pow_right₀ (by norm_num) (by omega)
  have step j (R : Machine) (hR : R ∈ [R₃,R₅,Rᵢ])
      (h : PE.PointwiseHard (decisionProblem (latticeParameters (S,j) n)) (7*n)) :
      (2 : ℝ)^(7*n)*(gap j R)^2 ≤ C n * (budget : ℝ)^2 := by
    dsimp only [gap]
    rw [Real.sq_sqrt (Problem.gain_nonneg ..)]
    exact (h R).trans (cost R hR)
  exact quad_loss _ _ _ _ _ _ _ _ _ (by positivity) room (by exact_mod_cast hC)
    (by exact_mod_cast hb) (hybridStat_squared hS n) ENNReal.toReal_nonneg
    (step .three R₃ (by simp) h3) (step .five R₅ (by simp) h5) (step .three Rᵢ (by simp) h3)
    (by simpa only [gap,abs_of_nonneg (Real.sqrt_nonneg _)] using hg) hg1

end AdvancedEncryption.RingBTVW.LayerProgram
