import MxxStd.Examples.RegevPKE.Adaptive
import MxxStd.Examples.RegevPKE.Bridge
import MxxStd.Examples.RegevPKE.Registry

/-!
# Accounting for the IND-CPA reduction

A simulator is run twice, once for each challenge bit. Each invocation has
exactly the input distribution from the decision problem in the registry.
We add the two computational and two statistical gaps before squaring.
All bounds hold at a common index for every non-uniform adversary.
-/

namespace SigabaNeo.Examples.RegevPKE
open SigabaNeo.Lattices Cslib Cslib.Probability Matrix
open SigabaNeo.DSL SigabaNeo.Foundations
open ROM
noncomputable section
namespace CPA
open Filter

def Realizes (κ : ℕ) (M : Machine 5) (b : Bool) (B : Machine) : Prop :=
  ∀ p : Pair κ, B.run (instanceWord p) = simulate M b p

def Efficient : Prop :=
  ∀ᶠ κ in atTop, ∀ M : Machine 5, M.cost ≤ budget κ →
    ∀ b : Bool, ∃ B : Machine, Realizes κ M b B ∧ B.cost ≤ (budget κ)^29 * M.cost

variable {κ : ℕ} {M : Machine 5} {b : Bool} {B : Machine}

private theorem acceptance (h : Realizes κ M b B) (D : PMF (Pair κ)) :
    B.acceptProb (D.map instanceWord) = prob (D.bind (simulate M b)) accepts := by
  have he : {w | accepts w = true} = {([true] : Bits)} := by ext; simp [accepts]
  unfold Machine.acceptProb prob
  rw [he, PMF.toOuterMeasure_apply_singleton, PMF.bind_map]
  exact congrArg (fun d : PMF Bits ↦ (d [true]).toReal)
    (congrArg (PMF.bind D) (funext h))

theorem reduction (h : Realizes κ M b B) :
    (LWE.Game (parameters κ)).problem.gain B =
      (prob ((genuine κ).bind (simulate M b)) accepts -
        prob ((randomKey κ).bind (simulate M b)) accepts)^2 := by
  change (B.acceptProb (ModuleLWE.realLaw (parameters κ).toModule) -
    B.acceptProb (ModuleLWE.idealLaw (parameters κ).toModule))^2 = _
  rw [registry_real,registry_ideal,acceptance h,acceptance h]
  rfl

theorem decision_budget (h : premise.Holds) :
    ∀ᶠ κ in atTop, ∀ B : Machine,
      ((2:ℝ)^κ)^31 * (LWE.Game (parameters κ)).problem.gain B ≤ B.cost := by
  filter_upwards [(premise_iff.mp h) 1 zero_lt_one] with κ hk
  have he : (growth(2 ^ (32 * κ))).bound (-1) κ = ((2:ℝ)^κ)^31 := by
    norm_num [Growth.bound,Growth.scale,←pow_mul]
    rw [← Real.rpow_natCast]
    push_cast
    rw [mul_comm]
  rw [← he]
  exact hk

private theorem computational (hκ : 4 ≤ κ)
    (hh : ∀ B : Machine, ((2:ℝ)^κ)^31 * (LWE.Game (parameters κ)).problem.gain B ≤ B.cost)
    (h : Realizes κ M b B) (hc : B.cost ≤ (budget κ)^29 * M.cost) :
    16 * (2:ℝ)^κ * (prob ((genuine κ).bind (simulate M b)) accepts -
      prob ((randomKey κ).bind (simulate M b)) accepts)^2 ≤ M.cost := by
  have h16 : (16:ℝ) ≤ 2^κ := by
    calc
      (16:ℝ) = 2^4 := by norm_num
      _ ≤ 2^κ := pow_le_pow_right₀ (by norm_num) hκ
  rw [← reduction h]
  apply le_of_mul_le_mul_left _ (by positivity : 0 < ((2:ℝ)^κ)^29)
  calc
    _ ≤ ((2:ℝ)^κ)^29 * (2^κ * 2^κ * (LWE.Game (parameters κ)).problem.gain B) := by
      have := (LWE.Game (parameters κ)).problem.gain_nonneg B
      gcongr
    _ = ((2:ℝ)^κ)^31 * (LWE.Game (parameters κ)).problem.gain B := by ring
    _ ≤ B.cost := hh B
    _ ≤ _ := by unfold budget at hc; exact_mod_cast hc

private theorem four_gaps (T C x y j u v : ℝ) (ht : 0 ≤ T)
    (h₁ : 16*T*(x-u)^2 ≤ C) (h₂ : 16*T*(y-v)^2 ≤ C)
    (h₃ : 16*T*(u-j)^2 ≤ C) (h₄ : 16*T*(v-j)^2 ≤ C) : T*(x-y)^2 ≤ C := by
  have hs : (x-y)^2 ≤ 4*((x-u)^2 + (y-v)^2 + (u-j)^2 + (v-j)^2) := by
    nlinarith [sq_nonneg ((x-j)+(y-j)), sq_nonneg ((x-u)-(u-j)), sq_nonneg ((y-v)-(v-j))]
  linarith [mul_le_mul_of_nonneg_left hs ht]

private theorem small (hκ : 4 ≤ κ)
    (hh : ∀ B : Machine, ((2:ℝ)^κ)^31 * (LWE.Game (parameters κ)).problem.gain B ≤ B.cost)
    (he : ∀ b : Bool, ∃ B : Machine, Realizes κ M b B ∧ B.cost ≤ (budget κ)^29 * M.cost)
    {I : ℕ → ROM.Impl} (hI : oracle.Holds I) :
    (2:ℝ)^κ * (advantage (lrGame κ) (input κ) M (ext (I κ)))^2 ≤ M.cost := by
  obtain ⟨Bt,ht,hct⟩ := he true
  obtain ⟨Bf,hf,hcf⟩ := he false
  have stat (b : Bool) : 16*(2:ℝ)^κ * (prob ((randomKey κ).bind (simulate M b)) accepts -
      prob (idealOutput κ M) accepts)^2 ≤ M.cost := by
    have hs := pow_le_pow_left₀ (abs_nonneg _) (statistical κ M b) 2
    rw [sq_abs] at hs
    exact (mul_le_mul_of_nonneg_left hs (by positivity)).trans
      ((loss_bound κ).trans (by exact_mod_cast M.one_le_cost))
  rw [advantage,guess_prob hI,guess_prob hI]
  exact four_gaps _ _ _ _ _ _ _ (by positivity) (computational hκ hh ht hct)
    (computational hκ hh hf hcf) (stat true) (stat false)

private theorem prob_range {α : Type} (D : PMF α) (f : α → Bool) : prob D f ∈ Set.Icc (0:ℝ) 1 :=
  ⟨ENNReal.toReal_nonneg, by
    unfold prob
    simpa using ENNReal.toReal_mono ENNReal.one_ne_top (PMF.toOuterMeasure_le_one D {x | f x})⟩

private theorem large (h : budget κ ≤ M.cost) (I : ROM.Impl) :
    (2:ℝ)^κ * (advantage (lrGame κ) (input κ) M (ext I))^2 ≤ M.cost := by
  have hr (b : Bool) : Prog.guessProb (lrGame κ) (input κ) M b (ext I) ∈ Set.Icc (0:ℝ) 1 :=
    prob_range _ _
  have hs : (advantage (lrGame κ) (input κ) M (ext I))^2 ≤ 1 := by
    rw [advantage]
    obtain ⟨ht,ht'⟩ := hr true
    obtain ⟨hf,hf'⟩ := hr false
    rw [sq_le_one_iff_abs_le_one,abs_le]
    constructor <;> linarith
  exact (mul_le_of_le_one_right (by positivity) hs).trans (by unfold budget at h; exact_mod_cast h)

/-- The slack in the target can be chosen independently of the adversary. -/
theorem secure (he : Efficient) (hp : premise.Holds) {I : ℕ → ROM.Impl} (hI : oracle.Holds I) :
    DecisionHard 5 (fun κ ↦ Ext.advCost oracle κ) lrGame input
      (fun κ ↦ ext (I κ)) growth(2 ^ κ) := by
  intro ε hε
  filter_upwards [he,decision_budget hp,eventually_ge_atTop 4] with κ hsim hh hκ M
  have hpow : (growth(2 ^ κ)).bound (-ε) κ ≤ (2:ℝ)^κ := by
    norm_num [Growth.bound,Growth.scale]
    rw [← Real.rpow_natCast]
    apply Real.rpow_le_rpow_of_exponent_le (by norm_num)
    simpa using mul_le_mul_of_nonneg_right (show 1 + -ε ≤ 1 by linarith) (Nat.cast_nonneg (α := ℝ) κ)
  unfold advGain
  split
  · apply le_trans (mul_le_mul_of_nonneg_right hpow (sq_nonneg _))
    apply le_trans _ (Nat.cast_le.mpr (Nat.le_add_right M.cost _))
    rcases le_total M.cost (budget κ) with hc | hc
    · exact small hκ hh (hsim M hc) hI
    · exact large hc (I κ)
  · simp

end CPA
end

end SigabaNeo.Examples.RegevPKE
