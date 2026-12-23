import MxxStd.Machines.Prog.TableCost

namespace SigabaNeo
open Filter Topology

/-- An upper polynomial degree with subpolynomial slack, including degree zero
for loop counters of logarithmic length. -/
def LeadingDegree (f : ℕ → ℕ) (d : ℕ) : Prop := ∀ ε : ℝ, 0 < ε →
  ∀ᶠ n : ℕ in atTop, (f n : ℝ) ≤ (n : ℝ)^((d : ℝ)+ε)

namespace LeadingDegree

variable {f g : ℕ → ℕ} {d e : ℕ}

theorem mono (h : LeadingDegree g d) (le : ∀ n, f n ≤ g n) : LeadingDegree f d := by
  intro ε pos
  filter_upwards [h ε pos] with n hn
  exact (Nat.cast_le.mpr (le n)).trans hn

theorem weaken (h : LeadingDegree f d) (de : d ≤ e) : LeadingDegree f e := by
  intro ε pos
  filter_upwards [h ε pos,eventually_ge_atTop (1 : ℕ)] with n bound hn
  exact bound.trans (Real.rpow_le_rpow_of_exponent_le (by exact_mod_cast hn) (by gcongr))

theorem of_polyCost (h : PolyCost f d) : LeadingDegree f d := by
  obtain ⟨C,hC⟩ := h
  intro ε pos
  have grow := ((tendsto_rpow_atTop pos).comp (tendsto_natCast_atTop_atTop (R := ℝ))).eventually_ge_atTop ((C*2^d : ℕ) : ℝ)
  filter_upwards [grow,eventually_ge_atTop (1 : ℕ)] with n large hn
  have bound := (hC n).trans (Nat.mul_le_mul_left C (Nat.pow_le_pow_left (by omega : n+1 ≤ 2*n) d))
  rw [mul_pow,←Nat.mul_assoc] at bound
  rw [Real.rpow_add (by positivity : (0 : ℝ) < n),Real.rpow_natCast,mul_comm]
  exact (show (f n : ℝ) ≤ (C*2^d : ℕ)*(n : ℝ)^d by exact_mod_cast bound).trans
    (mul_le_mul_of_nonneg_right large (by positivity))

theorem add (h : LeadingDegree f d) (k : LeadingDegree g e) :
    LeadingDegree (fun n => f n+g n) (max d e) := by
  intro ε pos
  have half := half_pos pos
  have grow := ((tendsto_rpow_atTop half).comp (tendsto_natCast_atTop_atTop (R := ℝ))).eventually_ge_atTop 2
  filter_upwards [(h.weaken (Nat.le_max_left d e)) _ half,(k.weaken (Nat.le_max_right d e)) _ half,
    grow,eventually_ge_atTop (1 : ℕ)] with n hf hg large hn
  rw [Nat.cast_add,show ((max d e : ℕ) : ℝ)+ε = (((max d e : ℕ) : ℝ)+ε/2)+ε/2 by ring,
    Real.rpow_add (by positivity : (0 : ℝ) < n)]
  exact (add_le_add hf hg).trans ((by ring_nf : (n : ℝ)^(((max d e : ℕ) : ℝ)+ε/2) +
    (n : ℝ)^(((max d e : ℕ) : ℝ)+ε/2) = (n : ℝ)^(((max d e : ℕ) : ℝ)+ε/2)*2).le.trans
    (mul_le_mul_of_nonneg_left large (by positivity)))

theorem mul (h : LeadingDegree f d) (k : LeadingDegree g e) :
    LeadingDegree (fun n => f n*g n) (d+e) := by
  intro ε pos
  filter_upwards [h _ (half_pos pos),k _ (half_pos pos),eventually_ge_atTop (1 : ℕ)] with n hf hg hn
  rw [Nat.cast_mul,Nat.cast_add,show (d : ℝ)+e+ε = (d+ε/2)+(e+ε/2) by ring,
    Real.rpow_add (by positivity : (0 : ℝ) < n)]
  exact mul_le_mul hf hg (by positivity) (by positivity)

theorem max (h : LeadingDegree f d) (k : LeadingDegree g e) :
    LeadingDegree (fun n => Max.max (f n) (g n)) (Max.max d e) :=
  (h.add k).mono fun n => by omega

theorem size : LeadingDegree Nat.size 0 := by
  intro ε pos
  have half := half_pos pos
  have logs := ((isLittleO_log_rpow_atTop half).comp_tendsto
    (tendsto_natCast_atTop_atTop (R := ℝ))).bound (show 0 < Real.log 2 by positivity)
  have grow := ((tendsto_rpow_atTop half).comp (tendsto_natCast_atTop_atTop (R := ℝ))).eventually_ge_atTop 2
  filter_upwards [logs,grow,eventually_ge_atTop (1 : ℕ)] with n logBound large hn
  have hn' : 1 ≤ (n : ℝ) := by exact_mod_cast hn
  have hp : (0 : ℝ) < n := by positivity
  have hsize : n.size ≤ n.log2+1 := Nat.size_le.mpr (by
    rw [Nat.log2_eq_log_two]; exact Nat.lt_pow_of_log_lt (by decide) (by omega))
  have hlog := Real.log2_le_logb n
  rw [Real.logb] at hlog
  simp only [Function.comp_apply,Real.norm_eq_abs,abs_of_nonneg (Real.log_nonneg hn'),
    abs_of_nonneg (Real.rpow_nonneg hp.le _)] at logBound
  have hr := (div_le_iff₀ (by positivity : (0:ℝ)<Real.log 2)).mpr (by simpa [mul_comm] using logBound)
  have hs : (n.size : ℝ) ≤ (n.log2 : ℝ)+1 := by exact_mod_cast hsize
  simp only [Nat.cast_zero,zero_add]
  rw [show ε = ε/2+ε/2 by ring,Real.rpow_add hp]
  change 2 ≤ (n : ℝ)^(ε/2) at large
  nlinarith [sq_nonneg ((n : ℝ)^(ε/2)-2)]

theorem costLe (h : LeadingDegree f d) (pos : 0 < d) : CostLe f (.polynomial d (by exact_mod_cast pos)) := by
  intro ε hε
  filter_upwards [h ε hε,eventually_gt_atTop (0 : ℕ)] with n hn hp
  simpa only [Growth.polynomial_bound _ _ hp,Rat.cast_natCast] using hn

end LeadingDegree
end SigabaNeo
