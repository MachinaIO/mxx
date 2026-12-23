import Mathlib.Analysis.SpecialFunctions.Pow.Asymptotics
import MxxStd.Machines.Prog.HeaderCost
import SigabaNeo.Trusted.TightCost

namespace SigabaNeo
open Filter Topology

private theorem size_power (n d : ℕ) : (n^d).size ≤ 1+d*n.size := by
  induction d with
  | zero => simp
  | succ d ih =>
    rw [pow_succ, Nat.succ_mul]
    have := Compose.size_mul_le (n^d) n
    omega

/-- The bit length of a polynomially bounded state index is at most linear
in the family index. This gives an integer-degree bound even before passing to Growth. -/
theorem PolyCost.bitLength {f : ℕ → ℕ} {d : ℕ} (h : PolyCost f d) :
    PolyCost (fun n => (f n).size) 1 := by
  obtain ⟨C,hC⟩ := h
  refine ⟨C.size+1+d, fun n => ?_⟩
  have p := (Nat.size_le_size (hC n)).trans (Compose.size_mul_le C ((n+1)^d))
  have q := size_power (n+1) d
  have r : (n+1).size ≤ n+1 := Nat.size_le.mpr Nat.lt_two_pow_self
  have u := Nat.mul_le_mul_left d r
  simp only [pow_one]
  nlinarith [Nat.le_add_right n 1, Nat.zero_le (C.size*n)]

theorem Machine.polyCost_bitLength {M : ℕ → Machine} {k a b : ℕ}
    (htapes : ∀ n, (M n).tapes = k) (ht : PolyCost (fun n => (M n).time) a)
    (hs : PolyCost (fun n => (M n).states) b) :
    PolyCost (fun n => (M n).cost) (max a (b+1)) := by
  have he : PolyCost (fun n => Machine.entryBits k (M n).states 0) 1 := by
    simpa [Machine.entryBits] using (PolyCost.const (4+4*k)).add hs.bitLength
  apply (ht.add ((hs.mul he).mul (PolyCost.const (6*3^k)))).mono
  intro n
  simp only [Machine.cost,Machine.descLen,htapes,pow_zero,mul_one]
  ring_nf
  omega

private theorem size_nat (n : ℕ) : (n.size : ℝ) ≤ 1 + Real.log n / Real.log 2 := by
  have h : n.size ≤ n.log2+1 := Nat.size_le.mpr (by
    rw [Nat.log2_eq_log_two]; exact Nat.lt_pow_of_log_lt (by decide) (by omega))
  have hlog := Real.log2_le_logb n
  rw [Real.logb] at hlog
  have h' : (n.size : ℝ) ≤ (n.log2 : ℝ)+1 := by exact_mod_cast h
  linarith

/-- At fixed tape count a polynomial state family contributes only a logarithmic entry width.
The degree of the charged machine is bounded by the maximum of clock and state degrees. -/
theorem Machine.costLe_of_time_states {M : ℕ → Machine} {k d : ℕ} (hd : 0 < d)
    (tapes : ∀ n, (M n).tapes = k) (time : PolyCost (fun n => (M n).time) d)
    (states : PolyCost (fun n => (M n).states) d) :
    CostLe (fun n => (M n).cost) (.polynomial d (by exact_mod_cast hd)) := by
  obtain ⟨A,hA⟩ := time
  obtain ⟨B,hB⟩ := states
  let a := A*2^d
  let b := B*2^d
  have liftBound (g : ℕ → ℕ) (C : ℕ) (hc : ∀ n, g n ≤ C*(n+1)^d)
      (n : ℕ) (hn : 1 ≤ n) : g n ≤ C*2^d*n^d := by
    simpa only [mul_pow,mul_assoc] using
      (hc n).trans (Nat.mul_le_mul_left C (Nat.pow_le_pow_left (by omega : n+1 ≤ 2*n) d))
  let K : ℝ := a + 6*b*3^k*(4+4*k+b.size+1+2*d) + 1
  intro ε hε
  have hh := half_pos hε
  have logSmall := (isLittleO_log_rpow_atTop hh).comp_tendsto
    (tendsto_natCast_atTop_atTop (R := ℝ))
  have logBound := logSmall.bound (show 0 < Real.log 2 by positivity)
  have scale := (tendsto_rpow_atTop hh).comp (tendsto_natCast_atTop_atTop (R := ℝ))
  have hd' : (0 : ℚ) < d := by exact_mod_cast hd
  filter_upwards [eventually_ge_atTop (1 : ℕ), logBound, scale.eventually_ge_atTop (max K 1)]
    with n hn hlog hK
  let x : ℝ := (n : ℝ)^(ε/2)
  have hx : 1 ≤ x := (le_max_right K 1).trans hK
  have hK' : K ≤ x := (le_max_left K 1).trans hK
  have hp : 0 < (n : ℝ) := by exact_mod_cast hn
  have hn1 : 1 ≤ (n : ℝ) := by exact_mod_cast hn
  simp only [Function.comp_apply, Real.norm_eq_abs, abs_of_nonneg (Real.log_nonneg hn1),
    abs_of_nonneg (Real.rpow_nonneg hp.le _)] at hlog
  have hnsize : (n.size : ℝ) ≤ 1+x := by
    apply (size_nat n).trans
    apply add_le_add_right
    exact (div_le_iff₀ (by positivity : 0 < Real.log 2)).mpr (by simpa [x,mul_comm] using hlog)
  have hs : (M n).states ≤ b*n^d := liftBound _ B hB n hn
  have ht : (M n).time ≤ a*n^d := liftBound _ A hA n hn
  have hw := (Nat.size_le_size hs).trans (Compose.size_mul_le b (n^d))
  have hw' : ((M n).states.size : ℝ) ≤ b.size + 1 + (d : ℝ)*n.size := by
    exact_mod_cast (show (M n).states.size ≤ b.size+1+d*n.size by have := size_power n d; omega)
  have width : (4+4*(k : ℝ)+(M n).states.size) ≤ (4+4*(k : ℝ)+b.size+1+2*d)*x := by
    have := mul_le_mul_of_nonneg_left hnsize (Nat.cast_nonneg d)
    nlinarith only [hw',this,hx,mul_le_mul_of_nonneg_left hx (show (0 : ℝ) ≤ 4+4*k+b.size+1+d by positivity)]
  have ht' : ((M n).time : ℝ) ≤ (a : ℝ)*n^d := by exact_mod_cast ht
  have hs' : ((M n).states : ℝ) ≤ (b : ℝ)*n^d := by exact_mod_cast hs
  rw [Growth.polynomial_bound hd' _ (by omega)]
  simp only [Machine.cost,descLen_eq,tapes,Nat.cast_add,Nat.cast_mul,Nat.cast_pow,Nat.cast_ofNat,
    Rat.cast_natCast]
  have hdesc := mul_le_mul_of_nonneg_right
    (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hs' (by norm_num : (0:ℝ) ≤ 6))
      (show (0 : ℝ) ≤ 3^k by positivity)) (show 0 ≤ (4+4*(k:ℝ)+(M n).states.size) by positivity)
  have hdesc' := hdesc.trans (mul_le_mul_of_nonneg_left width (by positivity))
  have out : K*((n:ℝ)^d * x) ≤ x*((n:ℝ)^d * x) := mul_le_mul_of_nonneg_right hK' (by positivity)
  have eq : x*((n:ℝ)^d * x) = (n:ℝ)^((d:ℝ)+ε) := by
    rw [Real.rpow_add hp, ← Real.rpow_natCast, show ε = ε/2+ε/2 by ring,Real.rpow_add hp]
    dsimp only [x]; ring
  apply le_trans _ (out.trans_eq eq)
  dsimp only [K]
  nlinarith only [ht',hdesc', mul_le_mul_of_nonneg_left hx (show (0 : ℝ) ≤ a*(n:ℝ)^d by positivity),
    show 0 ≤ (n:ℝ)^d*x by positivity]

end SigabaNeo

namespace SigabaNeo.Machine

/-- At every positive polynomial degree the public header adds no exponent to the
compiled clock or transition-table size, including when the degree is one. -/
theorem costLe_linearHeader_of_time_states {M : ℕ → Machine} {k d : ℕ} (hd : 0 < d)
    (tapes : ∀ n, (M n).tapes = k) (w : List Bool) {s : ℕ → ℕ} (hs : PolyCost s 1)
    (ht : PolyCost (fun n => (M n).time) d) (hq : PolyCost (fun n => (M n).states) d) :
    CostLe (fun n => ((M n).replacePrefix w (s n)).cost)
      (.polynomial d (by exact_mod_cast hd)) := by
  let A n := Prefix.machine w (s n) (M n).time
  have ha : PolyCost (fun n => (A n).time) d := by
    have h := ((PolyCost.const w.length).add (hs.weaken hd)).add ht
    simpa [A,Prefix.machine,ofTM] using h
  have hqA : PolyCost (fun n => (A n).states) d := by
    have h := ((PolyCost.const w.length).add (hs.weaken hd)).add (PolyCost.const 1)
    simpa [A,Prefix.machine,ofTM,Fintype.card_fin,Nat.card_fin] using h
  apply costLe_of_time_states (k := k+3) hd
  · intro n
    change ((A n).andThenLin (M n)).tapes = _
    simp only [tapes_andThenLin, show (A n).tapes = 0 from rfl, Nat.zero_add, tapes n]
  · have h := ((((PolyCost.const 11).mul ha).add (PolyCost.const 10)).add ht).mono
      (fun n => (A n).time_andThenLin_le (M n))
    simpa only [A,replacePrefix,Nat.zero_add,Nat.max_self,Nat.max_zero] using h
  · have hDigits : PolyCost (fun n => (Inline.clockDigits (A n).tapes (A n).time).length) d :=
      ha.size.mono (fun _ => clockDigits_length_le_size ..)
    have h := ((hDigits.add ((PolyCost.const 2).mul hqA)).add hq).add (PolyCost.const 11)
    simpa only [replacePrefix,states_andThenLin,A,Nat.zero_add,Nat.max_self,Nat.max_zero] using h

end SigabaNeo.Machine
