import MxxStd.Machines.Compose.ReplacePrefix

namespace SigabaNeo.Machine
open SigabaNeo.Compose

/-- With fixed tape counts the state-table costs of sequential composition add up to
a constant factor. Clock-digit states are charged to the first machine's existing cost. -/
theorem cost_andThenLin_fixedTapes (A B : Machine) :
    (A.andThenLin B).cost ≤
      (100000 * 3^(A.tapes+B.tapes+3) * (A.tapes+B.tapes+5)) * (A.cost + B.cost) := by
  let h := (Inline.clockDigits A.tapes A.time).length
  let v := A.states+h
  let m := max v B.states
  let k := A.tapes+B.tapes+3
  have hm : 1 ≤ m := B.one_le_states.trans (le_max_right ..)
  have hv : v ≤ m := le_max_left ..
  have hs : (A.andThenLin B).states ≤ 15*m := by
    rw [states_andThenLin]
    change h + 2*A.states + B.states + 11 ≤ 15*m
    have : B.states ≤ m := le_max_right ..
    dsimp only [v] at hv
    omega
  have hz : Nat.size (A.andThenLin B).states ≤ 4 + Nat.size m :=
    (Nat.size_le_size hs).trans (Compose.size_mul_le 15 m)
  have hc := A.digit_core
  change 3^A.tapes * v * (A.tapes+1+Nat.size A.states+h) ≤ 60*A.cost at hc
  have hvsize : Nat.size v ≤ Nat.size A.states + h + 1 :=
    (size_add_le' A.states h).trans (by have := size_le_self' h; omega)
  have hcore : v * (1 + Nat.size v) ≤ 120*A.cost := by
    have h₁ : v ≤ 3^A.tapes * v := Nat.le_mul_of_pos_left _ (by positivity)
    have h₂ : v * (1 + Nat.size v) ≤ 3^A.tapes*v * (2*(A.tapes+1+Nat.size A.states+h)) :=
      Nat.mul_le_mul h₁ (by omega)
    nlinarith only [h₂,hc]
  have hB : B.states * (1+Nat.size B.states) ≤ B.cost := by
    apply le_trans _ B.descLen_le_cost
    rw [descLen_eq]
    apply Nat.mul_le_mul _ (by omega)
    have : 1 ≤ 3^B.tapes := Nat.succ_le_of_lt (pow_pos (by decide) _)
    nlinarith
  have hmm : m*(1+Nat.size m) ≤ 120*(A.cost+B.cost) := by
    rcases le_total v B.states with h | h
    · simp only [m,max_eq_right h]; omega
    · simp only [m,max_eq_left h]; omega
  have hdesc : (A.andThenLin B).descLen ≤
      90*3^k*(8+4*k)*(m*(1+Nat.size m)) := by
    rw [descLen_eq,tapes_andThenLin]
    change 6 * _ * 3^k * (4+4*k+_) ≤ _
    calc _ ≤ 6*(15*m)*3^k*((8+4*k)*(1+Nat.size m)) := by
                  gcongr
                  nlinarith only [hz,Nat.zero_le (k*Nat.size m)]
         _ = _ := by ring
  have htime := A.time_andThenLin_le B
  have htime' : (A.andThenLin B).time ≤ 21*(A.cost+B.cost) := by
    have := A.time_le_cost; have := B.time_le_cost; have := A.one_le_cost; omega
  unfold cost at ⊢
  change _ ≤ 100000*3^k*(A.tapes+B.tapes+5)*(A.cost+B.cost)
  have hd := hdesc.trans (Nat.mul_le_mul_left _ hmm)
  have hp : 1 ≤ 3^k := Nat.succ_le_of_lt (pow_pos (by decide) _)
  have scale : 21 + 90*3^k*(8+4*k)*120 ≤ 100000*3^k*(A.tapes+B.tapes+5) := by
    dsimp only [k] at *
    generalize (3^(A.tapes+B.tapes+3)) = g at *
    nlinarith only [hp,Nat.zero_le (g*A.tapes),Nat.zero_le (g*B.tapes)]
  nlinarith only [htime',hd,Nat.mul_le_mul_right (A.cost+B.cost) scale]

end SigabaNeo.Machine

namespace SigabaNeo.Machine

/-- The caller is charged for the entire callee clock and the callee's transition table. -/
theorem cost_le_andThenLin_right (A B : Machine) : B.cost ≤ (A.andThenLin B).cost := by
  have hs : B.states ≤ (A.andThenLin B).states := by rw [states_andThenLin]; omega
  have hk : B.tapes ≤ (A.andThenLin B).tapes := by rw [tapes_andThenLin]; omega
  unfold cost
  apply Nat.add_le_add
  · rw [time_andThenLin]; omega
  · rw [descLen_eq,descLen_eq]
    gcongr
    exact Nat.size_le_size hs

/-- Splitting off the existing callee time leaves the preprocessing table and header sizes. -/
theorem cost_replacePrefix_fixedTapes (M : Machine) (w : List Bool) (s : ℕ) :
    (M.replacePrefix w s).cost ≤
      (100000 * 3^(M.tapes+3) * (M.tapes+5)) *
      ((w.length + s + 1) * (10 + 6 * (4 + Nat.size (w.length+s+1))) + 2*M.cost) := by
  have h := cost_andThenLin_fixedTapes (Prefix.machine w s M.time) M
  simp only [show (Prefix.machine w s M.time).tapes = 0 from rfl, Nat.zero_add] at h
  apply h.trans (Nat.mul_le_mul_left _ ?_)
  rw [Prefix.cost]
  simp only [entryBits,Nat.mul_zero,Nat.zero_add,Nat.add_zero,Nat.size_zero]
  have := M.time_le_cost
  nlinarith

end SigabaNeo.Machine
