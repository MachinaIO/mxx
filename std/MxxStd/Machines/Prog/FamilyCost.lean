import CslibFrontier.Foundations.Data.Nat.PolynomialBound.Closure
import SigabaNeo.Trusted.Growth
import MxxStd.Machines.Compose.ReplacePrefix
import MxxStd.Machines.Prog.LoadB
import MxxStd.Machines.Prog.FrameSize

/-! Polynomial certificates for parameterized machine programs. Both bounded and ordinary
loaders account for the size of the program's transition table as well as its clock. -/

namespace SigabaNeo

/-- An explicit majorant at every index. The type retains the degree for use in a submission. -/
def PolyCost (f : ℕ → ℕ) (degree : ℕ) : Prop :=
  ∃ C : ℕ, ∀ n, f n ≤ C * (n+1)^degree

namespace PolyCost

variable {f g : ℕ → ℕ} {a b : ℕ}

theorem const (v : ℕ) : PolyCost (fun _ => v) 0 := ⟨v, by simp⟩

theorem index : PolyCost id 1 := ⟨1, by simp⟩

theorem succIndex (h : PolyCost f a) : PolyCost (fun t => f (t+1)) a := by
  obtain ⟨C,hC⟩ := h
  exact ⟨C*2^a, fun t => (hC (t+1)).trans (by rw [Nat.mul_assoc, ←mul_pow]; gcongr; omega)⟩

theorem mono (h : PolyCost g a) (hle : ∀ n, f n ≤ g n) : PolyCost f a :=
  h.imp fun _ hc n => (hle n).trans (hc n)

theorem weaken (h : PolyCost f a) (hab : a ≤ b) : PolyCost f b :=
  h.imp fun C hc n => (hc n).trans (Nat.mul_le_mul_left C (Nat.pow_le_pow_right (by omega) hab))

theorem add (hf : PolyCost f a) (hg : PolyCost g b) : PolyCost (fun n => f n + g n) (max a b) := by
  obtain ⟨C,hC⟩ := hf.weaken (Nat.le_max_left a b)
  obtain ⟨D,hD⟩ := hg.weaken (Nat.le_max_right a b)
  exact ⟨C+D, fun n => by rw [Nat.add_mul]; exact Nat.add_le_add (hC n) (hD n)⟩

theorem mul (hf : PolyCost f a) (hg : PolyCost g b) : PolyCost (fun n => f n * g n) (a+b) := by
  obtain ⟨C,hC⟩ := hf
  obtain ⟨D,hD⟩ := hg
  exact ⟨C*D, fun n => (Nat.mul_le_mul (hC n) (hD n)).trans_eq (by rw [pow_add]; ring)⟩

theorem size (hf : PolyCost f a) : PolyCost (fun n => Nat.size (f n)) a :=
  hf.mono fun _ => Nat.size_le.mpr Nat.lt_two_pow_self

theorem pow (hf : PolyCost f a) (e : ℕ) : PolyCost (fun n => (f n)^e) (a*e) := by
  obtain ⟨C,hC⟩ := hf
  exact ⟨C^e, fun n => (Nat.pow_le_pow_left (hC n) e).trans_eq (by rw [mul_pow, pow_mul])⟩

theorem max (hf : PolyCost f a) (hg : PolyCost g b) :
    PolyCost (fun n => Max.max (f n) (g n)) (Max.max a b) :=
  (hf.add hg).mono fun n => by omega

theorem sub (hf : PolyCost f a) (g : ℕ → ℕ) : PolyCost (fun n => f n - g n) a :=
  hf.mono fun _ => Nat.sub_le ..

theorem div (hf : PolyCost f a) (g : ℕ → ℕ) : PolyCost (fun n => f n / g n) a :=
  hf.mono fun _ => Nat.div_le_self ..

theorem log2 (hf : PolyCost f a) : PolyCost (fun n => (f n).log2) a :=
  hf.mono fun _ => Nat.log2_le_self _

theorem costLe (hf : PolyCost f a) (ha : 0 < a) :
    CostLe f (.polynomial a (by exact_mod_cast ha)) := by
  obtain ⟨C,hC⟩ := hf
  apply CostLe.of_polynomial _ _ ((C : ℝ) * 2^a)
  filter_upwards [Filter.eventually_ge_atTop 1] with n hn
  have h : f n ≤ C * (2*n)^a :=
    (hC n).trans (Nat.mul_le_mul_left C (Nat.pow_le_pow_left (by omega) _))
  simpa [mul_pow, mul_assoc] using (show (f n : ℝ) ≤ C * (2*n : ℝ)^a by exact_mod_cast h)

/-- Infer polynomial degrees of arithmetic expressions after unfolding the cost formulas.
An input family bound in the local context acts as a leaf of the calculation. -/
syntax "poly_cost" : tactic
macro_rules
  | `(tactic| poly_cost) =>
  `(tactic| first
    | assumption
    | exact PolyCost.index
    | exact PolyCost.const _
    | apply PolyCost.add <;> poly_cost
    | apply PolyCost.mul <;> poly_cost
    | apply PolyCost.pow <;> poly_cost
    | apply PolyCost.max <;> poly_cost
    | apply PolyCost.sub <;> poly_cost
    | apply PolyCost.div <;> poly_cost
    | apply PolyCost.log2 <;> poly_cost
    | apply PolyCost.size <;> poly_cost)

end PolyCost

/-- A comparable upper bound when a polynomial-time proof hides the degree.
More precise degree certificates can use `PolyCost.costLe`. -/
def Growth.quasiPolynomial : Growth := ⟨1, 0, 2, by decide, Or.inr ⟨rfl, by decide⟩⟩

theorem costLe_quasiPolynomial {f : ℕ → ℕ} (h : Cslib.PolynomiallyBounded f) :
    CostLe f Growth.quasiPolynomial := by
  obtain ⟨C,d,hd⟩ := Cslib.polynomiallyBounded_iff_le.mp h
  have bounded : PolyCost f d := ⟨C,hd⟩
  have hp := (bounded.weaken (Nat.le_succ d)).costLe (Nat.succ_pos _)
  have lt : Growth.polynomial (d+1 : ℕ) (by positivity) < Growth.quasiPolynomial := by
    change Prod.Lex _ _ (0,(toLex (1, ((d+1:ℕ):ℚ)))) (0,(toLex (2, (1:ℚ))))
    exact Prod.Lex.right _ (Prod.Lex.left _ _ (by decide))
  intro ε hε
  filter_upwards [hp.eventually_bound_of_lt lt, Growth.quasiPolynomial.scale_pos] with n hf hn
  exact hf.trans (Real.rpow_le_rpow_of_exponent_le (by norm_num) (by
    nlinarith))

namespace Machine

/-- Fixed tape count makes the canonical transition table polynomial in the state count.
The logarithmic entry width is bounded by a second copy of the state bound. -/
theorem polyCost {M : ℕ → Machine} {k a b : ℕ} (htapes : ∀ n, (M n).tapes = k)
    (ht : PolyCost (fun n => (M n).time) a) (hs : PolyCost (fun n => (M n).states) b) :
    PolyCost (fun n => (M n).cost) (max a (b+b)) := by
  let E := 4+4*k
  have he : PolyCost (fun n => Machine.entryBits k (M n).states 0) b := by
    simpa [Machine.entryBits, E] using (PolyCost.const E).add hs.size
  have hd := ((hs.mul he).mul (PolyCost.const (6*3^k)))
  apply (ht.add hd).mono
  intro n
  simp only [cost, descLen, htapes, pow_zero, mul_one]
  ring_nf
  omega

/-- A header replacement charges its bounded scan and the clock of its callee. -/
theorem polyCost_replacePrefix {M : ℕ → Machine} {w : ℕ → List Bool} {skip : ℕ → ℕ}
    {a b d : ℕ} (hm : PolyCost (fun n => (M n).cost) a)
    (hw : PolyCost (fun n => (w n).length) b) (hs : PolyCost skip d) :
    PolyCost (fun n => ((M n).replacePrefix (w n) (skip n)).cost)
      (max (max (max b d) a) (max b d + max b d) + a) := by
  let P (n : ℕ) := Prefix.machine (w n) (skip n) (M n).time
  have ht : PolyCost (fun n => (M n).time) a := hm.mono (fun _ => Nat.le_add_right ..)
  have states : PolyCost (fun n => (P n).states) (max b d) := by
    have h := (hw.add hs).add (PolyCost.const 1)
    simpa only [P, Prefix.machine, ofTM, Fintype.card_fin, Nat.card_fin, Nat.max_zero] using h
  have prep := Machine.polyCost (M := P) (k := 0) (fun _ => rfl) ((hw.add hs).add ht) states
  have h := (((PolyCost.const 500000).mul prep).mul hm).mono (fun n => cost_replacePrefix_le (M n) (w n) (skip n))
  simpa only [Nat.zero_add] using h

end Machine

namespace Tape.XProg

variable {k : ℕ} (p : ℕ → XProg k) (i o : Fin k) (input : ℕ → ℕ)

theorem polyCost_toMachineT {a b : ℕ}
    (ht : PolyCost (fun n => totalTimeT (p n) i o (input n)) a)
    (hs : PolyCost (fun n => (p n).size) b) :
    PolyCost (fun n => ((p n).toMachineT i o (input n)).cost) (max a (b+b)) := by
  apply Machine.polyCost (k := k) (fun _ => rfl) ht
  simpa only [states_toMachineT, card_state, Nat.max_zero] using hs.add (PolyCost.const 4)

theorem polyCost_toMachineB {a b d : ℕ}
    (ht : PolyCost (fun n => totalTimeB (p n) i o (input n)) a)
    (hs : PolyCost (fun n => (p n).size) b) (hi : PolyCost input d) :
    PolyCost (fun n => ((p n).toMachineB i o (input n)).cost) (max a (max b d + max b d)) := by
  apply Machine.polyCost (k := k) (fun _ => rfl) ht
  simpa only [states_toMachineB, card_state, Nat.max_zero] using
    (hs.add (hi.add (PolyCost.const 3))).add (PolyCost.const 2)

end Tape.XProg
end SigabaNeo
