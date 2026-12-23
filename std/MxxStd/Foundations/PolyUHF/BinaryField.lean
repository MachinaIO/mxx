import MxxStd.Foundations.OTP
import Mathlib.FieldTheory.Finite.GaloisField
import Mathlib.FieldTheory.PrimitiveElement

/-!
# Binary field arithmetic for the polynomial hashes

A word lists coefficients in descending order in a power basis of GF(2^n).
Only one basis-dependent word enters the tape program, the coordinates of α^n.
The shift and XOR operations below are executable given that word. Choosing the
basis is part of specifying the nonuniform machine family.
-/

namespace SigabaNeo.Foundations.PolyUHF.Binary

open Polynomial SigabaNeo.Tape OTP

/-- A nonempty field word at every index. At index zero only the empty message is valid. -/
def width (κ : ℕ) : ℕ := max 1 κ

instance width_neZero (κ : ℕ) : NeZero (width κ) := ⟨by unfold width; omega⟩

abbrev F (n : ℕ) := GaloisField 2 n

noncomputable def basis (n : ℕ) : PowerBasis (ZMod 2) (F n) :=
  Field.powerBasisOfFiniteOfSeparable _ _

private def digit (b : Bool) : ZMod 2 := if b then 1 else 0

private noncomputable def coeffs : List Bool → (ZMod 2)[X]
  | [] => 0
  | b :: w => C (digit b) * X ^ w.length + coeffs w

private theorem degree_coeffs (w : List Bool) : (coeffs w).degree < (w.length : WithBot ℕ) := by
  induction w with
  | nil => rw [coeffs, degree_zero]; exact WithBot.bot_lt_coe _
  | cons b w ih =>
    rw [coeffs, List.length_cons]
    have lt : (w.length : WithBot ℕ) < ↑(w.length + 1) := by exact_mod_cast Nat.lt_succ_self _
    exact (degree_add_le _ _).trans_lt
      (max_lt ((degree_C_mul_X_pow_le _ _).trans_lt lt) (ih.trans lt))

private theorem coeffs_injective {u v : List Bool} (h : u.length = v.length)
    (he : coeffs u = coeffs v) : u = v := by
  induction u generalizing v with
  | nil => exact (List.length_eq_zero_iff.mp h.symm).symm
  | cons b u ih =>
    cases v with
    | nil => simp at h
    | cons c v =>
      have hl := Nat.succ.inj h
      rw [coeffs, coeffs, hl] at he
      have hb := congrArg (fun p : (ZMod 2)[X] ↦ p.coeff v.length) he
      have hu := degree_coeffs u
      rw [hl] at hu
      simp only [coeff_add, coeff_C_mul_X_pow, ite_true, coeff_eq_zero_of_degree_lt hu,
        coeff_eq_zero_of_degree_lt (degree_coeffs v), add_zero] at hb
      have : b = c := (show Function.Injective digit from by
        intro x y; cases x <;> cases y <;> decide) hb
      subst c
      rw [ih hl (add_left_cancel he)]

/-- Interpret a most-significant-bit-first word as a polynomial at the basis generator. -/
noncomputable def value (n : ℕ) (w : List Bool) : F n :=
  aeval (basis n).gen (coeffs w)

@[simp] theorem value_nil (n : ℕ) : value n [] = 0 := by simp [value, coeffs]

theorem value_cons (n : ℕ) (b : Bool) (w : List Bool) :
    value n (b :: w) = (if b then (basis n).gen ^ w.length else 0) + value n w := by
  cases b <;> simp [value, coeffs, digit]

theorem value_snoc (n : ℕ) (w : List Bool) (b : Bool) :
    value n (w ++ [b]) = value n w * (basis n).gen + if b then 1 else 0 := by
  induction w with
  | nil => simp [value_cons]
  | cons c w ih =>
    rw [List.cons_append, value_cons, ih, value_cons, List.length_append, List.length_singleton]
    cases c <;> simp [pow_succ, add_mul, add_assoc]

@[simp] theorem value_zero (n k : ℕ) : value n (List.replicate k false) = 0 := by
  induction k <;> simp [List.replicate_succ, value_cons, *]

private theorem coeffs_xor {a b : List Bool} (h : a.length = b.length) :
    coeffs (xorWord a b) = coeffs a + coeffs b := by
  induction a generalizing b with
  | nil => cases b <;> simp_all [coeffs]
  | cons x a ih =>
    cases b with
    | nil => simp at h
    | cons y b =>
      have hl := Nat.succ.inj h
      have hd : digit (xor x y) = digit x + digit y := by cases x <;> cases y <;> decide
      simp only [xorWord_cons, List.headD_cons, List.tail_cons, coeffs, length_xorWord, ih hl,
        hd, map_add, add_mul, hl]
      ac_rfl

theorem value_xor (n : ℕ) {a b : List Bool} (h : a.length = b.length) :
    value n (xorWord a b) = value n a + value n b := by
  simp only [value, coeffs_xor h, map_add]

variable {n : ℕ} [NeZero n]

theorem value_inj {a b : List Bool} (ha : a.length = n) (hb : b.length = n)
    (he : value n a = value n b) : a = b := by
  apply coeffs_injective (ha.trans hb.symm)
  by_contra h
  have hdeg := (basis n).dim_le_degree_of_root (sub_ne_zero.mpr h)
    (by rw [map_sub]; exact sub_eq_zero.mpr he)
  rw [← PowerBasis.finrank, GaloisField.finrank 2 (NeZero.ne n)] at hdeg
  have ha' := degree_coeffs a
  have hb' := degree_coeffs b
  rw [ha] at ha'
  rw [hb] at hb'
  exact (not_lt_of_ge hdeg) ((degree_sub_le _ _).trans_lt (max_lt ha' hb'))

/-- Uniform bit strings give exactly uniform field elements, with no rejection or bias. -/
noncomputable def wordEquiv (n : ℕ) [NeZero n] : (Fin n → Bool) ≃ F n := by
  letI := Fintype.ofFinite (F n)
  refine Equiv.ofBijective (fun r ↦ value n (List.ofFn r))
    ((Fintype.bijective_iff_injective_and_card _).mpr ⟨?_, ?_⟩)
  · intro a b h
    exact List.ofFn_injective (value_inj (by simp) (by simp) h)
  · rw [Fintype.card_fun, Fintype.card_fin, Fintype.card_bool, Fintype.card_eq_nat_card,
      GaloisField.card 2 n (NeZero.ne _)]

theorem wordEquiv_apply (r : Fin n → Bool) : wordEquiv n r = value n (List.ofFn r) := rfl

noncomputable def encode (n : ℕ) [NeZero n] (x : F n) : List Bool :=
  List.ofFn ((wordEquiv n).symm x)

@[simp] theorem length_encode (x : F n) : (encode n x).length = n := List.length_ofFn

@[simp] theorem value_encode (x : F n) : value n (encode n x) = x :=
  (wordEquiv n).apply_symm_apply _

theorem encode_value {w : List Bool} (hw : w.length = n) : encode n (value n w) = w :=
  value_inj (length_encode _) hw (value_encode _)

noncomputable def feedback (n : ℕ) [NeZero n] : List Bool :=
  encode n ((basis n).gen ^ n)

@[simp] theorem length_feedback (n : ℕ) [NeZero n] : (feedback n).length = n :=
  length_encode _

/-- Multiply by α. A leading one contributes the feedback word after the shift. -/
def shift (mask t : List Bool) : List Bool :=
  let u := (t ++ [false]).tail
  if hd t then xorWord u mask else u

@[simp] theorem length_shift (mask t : List Bool) : (shift mask t).length = t.length := by
  unfold shift
  split <;> simp

theorem value_shift {t : List Bool} (ht : t.length = n) :
    value n (shift (feedback n) t) = value n t * (basis n).gen := by
  cases t with
  | nil => exact False.elim ((NeZero.ne n) ht.symm)
  | cons b w =>
    rw [List.length_cons] at ht
    cases b
    · simp [shift, value_cons, value_snoc]
    · simp only [shift, hd_cons, ite_true, List.cons_append, List.tail_cons]
      rw [value_xor n (by simp [ht]), value_snoc, feedback, value_encode, value_cons]
      simp only [ite_true, Bool.false_eq_true, ite_false, zero_add, add_mul, ← pow_succ, ht, add_comm]

/-- One digit of multiplication by the word being scanned. -/
def digitStep (mask a t : List Bool) (b : Bool) : List Bool :=
  if b then xorWord (shift mask t) a else shift mask t

@[simp] theorem length_digitStep (mask a t : List Bool) (b : Bool) :
    (digitStep mask a t b).length = t.length := by
  cases b <;> simp [digitStep]

theorem value_digitStep {a t : List Bool} (ha : a.length = n) (ht : t.length = n) (b : Bool) :
    value n (digitStep (feedback n) a t b) =
      value n t * (basis n).gen + if b then value n a else 0 := by
  cases b
  · simp [digitStep, value_shift ht]
  · simp only [digitStep, ite_true]
    rw [value_xor n (by simp [ha, ht]), value_shift ht]

theorem length_scan (mask a t bs : List Bool) :
    (bs.foldl (digitStep mask a) t).length = t.length := by
  induction bs generalizing t with
  | nil => rfl
  | cons b bs ih => rw [List.foldl_cons, ih, length_digitStep]

theorem value_scan {a t : List Bool} (ha : a.length = n) (ht : t.length = n) (bs : List Bool) :
    value n (bs.foldl (digitStep (feedback n) a) t) =
      value n t * (basis n).gen ^ bs.length + value n a * value n bs := by
  induction bs generalizing t with
  | nil => simp
  | cons b bs ih =>
    rw [List.foldl_cons, ih (by simp [ht]), value_digitStep ha ht, value_cons, List.length_cons]
    cases b <;> simp only [ite_true, Bool.false_eq_true, ite_false, pow_succ] <;> ring

/-- Schoolbook multiplication over the binary extension field, with a fixed-width result. -/
def mulWord (mask a x : List Bool) : List Bool :=
  x.foldl (digitStep mask a) (List.replicate mask.length false)

@[simp] theorem length_mulWord (mask a x : List Bool) : (mulWord mask a x).length = mask.length := by
  rw [mulWord, length_scan, List.length_replicate]

theorem value_mulWord {a : List Bool} (ha : a.length = n) (x : List Bool) :
    value n (mulWord (feedback n) a x) = value n a * value n x := by
  rw [mulWord, value_scan ha (by simp), value_zero, zero_mul, zero_add]

end SigabaNeo.Foundations.PolyUHF.Binary
