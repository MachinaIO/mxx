import LHHashPacking

/-!
# Signed parity and chi arithmetic for the clear label hash

Parity chains multiply normalized state signs. The exported chi expansion shares
its first parity across all four summands: `a - ba + ca + cba`. It returns a signed
two, including when the entire expansion carries the previous packing payload.
-/

set_option autoImplicit false
namespace LHProof
open Mxx.Primitives MxxRuntime MxxExponentLut

/-- Products of two signs remain signs over any commutative ring. -/
theorem hash_sign_mul {R : Type*} [CommRing R] {a b : R}
    (ha : a = 1 ∨ a = -1) (hb : b = 1 ∨ b = -1) :
    a * b = 1 ∨ a * b = -1 := by
  rcases ha with rfl | rfl <;> rcases hb with rfl | rfl <;> simp

/-- A runtime selector is deterministic even across separate witnesses. -/
theorem hash_select_unique {A : Type} {index : Int} {choices : List A} {a b : A}
    (ha : select index choices a) (hb : select index choices b) : a = b := by
  obtain ⟨i, hi, ho⟩ := ha
  obtain ⟨j, hj, hp⟩ := hb
  have hij : i = j := Fin.ext (by omega)
  subst j
  exact ho.trans hp.symm

/-- A parity chain of any finite length remains a sign. -/
theorem hash_sign_prod {R : Type*} [CommRing R] (xs : List R)
    (hs : ∀ x ∈ xs, x = 1 ∨ x = -1) : xs.prod = 1 ∨ xs.prod = -1 := by
  induction xs with
  | nil => simp
  | cons x xs ih =>
    exact hash_sign_mul (hs x (by simp))
      (ih (fun y hy ↦ hs y (by simp only [List.mem_cons]; exact Or.inr hy)))

/-- The actual shared-parity chi expansion is a signed two times the prior payload. -/
theorem hash_chi_shared {R : Type*} [CommRing R] (a b c p : R)
    (ha : a = 1 ∨ a = -1) (hb : b = 1 ∨ b = -1) (hc : c = 1 ∨ c = -1) :
    ∃ bit : Bool, (a - b * a + c * a + c * b * a) * p =
      (if bit then -2 else 2) * p := by
  have h : a - b * a + c * a + c * b * a = 2 ∨
      a - b * a + c * a + c * b * a = -2 := by
    rcases ha with rfl | rfl <;> rcases hb with rfl | rfl <;>
      rcases hc with rfl | rfl <;> norm_num
  rcases h with h | h
  · exact ⟨false, by simp only [Bool.false_eq_true, reduceIte, h]⟩
  · exact ⟨true, by simp only [reduceIte, h]⟩

/-- Every multiple-of-eight monomial is a sign in the degree-eight ring. -/
theorem hash_sign_monomial {q : Nat} (x : Int) :
    (X q : ExactPoly q 8) ^ ((8 * x) % 16).toNat = 1 ∨
      (X q : ExactPoly q 8) ^ ((8 * x) % 16).toNat = -1 := by
  have h : (8 * x) % 16 = 0 ∨ (8 * x) % 16 = 8 := by omega
  rcases h with h | h <;> rw [h]
  · simp
  · right
    norm_num [X, Negacyclic.root_pow_n, Int.toNat]

/-- Multiplying a state sign by any round-sign monomial preserves it. -/
theorem hash_sign_shift {q : Nat} {a : ExactPoly q 8}
    (ha : a = 1 ∨ a = -1) (x : Int) :
    a * (X q : ExactPoly q 8) ^ ((8 * x) % 16).toNat = 1 ∨
      a * (X q : ExactPoly q 8) ^ ((8 * x) % 16).toNat = -1 :=
  hash_sign_mul ha (hash_sign_monomial x)

/-- A normalized state sign multiplies integer errors with gain one. -/
theorem hash_sign_gain {n : Nat} {a : ErrorPoly n} (ha : a = 1 ∨ a = -1) :
    SmulGain a 1 := by
  intro rows columns e bound he
  rcases ha with rfl | rfl
  · simpa using he
  · simpa using coeffBound_neg he

/-- A round constant's bit can only preserve or flip a signed chi value. -/
theorem hash_round_constant {q : Nat} (p : ExactPoly q 8) (bit : Bool) (round : Int) :
    ∃ result : Bool,
      ((if bit then -2 else 2) * p) *
        (X q : ExactPoly q 8) ^ ((8 * (round % 2)) % 16).toNat =
      (if result then -2 else 2) * p := by
  have hr : round % 2 = 0 ∨ round % 2 = 1 := by omega
  rcases hr with hr | hr <;> rw [hr]
  · refine ⟨bit, ?_⟩
    norm_num
  · cases bit
    · refine ⟨true, ?_⟩
      norm_num [X, Negacyclic.root_pow_n, Int.toNat]
    · refine ⟨false, ?_⟩
      norm_num [X, Negacyclic.root_pow_n, Int.toNat]

end LHProof
