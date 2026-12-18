import LHScaledPublic
import LHHashSigns

/-!
# Linear encoding operations used by the actual label-hash graph

Keep one common mask and gadget matrix while adding payloads or applying a
certified small scalar. Error bounds are propagated over integer polynomials.
-/

set_option autoImplicit false
namespace LHProof
open Mxx.Primitives MxxRuntime MxxExponentLut

/-- Multiplying every key and row by a bounded scalar multiplies the error bound. -/
theorem hash_rel_scale {q n m : Nat} {sm β : ErrorPoly n} {K B : Nat}
    {A : Fin 2 → Fin 2 → ExactMatrix q n 1 m} {T c : Fin 2 → ExactMatrix q n 1 m}
    (hβ : SmulGain β K) (h : Rel sm A T c B) :
    Rel sm (fun a j ↦ reducePoly q n β • A a j)
      (fun j ↦ reducePoly q n β • T j)
      (fun j ↦ reducePoly q n β • c j) (K * B) := by
  obtain ⟨e, he, hc⟩ := h
  refine ⟨fun j ↦ β • e j, fun j ↦ hβ (he j), fun j ↦ ?_⟩
  funext r column
  simp only [hc j, Matrix.smul_apply, Matrix.add_apply, Matrix.sub_apply,
    smul_eq_mul, reduceMatrix, map_mul]
  ring

/-- Scaling a message relation preserves its common unit-pair target form. -/
theorem hash_rel_scale_message {q n m : Nat} {sm μ β : ErrorPoly n} {K B : Nat}
    {A : Fin 2 → Fin 2 → ExactMatrix q n 1 m} {c : Fin 2 → ExactMatrix q n 1 m}
    {G : ExactMatrix q n 1 m} (hβ : SmulGain β K)
    (h : Rel sm A (fun j ↦ reducePoly q n (μ * unitPair sm j) • G) c B) :
    Rel sm (fun a j ↦ reducePoly q n β • A a j)
      (fun j ↦ reducePoly q n ((β * μ) * unitPair sm j) • G)
      (fun j ↦ reducePoly q n β • c j) (K * B) := by
  apply (hash_rel_scale hβ h).target_eq
  funext j r column
  simp only [Matrix.smul_apply, smul_eq_mul, map_mul]
  ring

/-- Addition combines message payloads and adds the two integer error bounds. -/
theorem hash_rel_add_message {q n m : Nat} {sm μ ν : ErrorPoly n} {B C : Nat}
    {A A' : Fin 2 → Fin 2 → ExactMatrix q n 1 m}
    {c c' : Fin 2 → ExactMatrix q n 1 m} {G : ExactMatrix q n 1 m}
    (h : Rel sm A (fun j ↦ reducePoly q n (μ * unitPair sm j) • G) c B)
    (h' : Rel sm A' (fun j ↦ reducePoly q n (ν * unitPair sm j) • G) c' C) :
    Rel sm (A + A') (fun j ↦ reducePoly q n ((μ + ν) * unitPair sm j) • G)
      (c + c') (B + C) := by
  apply (h.add h').target_eq
  funext j r column
  simp only [Pi.add_apply, Matrix.add_apply, Matrix.smul_apply, smul_eq_mul,
    map_mul, map_add]
  ring
/-- A signed monomial shift preserves the error bound of a message encoding. -/
theorem hash_rel_shift_message {q m : Nat} {sm μ : ErrorPoly 8} {B : Nat}
    {A : Fin 2 → Fin 2 → ExactMatrix q 8 1 m} {c : Fin 2 → ExactMatrix q 8 1 m}
    {G : ExactMatrix q 8 1 m} (shift : Int)
    (h : Rel sm A (fun j ↦ reducePoly q 8 (μ * unitPair sm j) • G) c B) :
    Rel sm (fun a j ↦ multiplyMonomial (A a j) shift)
      (fun j ↦ reducePoly q 8 (Xe (shift % 16).toNat * μ * unitPair sm j) • G)
      (fun j ↦ multiplyMonomial (c j) shift) B := by
  have h' := hash_rel_scale_message (smulGain_root_pow (n := 8) (by decide)
    (shift % 16).toNat) h
  simp only [one_mul] at h'
  convert h' using 1
  · funext a j r col
    simp only [multiplyMonomial, Matrix.smul_apply, smul_eq_mul, reducePoly_Xe]
    change _ * _ = _ * _
    ring
  · funext j r col
    simp only [multiplyMonomial, Matrix.smul_apply, smul_eq_mul, reducePoly_Xe]
    change _ * _ = _ * _
    ring

/-- Negating keys and rows negates a message and preserves its error bound. -/
theorem hash_rel_neg_message {q n m : Nat} {sm μ : ErrorPoly n} {B : Nat}
    {A : Fin 2 → Fin 2 → ExactMatrix q n 1 m} {c : Fin 2 → ExactMatrix q n 1 m}
    {G : ExactMatrix q n 1 m}
    (h : Rel sm A (fun j ↦ reducePoly q n (μ * unitPair sm j) • G) c B) :
    Rel sm (-A) (fun j ↦ reducePoly q n ((-μ) * unitPair sm j) • G) (-c) B := by
  have h' := hash_rel_scale_message (hash_sign_gain (Or.inr rfl :
    (-1 : ErrorPoly n) = 1 ∨ (-1 : ErrorPoly n) = -1)) h
  simpa only [map_neg, map_one, neg_one_mul, neg_smul, one_smul, one_mul] using h'

/-- A selector returns the value at its uniquely determined finite index. -/
theorem hash_select_at {α : Type} {choices : List α} {index : Int} {value : α}
    (h : select index choices value) (i : Fin choices.length)
    (hi : (i.val : Int) = index) : value = choices.get i := by
  obtain ⟨j, hj, ho⟩ := h
  have hji : j = i := Fin.ext (by omega)
  subst j
  exact ho

/-- A dynamic family read returns the member at any matching finite position. -/
theorem hash_family_at {α : Type} {count : Nat} {f : Fin count → α} {index : Int} {value : α}
    (h : familyGetDynamic f index value) (i : Fin count)
    (hi : (i.val : Int) = index) : value = f i := by
  obtain ⟨j, hj, ho⟩ := h
  have hji : j = i := Fin.ext (by omega)
  subst j
  exact ho

/-- Signed monomials of degree eight are also signs before coefficient reduction. -/
theorem hash_error_sign_monomial (x : Int) :
    (Xe ((8 * x) % 16).toNat : ErrorPoly 8) = 1 ∨
      (Xe ((8 * x) % 16).toNat : ErrorPoly 8) = -1 := by
  have h : (8 * x) % 16 = 0 ∨ (8 * x) % 16 = 8 := by omega
  rcases h with h | h <;> rw [h]
  · simp [Xe]
  · right
    norm_num [Xe, Negacyclic.root_pow_n, Int.toNat]

/-- Simultaneous key, row and payload selection preserves one common encoding bound. -/
theorem hash_rel_select {q n m count : Nat} {sm : ErrorPoly n} {B : Nat}
    {G : ExactMatrix q n 1 m} {index : Int}
    (msg : Fin count → ErrorPoly n)
    (keys : Fin count → Fin 2 → Fin 2 → ExactMatrix q n 1 m)
    (rows : Fin count → Fin 2 → ExactMatrix q n 1 m)
    (hrel : ∀ i, Rel sm (keys i)
      (fun j ↦ reducePoly q n (msg i * unitPair sm j) • G) (rows i) B)
    {A : Fin 2 → Fin 2 → ExactMatrix q n 1 m}
    {c : Fin 2 → ExactMatrix q n 1 m} {payload : ExactMatrix q n 1 1}
    (hk : ∀ a j, select index (List.ofFn (fun i ↦ keys i a j)) (A a j))
    (hc : ∀ j, select index (List.ofFn (fun i ↦ rows i j)) (c j))
    (hp : select index (List.ofFn (fun i ↦
      (fun _ _ ↦ reducePoly q n (msg i) : ExactMatrix q n 1 1))) payload) :
    ∃ i : Fin count, Rel sm A
      (fun j ↦ reducePoly q n (msg i * unitPair sm j) • G) c B ∧
      payload = fun _ _ ↦ reducePoly q n (msg i) := by
  obtain ⟨p, hi, hpayload⟩ := hp
  let i : Fin count := ⟨p.val, by simpa using p.isLt⟩
  have hA : A = keys i := by
    funext a j
    have h := hash_select_at (hk a j)
      (⟨i.val, by simpa using i.isLt⟩ : Fin (List.ofFn (fun k ↦ keys k a j)).length) hi
    simpa using h
  have hrow : c = rows i := by
    funext j
    have h := hash_select_at (hc j)
      (⟨i.val, by simpa using i.isLt⟩ : Fin (List.ofFn (fun k ↦ rows k j)).length) hi
    simpa using h
  refine ⟨i, ?_, ?_⟩
  · rw [hA, hrow]
    exact hrel i
  · simpa using hpayload


end LHProof
