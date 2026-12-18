import LHSite

/-!
# The sparse-LWR PRF on encodings

The PRF of a sampler or decoder smudge (`program_gadgets::prf`) multiplies its accumulator, an
encoding of `X^e (t, 1) G`, by one public monomial per PBC bucket: every slot of a bucket
multiplies the accumulator publicly by its public data `X^a` and privately by its selector
ciphertext, an encryption of the selector bit `sel` under `(t, 1)`, and the bucket sums its slots.
The selectors of a bucket are one-hot (the requirement checked by the claim), so the bucket's sum
encodes `X^(e + a)` for the selected slot's `a`. The PRF value is the exponent; its readout LUT
only needs the monomial.
-/

namespace LHProof

open Mxx.Primitives MxxRuntime MxxExponentLut
open scoped BigOperators

variable {q n m : Nat}

/-- **A PBC bucket.** Slot `i` encodes `sel_i X^(a_i) (t, 1) G`; with one-hot selectors the slots
sum to an encoding of `X^(a_k) (t, 1) G` for the selected slot `k`. -/
theorem rel_bucket {W : Nat} {sm tp : ErrorPoly n} {G : ExactMatrix q n 1 m}
    {K : Fin W → Fin 2 → Fin 2 → ExactMatrix q n 1 m} {R : Fin W → Fin 2 → ExactMatrix q n 1 m}
    {B : Nat} (sel : Fin W → Int) (a : Fin W → ErrorPoly n)
    (h : ∀ i, Rel sm (K i) (fun j ↦ reducePoly q n ((sel i : ErrorPoly n) * a i * unitPair tp j) • G)
      (R i) B)
    {k : Fin W} (hk : sel k = 1) (hother : ∀ i, i ≠ k → sel i = 0) :
    Rel sm (∑ i, K i) (fun j ↦ reducePoly q n (a k * unitPair tp j) • G) (∑ i, R i) (W * B) := by
  have hs := Rel.sum (s := Finset.univ) (fun i _ ↦ h i)
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, smul_eq_mul] at hs
  refine Rel.target_eq hs (funext fun j ↦ ?_)
  rw [Finset.sum_apply, Finset.sum_eq_single k]
  · rw [hk, Int.cast_one, one_mul]
  · intro i _ hi
    rw [hother i hi, Int.cast_zero, zero_mul, zero_mul, map_zero, zero_smul]
  · intro h
    exact absurd (Finset.mem_univ k) h

end LHProof
