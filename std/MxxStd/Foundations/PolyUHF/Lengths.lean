import MxxStd.Foundations.PolyUHF.Hash
import MxxStd.Machines.Prog.FamilyCost
import Mathlib.Data.Nat.Size
import Mathlib.Data.Rat.Lemmas

/-!
# Length of a polynomial hash call

The primitive passes all admissible lengths in unary. The encoded set alone has
`(κ + 1) * (κ * n + 1)` bits at width `n`. We count the reduced fraction in the
same parameter word using the binary sizes of its numerator and denominator.
-/

namespace SigabaNeo.Foundations.PolyUHF.Binary

open SigabaNeo.Tape

private theorem unaryTuple_length (xs : List ℕ) :
    (encodeTuple (xs.map unary)).length = (xs.map (fun j ↦ 2 * j + 1)).sum := by
  induction xs with
  | nil => simp [Prog.encodeTuple_nil]
  | cons x xs ih =>
    simp only [List.map_cons, Prog.encodeTuple_cons, List.length_append, Prog.length_frame,
      unary, List.length_replicate, List.sum_cons] at ih ⊢
    rw [ih]

private theorem sum_blocks (n ℓ : ℕ) :
    ∑ i ∈ Finset.range (ℓ + 1), (2 * (i * n) + 1) = (ℓ + 1) * (ℓ * n + 1) := by
  induction ℓ with
  | zero => simp
  | succ ℓ ih => rw [Finset.sum_range_succ, ih]; ring

theorem lengths_word (n ℓ : ℕ) [NeZero n] :
    (encFinset (lengths n ℓ)).length = (ℓ + 1) * (ℓ * n + 1) := by
  rw [encFinset, unaryTuple_length, ← List.sum_toFinset _ (Finset.sort_nodup _ _),
    Finset.sort_toFinset, lengths, Finset.sum_image]
  · exact sum_blocks n ℓ
  · exact fun _ _ _ _ h ↦ Nat.mul_right_cancel (NeZero.pos n) h

private theorem fraction_sizes (x y : ℕ) (hy : y ≠ 0) :
    let q := (x : ℚ) / y
    q.num.natAbs ≤ x ∧ q.den ≤ y := by
  obtain ⟨c, hc, hd⟩ := Rat.exists_eq_mul_div_num_and_eq_mul_div_den (x : ℤ)
    (d := (y : ℤ)) (by exact_mod_cast hy)
  have hn : c ≠ 0 := by
    intro h
    simp [h, hy] at hd
  have h₁ := congrArg Int.natAbs hc
  have h₂ := congrArg Int.natAbs hd
  simp only [Int.natAbs_mul, Int.natAbs_natCast, Int.cast_natCast] at h₁ h₂
  exact ⟨(Nat.le_mul_of_pos_left _ (Int.natAbs_pos.mpr hn)).trans_eq h₁.symm,
    (Nat.le_mul_of_pos_left _ (Int.natAbs_pos.mpr hn)).trans_eq h₂.symm⟩

theorem eps_length (puf : Bool) (κ : ℕ) :
    (UHF.encRat (params puf κ).eps).length ≤ 4 * (width κ + 1) + 5 := by
  have h : (params puf κ).eps = ((κ + puf.toNat : ℕ) : ℚ) / ↑(2 ^ width κ : ℕ) := by
    simp [params]
  obtain ⟨hnum, hden⟩ := fraction_sizes (κ + puf.toNat) (2 ^ width κ) (by positivity)
  have hn := (Nat.size_le_size hnum).trans (Nat.size_le.mpr Nat.lt_two_pow_self)
  have hd := Nat.size_le_size hden
  rw [Nat.size_pow] at hd
  have hk : κ + puf.toNat ≤ width κ + 1 := by
    cases puf <;> simp [width]
    omega
  rw [h]
  simp only [UHF.encRat, UHF.binary, Prog.encodeTuple_cons, Prog.encodeTuple_nil,
    List.length_append, Prog.length_frame, encBit, List.length_cons, List.length_nil,
    Nat.size_eq_bits_len]
  omega

/-- Longest framed argument of the hash machine at this index. -/
def inputLen (puf : Bool) (κ : ℕ) : ℕ :=
  2 * (UHF.boundParamsWord (params puf κ)).length + 2 * (params puf κ).keyLen +
    2 * (κ * width κ) + 3

theorem inputLen_eq (puf : Bool) (κ : ℕ) :
    inputLen puf κ = 6 * (params puf κ).keyLen + 4 * ((κ + 1) * (κ * width κ + 1)) +
      4 * width κ + 4 * (UHF.encRat (params puf κ).eps).length + 2 * (κ * width κ) + 11 := by
  simp only [inputLen, UHF.boundParamsWord, Prog.encodeTuple_cons, Prog.encodeTuple_nil,
    List.length_append, Prog.length_frame, List.length_nil, unary, List.length_replicate,
    show (params puf κ).msgLens = lengths (width κ) κ from rfl,
    show (params puf κ).digestLen = width κ from rfl, lengths_word]
  ring

theorem width_le_inputLen (puf : Bool) (κ : ℕ) : width κ ≤ inputLen puf κ := by
  rw [inputLen_eq]
  omega

theorem cube_le_inputLen (puf : Bool) (κ : ℕ) : κ ^ 3 ≤ inputLen puf κ := by
  rw [inputLen_eq]
  have h : κ ^ 3 ≤ (κ + 1) * (κ * width κ + 1) := by
    calc
      _ = κ * (κ * κ) := by ring
      _ ≤ _ := Nat.mul_le_mul (by omega)
        ((Nat.mul_le_mul_left κ (le_max_right 1 κ)).trans (Nat.le_succ _))
  omega

theorem inputLen_poly (puf : Bool) : PolyCost (inputLen puf) 3 := by
  refine ⟨100, fun κ ↦ ?_⟩
  rw [inputLen_eq]
  have hw : width κ ≤ κ + 1 := by unfold width; omega
  have hk : (params puf κ).keyLen ≤ 2 * (κ + 1) := by
    simp only [params]
    split <;> omega
  calc
    _ ≤ 6 * (2 * (κ + 1)) + 4 * ((κ + 1) * (κ * (κ + 1) + 1)) + 4 * (κ + 1) +
        4 * (4 * ((κ + 1) + 1) + 5) + 2 * (κ * (κ + 1)) + 11 := by
      have he := (eps_length puf κ).trans (show 4 * (width κ + 1) + 5 ≤
        4 * (κ + 1 + 1) + 5 by omega)
      gcongr
    _ ≤ _ := by nlinarith [Nat.zero_le (κ ^ 3)]

end SigabaNeo.Foundations.PolyUHF.Binary
