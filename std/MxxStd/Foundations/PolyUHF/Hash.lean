import MxxStd.Foundations.PolyUHF.BinaryField
import MxxStd.Foundations.PolyHash
import CslibFrontier.Crypto.Negligible.Dyadic

/-!
# Polynomial hashing over GF(2^n)

At index κ the allowed lengths are 0, n, …, κn, where n = κ for κ > 0.
The key contains one field element for the UHF and two for the PUF.
In the second game the follow-up message and guess may depend on the first digest.
-/

namespace SigabaNeo.Foundations.PolyUHF.Binary

open PolyHash

def lengths (n ℓ : ℕ) : Finset ℕ := (Finset.range (ℓ + 1)).image (· * n)

theorem isMsg {n ℓ : ℕ} {m : List Bool} :
    UHF.IsMsg (lengths n ℓ) m ↔ ∃ v ≤ ℓ, m.length = v * n := by
  simp only [UHF.IsMsg, HasLen, lengths, Finset.mem_image, Finset.mem_range]
  constructor
  · rintro ⟨v, hv, he⟩; exact ⟨v, by omega, he.symm⟩
  · rintro ⟨v, hv, he⟩; exact ⟨v, by omega, he.symm⟩

/-- Both games use the same set of message lengths and the same digest width. -/
def params (puf : Bool) (κ : ℕ) : UHF.BoundParams where
  keyLen := if puf then 2 * width κ else width κ
  msgLens := lengths (width κ) κ
  digestLen := width κ
  eps := ((κ + puf.toNat : ℕ) : ℚ) / 2 ^ width κ

theorem eps_real (puf : Bool) (κ : ℕ) :
    ((params puf κ).eps : ℝ) = ((κ + puf.toNat : ℕ) : ℝ) / 2 ^ width κ := by
  simp [params]

open Cslib Cslib.Crypto Filter in
/-- The very rational bound supplied to the game decays faster than any inverse polynomial. -/
theorem eps_negligible (puf : Bool) :
    Negligible (fun κ ↦ Real.toNNReal ((params puf κ).eps : ℝ)) := by
  have hpoly : PolynomiallyBounded (fun κ ↦ κ + puf.toNat) := by
    rw [polynomiallyBounded_iff_le]
    exact ⟨1, 1, fun κ ↦ by cases puf <;> simp⟩
  apply (negligible_one_div_two_pow.polynomiallyBounded_mul hpoly).congr'
  filter_upwards [eventually_ge_atTop (1 : ℕ)] with κ hκ
  rw [eps_real, width, max_eq_right hκ]
  apply NNReal.eq
  rw [Real.coe_toNNReal _ (by positivity)]
  push_cast
  ring

/-- One n-bit word per coefficient, without a partial final block. -/
noncomputable def message (n : ℕ) (m : List Bool) : List (F n) :=
  (blocks n (m.length / n) m).map (value n)

variable {n ℓ : ℕ} [NeZero n]

theorem message_length {m : List Bool} (hm : UHF.IsMsg (lengths n ℓ) m) :
    (message n m).length ≤ ℓ := by
  obtain ⟨v, hv, he⟩ := isMsg.mp hm
  rw [message, List.length_map, length_blocks, he, Nat.mul_div_cancel _ (NeZero.pos _)]
  exact hv

theorem message_injective {a b : List Bool} (ha : UHF.IsMsg (lengths n ℓ) a)
    (hb : UHF.IsMsg (lengths n ℓ) b) (he : message n a = message n b) : a = b := by
  obtain ⟨v, _, ea⟩ := isMsg.mp ha
  obtain ⟨w, _, eb⟩ := isMsg.mp hb
  simp only [message, ea, eb, Nat.mul_div_cancel _ (NeZero.pos n)] at he
  have hv := congrArg List.length he
  simp only [List.length_map, length_blocks] at hv
  subst w
  refine blocks_injective n v a b ea eb (map_injective_on _ _ _ ?_ he)
  exact fun x hx y hy ↦ value_inj (length_of_mem_blocks n v a ea x hx)
    (length_of_mem_blocks n v b eb y hy)

/-- The two mathematical hash functions. The PUF also multiplies by x and adds the pad. -/
noncomputable def hash (puf : Bool) (n : ℕ) [NeZero n] (k m : List Bool) : List Bool :=
  let x := value n (k.take n)
  let t := horner x (message n m)
  encode n (if puf then x * t + value n (k.drop n) else t)

@[simp] theorem hash_length (puf : Bool) (k m : List Bool) : (hash puf n k m).length = n :=
  length_encode _

/-- Root counting with a uniform n-bit key. -/
theorem collisions {a b : List Bool} (ha : UHF.IsMsg (lengths n ℓ) a)
    (hb : UHF.IsMsg (lengths n ℓ) b) (hne : a ≠ b) :
    (Finset.univ.filter fun r : Fin n → Bool ↦
      hash false n (List.ofFn r) a = hash false n (List.ofFn r) b).card ≤ ℓ := by
  classical
  let _ := Fintype.ofFinite (F n)
  have h := card_horner_eq_le (fun he ↦ hne (message_injective ha hb he))
    (message_length ha) (message_length hb)
  refine le_trans (le_of_eq (Finset.card_equiv (wordEquiv n) ?_)) h
  intro r
  have ht : (List.ofFn r).take n = List.ofFn r := List.take_of_length_le (by simp)
  simp only [Finset.mem_filter, Finset.mem_univ, true_and, hash, ht, wordEquiv_apply,
    Bool.false_eq_true, ite_false]
  exact ⟨fun e ↦ by simpa only [value_encode] using congrArg (value n) e, congrArg (encode n)⟩

/-- Parameterize keys by the first reply s and the polynomial key x. -/
private noncomputable def changeKey (h : F n → F n) : F n × F n ≃ F n × F n where
  toFun sx := (sx.2, sx.1 - h sx.2)
  invFun xy := (xy.2 + h xy.1, xy.1)
  left_inv := by rintro ⟨s, x⟩; simp
  right_inv := by rintro ⟨x, y⟩; simp

/-- Even after seeing a digest and adapting the second message, at most ℓ + 1
polynomial keys per possible first reply can make the guess correct. -/
theorem predictions {m₀ : List Bool} (h₀ : UHF.IsMsg (lengths n ℓ) m₀)
    (f : List Bool → List Bool × List Bool) :
    (Finset.univ.filter fun r : Fin (2 * n) → Bool ↦
      UHF.IsMsg (lengths n ℓ) (f (hash true n (List.ofFn r) m₀)).1 ∧
      (f (hash true n (List.ofFn r) m₀)).1 ≠ m₀ ∧
      hash true n (List.ofFn r) (f (hash true n (List.ofFn r) m₀)).1 =
        (f (hash true n (List.ofFn r) m₀)).2).card ≤ 2 ^ n * (ℓ + 1) := by
  classical
  let _ := Fintype.ofFinite (F n)
  let h₀' := fun x : F n ↦ x * horner x (message n m₀)
  let g := fun s : F n ↦ f (encode n s)
  let wins := fun s x : F n ↦ UHF.IsMsg (lengths n ℓ) (g s).1 ∧ (g s).1 ≠ m₀ ∧
    encode n (x * horner x (message n (g s).1) + (s - h₀' x)) = (g s).2
  have few (s : F n) : (Finset.univ.filter (wins s)).card ≤ ℓ + 1 := by
    by_cases hm : UHF.IsMsg (lengths n ℓ) (g s).1 ∧ (g s).1 ≠ m₀
    · have hd : message n m₀ ≠ message n (g s).1 :=
        fun he ↦ hm.2 (message_injective h₀ hm.1 he).symm
      refine le_trans (Finset.card_le_card ?_)
        (card_xpoly_diff_le hd (message_length h₀) (message_length hm.1) (value n (g s).2 - s))
      intro x hx
      simp only [Finset.mem_filter, Finset.mem_univ, true_and, wins] at hx ⊢
      have he := congrArg (value n) hx.2.2
      rw [value_encode] at he
      dsimp only [h₀'] at he
      linear_combination he
    · rw [Finset.filter_false_of_mem (p := wins s) (fun _ _ h ↦ hm ⟨h.1, h.2.1⟩)]
      simp
  let e := ((changeKey h₀').trans
    ((wordEquiv n).symm.prodCongr (wordEquiv n).symm)).trans (pairEquiv n)
  have out (s x : F n) (m : List Bool) :
      hash true n (List.ofFn (e (s, x))) m =
        encode n (x * horner x (message n m) + (s - h₀' x)) := by
    change hash true n (List.ofFn (pairEquiv n
      ((wordEquiv n).symm x, (wordEquiv n).symm (s - h₀' x)))) m = _
    rw [ofFn_pairEquiv]
    change hash true n (encode n x ++ encode n (s - h₀' x)) m = _
    simp only [hash, List.take_left' (length_encode x), List.drop_left' (length_encode x),
      value_encode, ite_true]
  have first (s x : F n) : hash true n (List.ofFn (e (s, x))) m₀ = encode n s := by
    rw [out]
    change encode n (h₀' x + (s - h₀' x)) = _
    rw [add_sub_cancel]
  let C := fun p : F n × F n ↦ wins p.1 p.2
  apply le_trans (b := (Finset.univ.filter C).card)
  · refine le_of_eq (Finset.card_equiv e ?_).symm
    rintro ⟨s, x⟩
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, first, out, C, wins, g]
  · rw [card_filter_prod]
    exact (Finset.sum_le_sum (s := Finset.univ) (fun s _ ↦ few s)).trans (by
      rw [Finset.sum_const, Finset.card_univ, Fintype.card_eq_nat_card,
        GaloisField.card 2 n (NeZero.ne n), smul_eq_mul])

end SigabaNeo.Foundations.PolyUHF.Binary
