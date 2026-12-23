import MxxStd.Foundations.UHF
import MxxStd.Lattices.Algo.MersenneWords
import Mathlib.FieldTheory.Finite.Basic

/-!
# Polynomial hashing modulo a Mersenne prime: the mathematics

Boneh–Shoup (v0.6), Section 7.2.1 (`H_poly`, Lemma 7.2, p. 256) and Section 7.6.2 (`H'_xpoly`,
(7.33) and Lemma 7.11, p. 276). This file is the mathematics behind the implementations of
`SigabaNeoStd.Foundations.PolyUHF`: the hash functions on words and the counting bounds, with no
machine.

**Over a field** `F` (any finite field):

* `horner k [a₁, …, a_v] = k^v + a₁ k^{v−1} + ⋯ + a_v` (Horner's rule from `t = 1`,
  `t ← t·k + aᵢ`), the book's (7.3); `horner_eq_eval`: it is the value at `k` of the monic
  polynomial `rpoly [a_v, …, a₁]` of degree `v`; `rpoly_injective`: distinct coefficient lists give
  distinct polynomials (the leading `X^v` separates lists of different lengths);
* `card_horner_eq_le` (**Lemma 7.2**): two distinct lists of at most `ℓ` elements collide at most
  at `ℓ` points;
* `card_xpoly_diff_le` (**the DUF bound behind Lemma 7.11**): for distinct lists of at most `ℓ`
  elements and every `δ`, `k · horner k bs − k · horner k as = δ` holds at most at `ℓ + 1` points.

**On words.** `K ≥ 2` and the modulus `q = 2^K − 1`, assumed prime (a Mersenne prime) where the
bounds need a field. A residue is a `K`-bit word read by `decM K` (`val w mod q`): every residue
has a word and `0` has two (`0^K`, `1^K`). The canonical word of a residue is `encM K x`.

* Messages are words of `v · (K − 1)` bits (`0 ≤ v ≤ ℓ`), cut into `v` blocks of `K − 1` bits
  (`blocks`), block `i` read as the residue of its value (`msgRes`): blocks are below `2^{K−1} ≤ q`,
  so distinct messages give distinct residue lists (`msgRes_injective`).
* `hashW K k m = encM K (horner (decM K k) (msgRes K m))`: `H_poly` with the key `decM K k`;
* `pufW K k m = encM K (x₁ · horner x₁ (msgRes K m) + x₂)`, `x₁ = decM K (k.take K)`,
  `x₂ = decM K (k.drop K)`: `H'_xpoly` of (7.33), keys of `2K` bits.

**Bounds** for a uniform key (`card_decM_le`: the residue of a uniform `K`-bit word lands in a
set `S` for at most `|S| + 1` of the `2^K` words, since only `0` has two words):

* `card_hashW_collision_le`: two distinct messages collide under at most `ℓ + 1` of the `2^K` keys,
  so `Pr[collision] ≤ (ℓ + 1)/2^K`;
* `card_pufW_win_le`: an adversary of Attack Game 7.5 (a first message `m₀` and a function `f`
  from the answer to the output) wins for at most `2^K (ℓ + 3)` of the `2^{2K}` keys, so
  `Pr[win] ≤ (ℓ + 3)/2^K`.

The book's bounds are `ℓ/q` and `(ℓ + 1)/q` for keys uniform in `Z_q`; the extra `1/2^K` and
`2/2^K` come from the bias of the map from `K`-bit words to `Z_q` (the residue `0` is twice as
likely), the key space being `{0,1}^K` here.

**Probability.** `UHF.universal_game` and `UHF.puf_game` turn the counts into the requirements
of `EpsUHF` and `EpsPUF` for every implementation whose `H` is the point mass at `hashW` (resp.
`pufW`) on keys of the right length and on messages (`SigabaNeoStd.Foundations.PolyUHF`).
-/

namespace SigabaNeo.Foundations

namespace PolyHash

open Polynomial SigabaNeo.Lattices.Algo

/-! ### Horner's rule over a field -/

section Field

variable {F : Type} [CommRing F]

/-- Horner's rule from `t = 1`: `horner k [a₁, …, a_v] = k^v + a₁ k^{v−1} + ⋯ + a_v`. -/
def horner (k : F) (as : List F) : F := as.foldl (fun t a => t * k + a) 1

/-- The polynomial of the reversed list `[a_v, …, a₁]`: `X^v + a₁ X^{v−1} + ⋯ + a_v`. -/
noncomputable def rpoly : List F → F[X]
  | [] => 1
  | a :: rs => rpoly rs * X + C a

theorem eval_rpoly (k : F) : ∀ rs : List F, (rpoly rs).eval k = rs.foldr (fun a t => t * k + a) 1
  | [] => by simp [rpoly]
  | a :: rs => by simp [rpoly, eval_rpoly k rs]

theorem horner_eq_eval (k : F) (as : List F) : horner k as = (rpoly as.reverse).eval k := by
  rw [eval_rpoly, horner, List.foldl_eq_foldr_reverse]

theorem horner_nil (k : F) : horner k [] = 1 := rfl

theorem horner_append (k : F) (as : List F) (a : F) :
    horner k (as ++ [a]) = horner k as * k + a := by
  simp [horner, List.foldl_append]

end Field

section RootCount

variable {F : Type} [Field F]

theorem rpoly_monic : ∀ rs : List F, (rpoly rs).Monic ∧ (rpoly rs).natDegree = rs.length
  | [] => by simp [rpoly]
  | a :: rs => by
    obtain ⟨hm, hd⟩ := rpoly_monic rs
    have hmX : (rpoly rs * X).Monic := hm.mul monic_X
    have hdX : (rpoly rs * X).natDegree = rs.length + 1 := by
      rw [natDegree_mul hm.ne_zero X_ne_zero, natDegree_X, hd]
    refine ⟨?_, ?_⟩
    · show (rpoly rs * X + C a).Monic
      refine hmX.add_of_left ?_
      refine (degree_C_le).trans_lt ?_
      rw [degree_eq_natDegree hmX.ne_zero, hdX]
      exact_mod_cast Nat.succ_pos _
    · show (rpoly rs * X + C a).natDegree = (a :: rs).length
      rw [natDegree_add_C, hdX, List.length_cons]

theorem rpoly_injective : Function.Injective (rpoly (F := F)) := by
  intro rs
  induction rs with
  | nil =>
    intro ss h
    cases ss with
    | nil => rfl
    | cons b ss =>
      have h1 := (rpoly_monic ([] : List F)).2
      have h2 := (rpoly_monic (b :: ss)).2
      rw [h] at h1
      rw [h1] at h2
      simp at h2
  | cons a rs ih =>
    intro ss h
    cases ss with
    | nil =>
      have h1 := (rpoly_monic (a :: rs)).2
      have h2 := (rpoly_monic ([] : List F)).2
      rw [h] at h1
      rw [h1] at h2
      simp at h2
    | cons b ss =>
      have h' : rpoly rs * X + C a = rpoly ss * X + C b := h
      have hab : a = b := by
        have := congrArg (fun P => P.coeff 0) h'
        simpa using this
      subst hab
      have hX : rpoly rs * X = rpoly ss * X := add_right_cancel h'
      rw [ih (mul_right_cancel₀ X_ne_zero hX)]

/-- Two distinct polynomials of degree at most `d` agree at most at `d` points. -/
theorem card_eval_eq_le [Fintype F] [DecidableEq F] {P Q : F[X]} (h : P ≠ Q) {d : ℕ} (hP : P.natDegree ≤ d)
    (hQ : Q.natDegree ≤ d) :
    (Finset.univ.filter fun k => P.eval k = Q.eval k).card ≤ d := by
  have hne : P - Q ≠ 0 := sub_ne_zero.mpr h
  calc (Finset.univ.filter fun k => P.eval k = Q.eval k).card
      ≤ (P - Q).roots.toFinset.card := by
        apply Finset.card_le_card
        intro k hk
        rw [Finset.mem_filter] at hk
        rw [Multiset.mem_toFinset, mem_roots hne, IsRoot, eval_sub, hk.2, sub_self]
    _ ≤ Multiset.card (P - Q).roots := Multiset.toFinset_card_le _
    _ ≤ (P - Q).natDegree := card_roots' _
    _ ≤ d := (natDegree_sub_le _ _).trans (max_le hP hQ)

/-- **Lemma 7.2**: two distinct lists of at most `ℓ` elements collide under Horner's rule at
most at `ℓ` points. -/
theorem card_horner_eq_le [Fintype F] [DecidableEq F] {as bs : List F} (h : as ≠ bs) {ℓ : ℕ}
    (ha : as.length ≤ ℓ) (hb : bs.length ≤ ℓ) :
    (Finset.univ.filter fun k => horner k as = horner k bs).card ≤ ℓ := by
  simp only [horner_eq_eval]
  refine card_eval_eq_le ?_ ?_ ?_
  · intro he
    exact h (List.reverse_injective (rpoly_injective he))
  · rw [(rpoly_monic _).2, List.length_reverse]; exact ha
  · rw [(rpoly_monic _).2, List.length_reverse]; exact hb

/-- **The difference bound of `H_xpoly`** (Lemma 7.11 applied to (7.23)): for distinct lists of
at most `ℓ` elements and every `δ`, `k · horner k bs − k · horner k as = δ` holds at most at
`ℓ + 1` points. -/
theorem card_xpoly_diff_le [Fintype F] [DecidableEq F] {as bs : List F} (h : as ≠ bs) {ℓ : ℕ}
    (ha : as.length ≤ ℓ) (hb : bs.length ≤ ℓ) (δ : F) :
    (Finset.univ.filter fun k => k * horner k bs - k * horner k as = δ).card ≤ ℓ + 1 := by
  set P : F[X] := X * rpoly bs.reverse - X * rpoly as.reverse with hP
  have hPQ : P ≠ C δ := by
    intro he
    have h0 := congrArg (fun R => R.eval 0) he
    simp only [hP, eval_sub, eval_mul, eval_X, zero_mul, sub_zero, eval_C] at h0
    subst h0
    rw [C_0, sub_eq_zero] at he
    exact h (List.reverse_injective (rpoly_injective
      (mul_left_cancel₀ X_ne_zero he).symm))
  have hdeg : P.natDegree ≤ ℓ + 1 := by
    refine (natDegree_sub_le _ _).trans (max_le ?_ ?_)
    · refine natDegree_mul_le.trans ?_
      rw [natDegree_X, (rpoly_monic _).2, List.length_reverse]; omega
    · refine natDegree_mul_le.trans ?_
      rw [natDegree_X, (rpoly_monic _).2, List.length_reverse]; omega
  have := card_eval_eq_le hPQ hdeg (by simp)
  convert this using 3 with k
  simp [hP, horner_eq_eval]

end RootCount


/-! ### Messages, keys and the hash functions on words -/

section Words

/-- `blocks b v m`: the first `v` blocks of `b` bits of `m`. -/
def blocks (b : ℕ) : ℕ → List Bool → List (List Bool)
  | 0, _ => []
  | v + 1, m => m.take b :: blocks b v (m.drop b)

/-- The residues modulo `2^K − 1` of the blocks of `K − 1` bits of a message. -/
def msgRes (K : ℕ) (m : List Bool) : List (ZMod (2 ^ K - 1)) :=
  (blocks (K - 1) (m.length / (K - 1)) m).map fun w => (val w : ZMod (2 ^ K - 1))

/-- The message space of the implementations: words of `v · (K − 1)` bits, `0 ≤ v ≤ ℓ`. -/
def msgLens (K ℓ : ℕ) : Finset ℕ := (Finset.range (ℓ + 1)).image (· * (K - 1))

/-- **`H_poly`** on words (Boneh–Shoup (7.3)): the canonical word of
`horner (decM K k) (msgRes K m)`. -/
def hashW (K : ℕ) (k m : List Bool) : List Bool := encM K (horner (decM K k) (msgRes K m))

/-- **`H'_xpoly`** on words (Boneh–Shoup (7.33)), keys of `2K` bits `k₁ ++ k₂`: the canonical word
of `x₁ · horner x₁ (msgRes K m) + x₂` with `xᵢ = decM K kᵢ`. -/
def pufW (K : ℕ) (k m : List Bool) : List Bool :=
  encM K (decM K (k.take K) * horner (decM K (k.take K)) (msgRes K m) + decM K (k.drop K))

theorem length_blocks (b : ℕ) : ∀ (v : ℕ) (m : List Bool), (blocks b v m).length = v
  | 0, _ => rfl
  | v + 1, m => by simp [blocks, length_blocks b v]

theorem length_of_mem_blocks (b : ℕ) : ∀ (v : ℕ) (m : List Bool), m.length = v * b →
    ∀ w ∈ blocks b v m, w.length = b
  | 0, _, _, w, hw => by simp [blocks] at hw
  | v + 1, m, hm, w, hw => by
    simp only [blocks, List.mem_cons] at hw
    rcases hw with rfl | hw
    · rw [List.length_take]; rw [hm]; apply min_eq_left; nlinarith
    · exact length_of_mem_blocks b v (m.drop b) (by rw [List.length_drop, hm]; rw [Nat.succ_mul]; omega) w hw

theorem blocks_injective (b : ℕ) : ∀ (v : ℕ) (m₀ m₁ : List Bool), m₀.length = v * b →
    m₁.length = v * b → blocks b v m₀ = blocks b v m₁ → m₀ = m₁
  | 0, m₀, m₁, h₀, h₁, _ => by
    rw [zero_mul, List.length_eq_zero_iff] at h₀ h₁; rw [h₀, h₁]
  | v + 1, m₀, m₁, h₀, h₁, h => by
    simp only [blocks, List.cons.injEq] at h
    rw [← List.take_append_drop b m₀, ← List.take_append_drop b m₁, h.1,
      blocks_injective b v (m₀.drop b) (m₁.drop b)
        (by rw [List.length_drop, h₀, Nat.succ_mul]; omega)
        (by rw [List.length_drop, h₁, Nat.succ_mul]; omega) h.2]

theorem isMsg_iff {K ℓ : ℕ} (_hK : 2 ≤ K) (m : List Bool) :
    UHF.IsMsg (msgLens K ℓ) m ↔ ∃ v ≤ ℓ, m.length = v * (K - 1) := by
  simp only [UHF.IsMsg, HasLen, msgLens, Finset.mem_image, Finset.mem_range]
  constructor
  · rintro ⟨v, hv, he⟩; exact ⟨v, by omega, he.symm⟩
  · rintro ⟨v, hv, he⟩; exact ⟨v, by omega, he.symm⟩

theorem length_msgRes {K ℓ : ℕ} (hK : 2 ≤ K) {m : List Bool} (hm : UHF.IsMsg (msgLens K ℓ) m) :
    (msgRes K m).length ≤ ℓ := by
  obtain ⟨v, hv, he⟩ := (isMsg_iff hK m).mp hm
  rw [msgRes, List.length_map, length_blocks, he, Nat.mul_div_cancel _ (by omega)]
  exact hv

/-- A word of at most `K − 1` bits is below `2^K − 1`. -/
theorem val_lt_mod {K : ℕ} (hK : 2 ≤ K) {w : List Bool} (hw : w.length = K - 1) :
    val w < 2 ^ K - 1 := by
  have h1 := val_lt w
  rw [hw] at h1
  have h2 : 2 ^ K = 2 * 2 ^ (K - 1) := by
    rw [← pow_succ']; congr 1; omega
  have h3 : 2 ≤ 2 ^ (K - 1) := by
    calc 2 = 2 ^ 1 := rfl
      _ ≤ 2 ^ (K - 1) := Nat.pow_le_pow_right (by norm_num) (by omega)
  omega

theorem map_injective_on {α β : Type} (f : α → β) :
    ∀ (l₀ l₁ : List α), (∀ x ∈ l₀, ∀ y ∈ l₁, f x = f y → x = y) → l₀.map f = l₁.map f → l₀ = l₁
  | [], [], _, _ => rfl
  | [], _ :: _, _, h => by simp at h
  | _ :: _, [], _, h => by simp at h
  | x :: xs, y :: ys, hf, h => by
    simp only [List.map_cons, List.cons.injEq] at h
    rw [hf x (by simp) y (by simp) h.1,
      map_injective_on f xs ys (fun a ha b hb => hf a (by simp [ha]) b (by simp [hb])) h.2]

/-- **Distinct messages give distinct residue lists.** -/
theorem msgRes_injective {K ℓ : ℕ} (hK : 2 ≤ K) {m₀ m₁ : List Bool}
    (h₀ : UHF.IsMsg (msgLens K ℓ) m₀) (h₁ : UHF.IsMsg (msgLens K ℓ) m₁)
    (h : msgRes K m₀ = msgRes K m₁) : m₀ = m₁ := by
  obtain ⟨v₀, -, e₀⟩ := (isMsg_iff hK m₀).mp h₀
  obtain ⟨v₁, -, e₁⟩ := (isMsg_iff hK m₁).mp h₁
  have hb : 0 < K - 1 := by omega
  have hv : v₀ = v₁ := by
    have := congrArg List.length h
    simp only [msgRes, List.length_map, length_blocks, e₀, e₁, Nat.mul_div_cancel _ hb] at this
    exact this
  subst hv
  have hdiv₀ : m₀.length / (K - 1) = v₀ := by rw [e₀, Nat.mul_div_cancel _ hb]
  have hdiv₁ : m₁.length / (K - 1) = v₀ := by rw [e₁, Nat.mul_div_cancel _ hb]
  simp only [msgRes, hdiv₀, hdiv₁] at h
  refine blocks_injective (K - 1) v₀ m₀ m₁ e₀ e₁ (map_injective_on _ _ _ ?_ h)
  intro x hx y hy hxy
  have lx := length_of_mem_blocks (K - 1) v₀ m₀ e₀ x hx
  have ly := length_of_mem_blocks (K - 1) v₀ m₁ e₁ y hy
  refine eq_of_val_eq (lx.trans ly.symm) ?_
  have := congrArg ZMod.val hxy
  rwa [ZMod.val_natCast, ZMod.val_natCast, Nat.mod_eq_of_lt (val_lt_mod hK lx),
    Nat.mod_eq_of_lt (val_lt_mod hK ly)] at this

/-- `encM` is injective. -/
theorem encM_injective {K : ℕ} (hK : 0 < K) : Function.Injective (encM K) := fun x y h => by
  rw [← decM_encM hK x, ← decM_encM hK y, h]

end Words

/-! ### Counting keys -/

section Count

variable {K : ℕ}

/-- **The bias of the residue of a uniform word**: the residue modulo `2^K − 1` of a `K`-bit word
lies in a set for at most one more word than the set has elements (only `0` has two words). -/
theorem card_decM_le [NeZero (2 ^ K - 1)] (P : ZMod (2 ^ K - 1) → Prop) [DecidablePred P] :
    (Finset.univ.filter fun r : Fin K → Bool => P (decM K (List.ofFn r))).card ≤
      (Finset.univ.filter P).card + 1 := by
  have hinj : Function.Injective fun r : Fin K → Bool => val (List.ofFn r) := by
    intro r₁ r₂ h
    exact List.ofFn_injective (eq_of_val_eq (by simp) h)
  have hsub : (Finset.univ.filter fun r : Fin K → Bool => P (decM K (List.ofFn r))).image
      (fun r => val (List.ofFn r)) ⊆ ((Finset.univ.filter P).image ZMod.val) ∪ {2 ^ K - 1} := by
    intro n hn
    simp only [Finset.mem_image, Finset.mem_filter, Finset.mem_univ, true_and] at hn
    obtain ⟨r, hr, rfl⟩ := hn
    have hlt : val (List.ofFn r) < 2 ^ K := by simpa using val_lt (List.ofFn r)
    rw [Finset.mem_union, Finset.mem_singleton]
    by_cases hv : val (List.ofFn r) < 2 ^ K - 1
    · left
      rw [Finset.mem_image]
      refine ⟨decM K (List.ofFn r), by simpa using hr, ?_⟩
      rw [decM, ZMod.val_natCast, Nat.mod_eq_of_lt hv]
    · right; omega
  calc (Finset.univ.filter fun r : Fin K → Bool => P (decM K (List.ofFn r))).card
      = ((Finset.univ.filter fun r : Fin K → Bool => P (decM K (List.ofFn r))).image
          (fun r => val (List.ofFn r))).card := (Finset.card_image_of_injective _ hinj).symm
    _ ≤ (((Finset.univ.filter P).image ZMod.val) ∪ {2 ^ K - 1}).card := Finset.card_le_card hsub
    _ ≤ ((Finset.univ.filter P).image ZMod.val).card + 1 := Finset.card_union_le _ _
    _ ≤ (Finset.univ.filter P).card + 1 := by gcongr; exact Finset.card_image_le

/-- **Lemma 7.2 on words**: two distinct messages collide under at most `ℓ + 1` of the `2^K`
keys. -/
theorem card_hashW_collision_le [Fact (2 ^ K - 1).Prime] (hK : 2 ≤ K) {ℓ : ℕ}
    {m₀ m₁ : List Bool} (h₀ : UHF.IsMsg (msgLens K ℓ) m₀) (h₁ : UHF.IsMsg (msgLens K ℓ) m₁)
    (hne : m₀ ≠ m₁) :
    (Finset.univ.filter fun r : Fin K → Bool =>
      hashW K (List.ofFn r) m₀ = hashW K (List.ofFn r) m₁).card ≤ ℓ + 1 := by
  have hres : msgRes K m₀ ≠ msgRes K m₁ := fun h => hne (msgRes_injective hK h₀ h₁ h)
  have h1 := card_decM_le (K := K) fun x => horner x (msgRes K m₀) = horner x (msgRes K m₁)
  have h2 := card_horner_eq_le hres (length_msgRes hK h₀) (length_msgRes hK h₁)
  refine le_trans (Finset.card_le_card ?_) (h1.trans (by omega))
  intro r hr
  simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hr ⊢
  exact encM_injective (by omega) hr

/-- The win condition of Attack Game 7.5 for `H = pufW K` on the key `k`: the adversary
`(m₀, f)` queries `m₀`, outputs `(m₁, t₁) = f(pufW K k m₀)`, and wins if `m₁` is a message other
than `m₀` and `t₁ = pufW K k m₁`. -/
def pufWin (K ℓ : ℕ) (m₀ : List Bool) (f : List Bool → List Bool × List Bool) (k : List Bool) :
    Prop :=
  UHF.IsMsg (msgLens K ℓ) (f (pufW K k m₀)).1 ∧ (f (pufW K k m₀)).1 ≠ m₀ ∧
    pufW K k (f (pufW K k m₀)).1 = (f (pufW K k m₀)).2

instance (K ℓ : ℕ) (m₀ : List Bool) (f : List Bool → List Bool × List Bool) :
    DecidablePred (pufWin K ℓ m₀ f) := fun _ => by unfold pufWin; infer_instance

/-- Pairs of `K`-bit words as words of `2K` bits. -/
def pairEquiv (K : ℕ) : (Fin K → Bool) × (Fin K → Bool) ≃ (Fin (2 * K) → Bool) :=
  (Fin.appendEquiv K K).trans (Equiv.arrowCongr (finCongr (two_mul K).symm) (Equiv.refl Bool))

theorem ofFn_pairEquiv (K : ℕ) (rr : (Fin K → Bool) × (Fin K → Bool)) :
    List.ofFn (pairEquiv K rr) = List.ofFn rr.1 ++ List.ofFn rr.2 := by
  rw [← List.ofFn_fin_append, List.ofFn_congr (two_mul K).symm]
  rfl

/-- A count over pairs is the sum of the counts of the sections. -/
theorem card_filter_prod {α β : Type} [Fintype α] [Fintype β] (P : α × β → Prop)
    [DecidablePred P] :
    (Finset.univ.filter P).card = ∑ a, (Finset.univ.filter fun b => P (a, b)).card := by
  rw [Finset.card_filter, Fintype.sum_prod_type]
  simp only [Finset.card_filter]

/-- **Lemma 7.11 for `H_xpoly`, on words**: an adversary `(m₀, f)` of Attack Game 7.5 wins for
at most `2^K (ℓ + 3)` of the `2^{2K}` keys. -/
theorem card_pufW_win_le [Fact (2 ^ K - 1).Prime] (hK : 2 ≤ K) {ℓ : ℕ} {m₀ : List Bool}
    (h₀ : UHF.IsMsg (msgLens K ℓ) m₀) (f : List Bool → List Bool × List Bool) :
    (Finset.univ.filter fun r : Fin (2 * K) → Bool => pufWin K ℓ m₀ f (List.ofFn r)).card ≤
      2 ^ K * (ℓ + 3) := by
  -- residues and the condition on `(x₁, s)` with `s = x₁ h₀(x₁) + x₂` the residue of the answer
  let x : (Fin K → Bool) → ZMod (2 ^ K - 1) := fun r => decM K (List.ofFn r)
  let h0 : ZMod (2 ^ K - 1) → ZMod (2 ^ K - 1) := fun y => y * horner y (msgRes K m₀)
  let g : ZMod (2 ^ K - 1) → List Bool × List Bool := fun s => f (encM K s)
  let C : ZMod (2 ^ K - 1) → ZMod (2 ^ K - 1) → Prop := fun y s =>
    UHF.IsMsg (msgLens K ℓ) (g s).1 ∧ (g s).1 ≠ m₀ ∧
      encM K (y * horner y (msgRes K (g s).1) + (s - h0 y)) = (g s).2
  have hCdec : ∀ y, DecidablePred (C y) := fun y s => by
    simp only [C]; infer_instance
  have hlen : ∀ r : Fin K → Bool, (List.ofFn r).length = K := fun r => by simp
  -- the win condition through `C`
  have hwin : ∀ rr : (Fin K → Bool) × (Fin K → Bool),
      pufWin K ℓ m₀ f (List.ofFn rr.1 ++ List.ofFn rr.2) ↔ C (x rr.1) (h0 (x rr.1) + x rr.2) := by
    intro rr
    have ht : (List.ofFn rr.1 ++ List.ofFn rr.2).take K = List.ofFn rr.1 := by
      rw [List.take_append_of_le_length (by simp)]; exact List.take_of_length_le (by simp)
    have hd : (List.ofFn rr.1 ++ List.ofFn rr.2).drop K = List.ofFn rr.2 := by
      rw [List.drop_append_of_le_length (by simp)]; simp
    have hs : h0 (x rr.1) + x rr.2 - h0 (x rr.1) = x rr.2 := by ring
    simp only [pufWin, pufW, ht, hd, C, g, hs]
    rfl
  -- step 1: to pairs of `K`-bit words
  have e1 : (Finset.univ.filter fun r : Fin (2 * K) → Bool => pufWin K ℓ m₀ f (List.ofFn r)).card
      = (Finset.univ.filter fun rr : (Fin K → Bool) × (Fin K → Bool) =>
          C (x rr.1) (h0 (x rr.1) + x rr.2)).card := by
    refine (Finset.card_equiv (pairEquiv K) fun rr => ?_).symm
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, ofFn_pairEquiv, hwin]
  -- step 2: for each `r₁`, at most `#{s | C (x r₁) s} + 1` words `r₂`
  have e2 : ∀ r₁ : Fin K → Bool, (Finset.univ.filter fun r₂ : Fin K → Bool =>
      C (x r₁) (h0 (x r₁) + x r₂)).card ≤ (Finset.univ.filter (C (x r₁))).card + 1 := by
    intro r₁
    have := card_decM_le (K := K) (fun y => C (x r₁) (h0 (x r₁) + y))
    refine this.trans (le_of_eq ?_)
    congr 1
    refine Finset.card_equiv (Equiv.addLeft (h0 (x r₁))) fun y => ?_
    simp
  -- step 3: for each `s`, at most `ℓ + 1` residues `y` with `C y s`
  have e3 : ∀ s, (Finset.univ.filter fun y => C y s).card ≤ ℓ + 1 := by
    intro s
    by_cases hm : UHF.IsMsg (msgLens K ℓ) (g s).1 ∧ (g s).1 ≠ m₀
    · have hres : msgRes K m₀ ≠ msgRes K (g s).1 := fun h =>
        hm.2 (msgRes_injective hK h₀ hm.1 h).symm
      have hb := card_xpoly_diff_le hres (length_msgRes hK h₀) (length_msgRes hK hm.1)
        (decM K (g s).2 - s)
      refine le_trans (Finset.card_le_card ?_) hb
      intro y hy
      simp only [Finset.mem_filter, Finset.mem_univ, true_and, C] at hy ⊢
      have := congrArg (decM K) hy.2.2
      rw [decM_encM (by omega)] at this
      simp only [h0] at this
      linear_combination this
    · have : (Finset.univ.filter fun y => C y s) = ∅ := by
        apply Finset.filter_false_of_mem
        intro y _ hy
        exact hm ⟨hy.1, hy.2.1⟩
      rw [this]; simp
  -- step 4: sum up
  have hq : Fintype.card (ZMod (2 ^ K - 1)) = 2 ^ K - 1 := ZMod.card _
  rw [e1, card_filter_prod (fun rr : (Fin K → Bool) × (Fin K → Bool) =>
    C (x rr.1) (h0 (x rr.1) + x rr.2))]
  calc ∑ r₁ : Fin K → Bool, (Finset.univ.filter fun r₂ : Fin K → Bool =>
        C (x r₁) (h0 (x r₁) + x r₂)).card
      ≤ ∑ r₁ : Fin K → Bool, ((Finset.univ.filter (C (x r₁))).card + 1) :=
        Finset.sum_le_sum fun r₁ _ => e2 r₁
    _ = ∑ s : ZMod (2 ^ K - 1), (Finset.univ.filter fun r₁ : Fin K → Bool => C (x r₁) s).card
          + 2 ^ K := by
        rw [Finset.sum_add_distrib]
        simp only [Finset.card_filter, Finset.sum_const, Finset.card_univ, Fintype.card_fun,
          Fintype.card_bool, Fintype.card_fin, smul_eq_mul, mul_one]
        rw [Finset.sum_comm]
    _ ≤ ∑ s : ZMod (2 ^ K - 1), (ℓ + 2) + 2 ^ K := by
        gcongr with s
        have h1 : (Finset.univ.filter fun r₁ : Fin K → Bool => C (x r₁) s).card ≤
            (Finset.univ.filter fun y => C y s).card + 1 := card_decM_le (K := K) (fun y => C y s)
        have := e3 s
        omega
    _ = (2 ^ K - 1) * (ℓ + 2) + 2 ^ K := by
        rw [Finset.sum_const, Finset.card_univ, hq, smul_eq_mul]
    _ ≤ 2 ^ K * (ℓ + 3) := by
        have : (2 ^ K - 1) * (ℓ + 2) ≤ 2 ^ K * (ℓ + 2) :=
          Nat.mul_le_mul_right _ (Nat.sub_le _ _)
        nlinarith

end Count

end PolyHash

end SigabaNeo.Foundations
