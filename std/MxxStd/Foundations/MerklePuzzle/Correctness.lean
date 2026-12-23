import MxxStd.Foundations.MerklePuzzle

/-! # Correctness of Merkle's puzzle

Alice hashes her points `xs`, Bob his points `ys`, with one table `f : Table n`. Bob picks the
first matching pair `(i, j)` (the same rule as the protocol's `matchPair`) and announces `i`.
On a match Alice's key is the encoding of `xs i` and Bob's the encoding of `ys j`; on an abort both
output the empty word. The keys differ only on a tag collision `f (xs i) = f (ys j)` with
`xs i ≠ ys j`, which a union bound over the `n²` pairs makes rare: the keys differ with probability
at most `n² / 2^(4 log₂(n+1) + 8) ≤ 1/2` over a uniform table and uniform points.

Honest parties only query the oracle on encoded points, so a uniform table on points is the honest
view of a lazily sampled random oracle; the bridge to `RandomOracle` is not done here.
-/

namespace SigabaNeo.MerklePuzzle

open Cslib

/-- The encoding of a point, as queried to the oracle and output as a key. -/
def encodePoint {n : ℕ} (x : Point n) : List Bool := Turing.MultiTapeTM.encNat x.val

/-- Bob's choice: for the first `j` with a matching tag, the first matching Alice index `i`
(a copy of the protocol's `matchPair`). -/
def firstMatch {n : ℕ} (a b : Fin n → List Bool) : Option (Fin n × Fin n) :=
  (List.finRange n).findSome? (fun j =>
    ((List.finRange n).find? (fun i => a i == b j)).map (·, j))

/-- The tags of a party's points, as bit lists. -/
def tagsOf {n : ℕ} (f : Table n) (xs : Points n) (i : Fin n) : List Bool := List.ofFn (f (xs i))

/-- Bob's key: the encoding of his matched point, or the empty word on abort. -/
def bobKey {n : ℕ} (f : Table n) (xs ys : Points n) : List Bool :=
  match firstMatch (tagsOf f xs) (tagsOf f ys) with
  | none => []
  | some (_, j) => encodePoint (ys j)

/-- Alice's key: the encoding of her point at the index Bob announces, or the empty word on
abort. -/
def aliceKey {n : ℕ} (f : Table n) (xs ys : Points n) : List Bool :=
  match firstMatch (tagsOf f xs) (tagsOf f ys) with
  | none => []
  | some (i, _) => encodePoint (xs i)

theorem firstMatch_spec {n : ℕ} {a b : Fin n → List Bool} {i j : Fin n}
    (h : firstMatch a b = some (i, j)) : a i = b j := by
  obtain ⟨j', _, he⟩ := List.exists_of_findSome?_eq_some h
  obtain ⟨i', hi, he'⟩ := Option.map_eq_some_iff.mp he
  obtain ⟨rfl, rfl⟩ := Prod.mk.inj he'
  simpa using (List.find?_some hi)

/-- The keys differ only on a tag collision between distinct points. -/
theorem collision_of_keys_ne {n : ℕ} {f : Table n} {xs ys : Points n}
    (h : aliceKey f xs ys ≠ bobKey f xs ys) :
    ∃ i j, xs i ≠ ys j ∧ f (xs i) = f (ys j) := by
  unfold aliceKey bobKey at h
  split at h
  · exact absurd rfl h
  · rename_i i j hm
    refine ⟨i, j, fun e => h (by rw [e]), List.ofFn_injective (firstMatch_spec hm)⟩

/-- The worlds where the pair `(i, j)` collides on distinct points. -/
def collides {n : ℕ} (i j : Fin n) (w : World n) : Prop :=
  w.2.1 i ≠ w.2.2 j ∧ w.1 (w.2.1 i) = w.1 (w.2.2 j)

instance {n : ℕ} (i j : Fin n) : DecidablePred (collides i j) := by
  unfold collides; infer_instance

/-- Flipping Bob's tag by `t` is injective on colliding worlds: from the result one reads back
`t` as the difference of the two tags, and the original tag as Alice's. -/
theorem card_collides_mul {n : ℕ} (i j : Fin n) :
    Fintype.card {w : World n // collides i j w} * Fintype.card (Tag n) ≤
      Fintype.card (World n) := by
  classical
  let flip : {w : World n // collides i j w} × Tag n → World n := fun p =>
    (Function.update p.1.1.1 (p.1.1.2.2 j) (fun k => xor (p.1.1.1 (p.1.1.2.2 j) k) (p.2 k)),
      p.1.1.2.1, p.1.1.2.2)
  have inj : Function.Injective flip := by
    rintro ⟨⟨⟨f, xs, ys⟩, hne, hc⟩, t⟩ ⟨⟨⟨g, xs', ys'⟩, hne', hc'⟩, s⟩ h
    simp only [flip, Prod.mk.injEq] at h
    obtain ⟨hf, rfl, rfl⟩ := h
    simp only at hne hc hne' hc'
    have ha := congrFun hf (xs i)
    have hb := congrFun hf (ys j)
    simp only [Function.update_of_ne hne, Function.update_self] at ha hb
    have hts : t = s := by
      funext k
      have := congrFun hb k
      rw [← hc, ← hc', ha] at this
      simpa using this
    subst hts
    have hfg : f = g := by
      funext x
      by_cases hx : x = ys j
      · subst hx; rw [← hc, ← hc', ha]
      · simpa [Function.update_of_ne hx] using congrFun hf x
    subst hfg
    rfl
  simpa [Fintype.card_prod] using Fintype.card_le_of_injective flip inj

/-- The tag space dwarfs the `n²` pairs. -/
theorem two_mul_sq_le_card_tag (n : ℕ) : 2 * n ^ 2 ≤ Fintype.card (Tag n) := by
  simp only [Tag, Fintype.card_fun, Fintype.card_fin, Fintype.card_bool]
  have hp := Nat.lt_log2_self (n := n + 1)
  set L := (n + 1).log2
  have h1 : n ≤ 2 * 2 ^ L := by rw [pow_succ] at hp; omega
  have h2 : 1 ≤ 2 ^ L := Nat.one_le_two_pow
  rw [pow_add, Nat.mul_comm 4, pow_mul]
  calc 2 * n ^ 2 ≤ 2 * (2 * 2 ^ L) ^ 2 := Nat.mul_le_mul_left _ (Nat.pow_le_pow_left h1 _)
    _ = 8 * (2 ^ L) ^ 2 * 1 := by ring
    _ ≤ 8 * (2 ^ L) ^ 2 * (2 ^ L) ^ 2 := Nat.mul_le_mul_left _ (Nat.one_le_pow _ _ h2)
    _ ≤ _ := by ring_nf; omega

/-- Counting form: the worlds where the keys differ are at most `n² / |Tag n|` of all worlds. -/
theorem card_keys_ne_mul (n : ℕ) :
    (Finset.univ.filter (fun w : World n => aliceKey w.1 w.2.1 w.2.2 ≠ bobKey w.1 w.2.1 w.2.2)).card
      * Fintype.card (Tag n) ≤ n ^ 2 * Fintype.card (World n) := by
  classical
  have sub : Finset.univ.filter (fun w : World n => aliceKey w.1 w.2.1 w.2.2 ≠ bobKey w.1 w.2.1 w.2.2)
      ⊆ (Finset.univ : Finset (Fin n × Fin n)).biUnion
          (fun p => Finset.univ.filter (collides p.1 p.2)) := by
    intro w hw
    simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hw
    obtain ⟨i, j, h⟩ := collision_of_keys_ne hw
    simp only [Finset.mem_biUnion, Finset.mem_univ, Finset.mem_filter, true_and]
    exact ⟨(i, j), h⟩
  calc _ ≤ ((Finset.univ : Finset (Fin n × Fin n)).biUnion
          (fun p => Finset.univ.filter (collides p.1 p.2))).card * Fintype.card (Tag n) :=
        Nat.mul_le_mul_right _ (Finset.card_le_card sub)
    _ ≤ (∑ p : Fin n × Fin n, (Finset.univ.filter (collides p.1 p.2)).card) *
          Fintype.card (Tag n) := Nat.mul_le_mul_right _ Finset.card_biUnion_le
    _ = ∑ p : Fin n × Fin n, (Finset.univ.filter (collides p.1 p.2)).card *
          Fintype.card (Tag n) := Finset.sum_mul _ _ _
    _ ≤ ∑ _p : Fin n × Fin n, Fintype.card (World n) := by
        refine Finset.sum_le_sum fun p _ => ?_
        rw [← Fintype.card_subtype]
        exact card_collides_mul p.1 p.2
    _ = n ^ 2 * Fintype.card (World n) := by
        simp [Finset.sum_const, Finset.card_univ, Fintype.card_prod, sq]

/-- **Correctness.** Over a uniform table and uniform points for both parties, Alice's and Bob's
keys differ with probability at most `1/2` (in fact at most `n² / 2^(4 log₂(n+1) + 8)`). -/
theorem keys_ne_prob_le (n : ℕ) :
    ((Probability.PMF.uniformOfFintype (World n)).toOuterMeasure
      {w | aliceKey w.1 w.2.1 w.2.2 ≠ bobKey w.1 w.2.1 w.2.2}).toReal ≤ 1 / 2 := by
  classical
  rw [Probability.PMF.toOuterMeasure_uniformOfFintype_toReal,
    div_le_div_iff₀ (by exact_mod_cast Fintype.card_pos) (by norm_num)]
  have hc := card_keys_ne_mul n
  have ht := two_mul_sq_le_card_tag n
  have htp : 0 < Fintype.card (Tag n) := Fintype.card_pos
  simp only [Set.mem_ofPred_eq]
  set K := (Finset.univ.filter (fun w : World n =>
    aliceKey w.1 w.2.1 w.2.2 ≠ bobKey w.1 w.2.1 w.2.2)).card
  have : K * 2 * Fintype.card (Tag n) ≤ 1 * Fintype.card (World n) * Fintype.card (Tag n) := by
    calc K * 2 * Fintype.card (Tag n) = 2 * (K * Fintype.card (Tag n)) := by ring
      _ ≤ 2 * (n ^ 2 * Fintype.card (World n)) := Nat.mul_le_mul_left _ hc
      _ = 2 * n ^ 2 * Fintype.card (World n) := by ring
      _ ≤ Fintype.card (Tag n) * Fintype.card (World n) := Nat.mul_le_mul_right _ ht
      _ = _ := by ring
  exact_mod_cast Nat.le_of_mul_le_mul_right this htp

/-- **Correctness**, with the table and the two parties' points sampled one after the other. -/
theorem keys_ne_prob_le' (n : ℕ) :
    ((do
      let f ← Probability.PMF.uniformOfFintype (Table n)
      let xs ← Probability.PMF.uniformOfFintype (Points n)
      let ys ← Probability.PMF.uniformOfFintype (Points n)
      pure (decide (aliceKey f xs ys ≠ bobKey f xs ys)) : PMF Bool) true).toReal ≤ 1 / 2 := by
  classical
  have e : (do
      let f ← Probability.PMF.uniformOfFintype (Table n)
      let xs ← Probability.PMF.uniformOfFintype (Points n)
      let ys ← Probability.PMF.uniformOfFintype (Points n)
      pure (decide (aliceKey f xs ys ≠ bobKey f xs ys)) : PMF Bool) =
      (Probability.PMF.uniformOfFintype (World n)).map
        (fun w => decide (aliceKey w.1 w.2.1 w.2.2 ≠ bobKey w.1 w.2.1 w.2.2)) := by
    rw [← Probability.PMF.uniformOfFintype_prod, PMF.map_bind]
    refine congrArg _ (funext fun f => ?_)
    rw [← Probability.PMF.uniformOfFintype_prod, PMF.map_bind]
    simp only [PMF.map_bind]
    refine congrArg _ (funext fun xs => ?_)
    simp [Function.comp_def, PMF.map]
  rw [e, ← PMF.toOuterMeasure_apply_singleton, PMF.toOuterMeasure_map_apply]
  convert keys_ne_prob_le n using 3
  ext w; simp

/-! ### Bob's key with an unpublished abort key

A fixed abort key would let an eavesdropper win whenever the parties abort. So on abort Bob outputs
the encoding of his first point `ys 0`, which is never published, while Alice still outputs the
empty word. The keys now differ on every abort as well as on false matches. An abort needs the two
point sets to be disjoint; Alice's points are nearly distinct, so this has probability about
`e⁻¹`, and the total stays below `1/2` from `n = 500` on (`keys_ne_prob_le_abort`). -/

/-- Bob's key on abort: the encoding of his first point (the empty word when `n = 0`). -/
def abortKey {n : ℕ} (ys : Points n) : List Bool :=
  if h : 0 < n then encodePoint (ys ⟨0, h⟩) else []

/-- Bob's key, outputting `abortKey` on abort. -/
def bobKey' {n : ℕ} (f : Table n) (xs ys : Points n) : List Bool :=
  match firstMatch (tagsOf f xs) (tagsOf f ys) with
  | none => abortKey ys
  | some (_, j) => encodePoint (ys j)

theorem firstMatch_eq_none {n : ℕ} {a b : Fin n → List Bool} (h : firstMatch a b = none)
    (i j : Fin n) : a i ≠ b j := by
  have unmapped := List.findSome?_eq_none_iff.mp h j (List.mem_finRange j)
  have no : (List.finRange n).find? (fun i => a i == b j) = none := by simpa using unmapped
  have := List.find?_eq_none.mp no i (List.mem_finRange i)
  simpa using this

/-- The keys differ only if the parties share no point or two distinct points collide. -/
theorem disjoint_or_collision {n : ℕ} {f : Table n} {xs ys : Points n}
    (h : aliceKey f xs ys ≠ bobKey' f xs ys) :
    (∀ i j, xs i ≠ ys j) ∨ ∃ i j, xs i ≠ ys j ∧ f (xs i) = f (ys j) := by
  by_cases hs : ∀ i j, xs i ≠ ys j
  · exact Or.inl hs
  right
  push Not at hs
  obtain ⟨i0, j0, e⟩ := hs
  unfold aliceKey bobKey' at h
  split at h
  · rename_i hm
    exact absurd (by simp [tagsOf, e]) (firstMatch_eq_none hm i0 j0)
  · rename_i i j hm
    exact ⟨i, j, fun e => h (by rw [e]), List.ofFn_injective (firstMatch_spec hm)⟩

/-- The worlds with a collision between distinct points are at most `n² / |Tag n|` of all. -/
theorem card_collision_mul (n : ℕ) :
    (Finset.univ.filter (fun w : World n => ∃ i j, collides i j w)).card
      * Fintype.card (Tag n) ≤ n ^ 2 * Fintype.card (World n) := by
  classical
  have sub : Finset.univ.filter (fun w : World n => ∃ i j, collides i j w)
      ⊆ (Finset.univ : Finset (Fin n × Fin n)).biUnion
          (fun p => Finset.univ.filter (collides p.1 p.2)) := by
    intro w hw
    simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hw
    obtain ⟨i, j, h⟩ := hw
    simp only [Finset.mem_biUnion, Finset.mem_univ, Finset.mem_filter, true_and]
    exact ⟨(i, j), h⟩
  calc _ ≤ ((Finset.univ : Finset (Fin n × Fin n)).biUnion
          (fun p => Finset.univ.filter (collides p.1 p.2))).card * Fintype.card (Tag n) :=
        Nat.mul_le_mul_right _ (Finset.card_le_card sub)
    _ ≤ (∑ p : Fin n × Fin n, (Finset.univ.filter (collides p.1 p.2)).card) *
          Fintype.card (Tag n) := Nat.mul_le_mul_right _ Finset.card_biUnion_le
    _ = ∑ p : Fin n × Fin n, (Finset.univ.filter (collides p.1 p.2)).card *
          Fintype.card (Tag n) := Finset.sum_mul _ _ _
    _ ≤ ∑ _p : Fin n × Fin n, Fintype.card (World n) := by
        refine Finset.sum_le_sum fun p _ => ?_
        rw [← Fintype.card_subtype]
        exact card_collides_mul p.1 p.2
    _ = n ^ 2 * Fintype.card (World n) := by
        simp [Finset.sum_const, Finset.card_univ, Fintype.card_prod, sq]

/-- `64 n² ≤ |Tag n|`. -/
theorem sixty_four_mul_sq_le_card_tag (n : ℕ) : 64 * n ^ 2 ≤ Fintype.card (Tag n) := by
  simp only [Tag, Fintype.card_fun, Fintype.card_fin, Fintype.card_bool]
  have hp := Nat.lt_log2_self (n := n + 1)
  set L := (n + 1).log2
  have h1 : n ≤ 2 * 2 ^ L := by rw [pow_succ] at hp; omega
  have h2 : 1 ≤ 2 ^ L := Nat.one_le_two_pow
  rw [pow_add, Nat.mul_comm 4, pow_mul]
  calc 64 * n ^ 2 ≤ 64 * (2 * 2 ^ L) ^ 2 := Nat.mul_le_mul_left _ (Nat.pow_le_pow_left h1 _)
    _ = 256 * (2 ^ L) ^ 2 * 1 := by ring
    _ ≤ 256 * (2 ^ L) ^ 2 * (2 ^ L) ^ 2 := Nat.mul_le_mul_left _ (Nat.one_le_pow _ _ h2)
    _ = _ := by ring

/-- Bob's choices avoiding Alice's points: `(D - |X|)^n` with `D = n² + 1` and `X` the set of
Alice's points. -/
theorem card_avoid {n : ℕ} (xs : Points n) :
    (Finset.univ.filter (fun ys : Points n => ∀ i j, xs i ≠ ys j)).card =
      (n ^ 2 + 1 - (Finset.univ.image xs).card) ^ n := by
  classical
  let S := Finset.univ.image xs
  let e : {ys : Points n // ∀ i j, xs i ≠ ys j} ≃ (Fin n → {x : Point n // x ∉ S}) :=
    { toFun := fun ys j => ⟨ys.1 j, by simpa [S] using fun i => ys.2 i j⟩
      invFun := fun g => ⟨fun j => (g j).1, fun i j h => (g j).2 (by simp [S, ← h])⟩
      left_inv := fun _ => rfl
      right_inv := fun _ => rfl }
  rw [← Fintype.card_subtype, Fintype.card_congr e, Fintype.card_fun, Fintype.card_fin,
    Fintype.card_subtype, Finset.filter_not, Finset.filter_mem_eq_inter, Finset.univ_inter,
    ← Finset.compl_eq_univ_sdiff, Finset.card_compl, Fintype.card_fin]

/-- The ordered pairs of distinct indices where Alice's points repeat. -/
def repeats {n : ℕ} (xs : Points n) : Finset (Fin n × Fin n) :=
  Finset.univ.filter (fun p => p.1 ≠ p.2 ∧ xs p.1 = xs p.2)

/-- Alice has at least `n - |repeats xs|` distinct points. -/
theorem card_image_add_repeats {n : ℕ} (xs : Points n) :
    n ≤ (Finset.univ.image xs).card + (repeats xs).card := by
  classical
  let B := (repeats xs).image Prod.snd
  have hB : B.card ≤ (repeats xs).card := Finset.card_image_le
  have inj : Set.InjOn xs ↑(Finset.univ \ B) := by
    intro a ha b hb hab
    by_contra hne
    have : b ∈ B := Finset.mem_image.mpr ⟨(a, b), by simp [repeats, hne, hab], rfl⟩
    simp_all
  have hc := Finset.card_image_of_injOn inj
  have hsub : (Finset.univ \ B).image xs ⊆ Finset.univ.image xs :=
    Finset.image_subset_image (Finset.subset_univ _)
  have hsd : (Finset.univ \ B).card = n - B.card := by
    rw [Finset.card_univ_sdiff, Fintype.card_fin]
  have := Finset.card_le_card hsub
  omega

/-- For distinct `i ≠ j`, a repeat `xs i = xs j` has probability `1/D`. -/
theorem card_eq_mul {n : ℕ} {i j : Fin n} (hij : i ≠ j) :
    (Finset.univ.filter (fun xs : Points n => xs i = xs j)).card * (n ^ 2 + 1) ≤
      (n ^ 2 + 1) ^ n := by
  classical
  let g : {xs : Points n // xs i = xs j} × Point n → Points n :=
    fun p => Function.update p.1.1 j p.2
  have inj : Function.Injective g := by
    rintro ⟨⟨xs, hx⟩, v⟩ ⟨⟨ys, hy⟩, w⟩ h
    simp only [g] at h
    have hj := congrFun h j
    have hi := congrFun h i
    simp only [Function.update_self, Function.update_of_ne hij] at hj hi
    subst hj
    have : xs = ys := by
      funext k
      by_cases hk : k = j
      · subst hk; rw [← hx, ← hy, hi]
      · simpa [Function.update_of_ne hk] using congrFun h k
    subst this
    rfl
  have := Fintype.card_le_of_injective g inj
  simpa [Fintype.card_prod, Fintype.card_subtype, Fintype.card_fun] using this

/-- Markov: at most a `1/t` fraction of Alice's choices have `t` or more repeats. -/
theorem card_many_repeats {n : ℕ} (t : ℕ) :
    (Finset.univ.filter (fun xs : Points n => t ≤ (repeats xs).card)).card * t ≤
      (n ^ 2 + 1) ^ n := by
  classical
  set D := n ^ 2 + 1
  have hsum : (∑ xs : Points n, (repeats xs).card) * D ≤ n ^ 2 * D ^ n := by
    have e : ∑ xs : Points n, (repeats xs).card = ∑ p : Fin n × Fin n,
        (Finset.univ.filter (fun xs : Points n => p.1 ≠ p.2 ∧ xs p.1 = xs p.2)).card := by
      simp only [repeats, Finset.card_filter]
      exact Finset.sum_comm
    rw [e, Finset.sum_mul]
    calc _ ≤ ∑ _p : Fin n × Fin n, D ^ n := by
          refine Finset.sum_le_sum fun p _ => ?_
          by_cases hp : p.1 = p.2
          · simp [hp]
          · simpa [hp] using card_eq_mul hp
      _ = _ := by simp [Finset.card_univ, sq]
  have hle : ∑ xs : Points n, (repeats xs).card ≤ D ^ n := by
    have hD : 0 < D := Nat.succ_pos _
    have : n ^ 2 * D ^ n ≤ D ^ n * D := by
      rw [mul_comm]; exact Nat.mul_le_mul_left _ (Nat.le_succ _)
    exact Nat.le_of_mul_le_mul_right (hsum.trans this) hD
  calc _ = (Finset.univ.filter (fun xs : Points n => t ≤ (repeats xs).card)).card • t := by
        rw [smul_eq_mul]
    _ ≤ ∑ xs ∈ Finset.univ.filter (fun xs : Points n => t ≤ (repeats xs).card),
          (repeats xs).card := Finset.card_nsmul_le_sum _ _ _ (fun x hx => by simpa using hx)
    _ ≤ ∑ xs : Points n, (repeats xs).card :=
        Finset.sum_le_sum_of_subset (Finset.filter_subset _ _)
    _ ≤ _ := hle

/-- Disjoint point sets: at most a `1/t + ((D + t - n)/D)^n` fraction of the worlds. -/
theorem card_disjoint_le (n t : ℕ) :
    (Finset.univ.filter (fun w : World n => ∀ i j, w.2.1 i ≠ w.2.2 j)).card ≤
      Fintype.card (Table n) *
        ((Finset.univ.filter (fun xs : Points n => t ≤ (repeats xs).card)).card *
            (n ^ 2 + 1) ^ n + (n ^ 2 + 1) ^ n * (n ^ 2 + 1 + t - n) ^ n) := by
  classical
  set D := n ^ 2 + 1
  have e : (Finset.univ.filter (fun w : World n => ∀ i j, w.2.1 i ≠ w.2.2 j)).card =
      Fintype.card (Table n) * ∑ xs : Points n,
        (Finset.univ.filter (fun ys : Points n => ∀ i j, xs i ≠ ys j)).card := by
    simp only [Finset.card_filter, Fintype.sum_prod_type]
    rw [Finset.sum_const_nat (m := ∑ xs : Points n, ∑ ys : Points n,
      if ∀ i j, xs i ≠ ys j then 1 else 0) (fun _ _ => by congr! 4), Finset.card_univ]
  rw [e]
  refine Nat.mul_le_mul_left _ ?_
  have point : ∀ xs : Points n,
      (Finset.univ.filter (fun ys : Points n => ∀ i j, xs i ≠ ys j)).card ≤
        (if t ≤ (repeats xs).card then D ^ n else 0) + (D + t - n) ^ n := by
    intro xs
    rw [card_avoid]
    have hk := card_image_add_repeats xs
    split_ifs with h
    · exact le_add_right (Nat.pow_le_pow_left (Nat.sub_le _ _) _)
    · exact le_add_left (Nat.pow_le_pow_left (by omega) _)
  refine (Finset.sum_le_sum fun xs _ => point xs).trans (le_of_eq ?_)
  rw [Finset.sum_add_distrib, Finset.sum_ite, Finset.sum_const, Finset.sum_const_zero,
    Finset.sum_const, Finset.card_univ]
  simp [D]

/-- The abort tail: `12 (D + 20 - n)^n ≤ 5 D^n` for `n ≥ 500`, i.e.
`(1 - (n - 20)/D)^n ≤ exp(-0.95) ≤ 5/12`. -/
theorem abort_tail {n : ℕ} (hn : 500 ≤ n) :
    (n ^ 2 + 1 + 20 - n) ^ n * 12 ≤ 5 * (n ^ 2 + 1) ^ n := by
  have hle : n ≤ n ^ 2 + 1 + 20 := by nlinarith
  have key : (((n ^ 2 + 1 + 20 - n : ℕ) : ℝ)) ^ n * 12 ≤ 5 * ((n : ℝ) ^ 2 + 1) ^ n := by
    rw [Nat.cast_sub hle]
    push_cast
    set D : ℝ := (n : ℝ) ^ 2 + 1
    have hD : 0 < D := by positivity
    have hn' : (500 : ℝ) ≤ n := by exact_mod_cast hn
    set a : ℝ := ((n : ℝ) - 20) / D
    have ha0 : 0 ≤ 1 - a := by
      rw [sub_nonneg, div_le_one hD]; nlinarith
    have hsplit : D + 20 - n = D * (1 - a) := by
      simp only [a]; field_simp; ring
    have hpow : (1 - a) ^ n ≤ Real.exp (-(n * a)) := by
      calc (1 - a) ^ n ≤ Real.exp (-a) ^ n :=
            pow_le_pow_left₀ ha0 (by linarith [Real.add_one_le_exp (-a)]) _
        _ = _ := by rw [← Real.exp_nat_mul]; ring_nf
    have hna : 0.95 ≤ n * a := by
      simp only [a]; rw [mul_div_assoc', le_div_iff₀ hD]; nlinarith
    have hexp : Real.exp (-(n * a)) ≤ 5 / 12 := by
      have h1 : 2.40125 ≤ Real.exp 0.95 := by
        have := Real.quadratic_le_exp_of_nonneg (x := 0.95) (by norm_num)
        norm_num at this ⊢; linarith
      calc Real.exp (-(n * a)) ≤ Real.exp (-0.95) := Real.exp_le_exp.mpr (by linarith)
        _ = (Real.exp 0.95)⁻¹ := Real.exp_neg _
        _ ≤ 5 / 12 := by
          rw [inv_le_comm₀ (Real.exp_pos _) (by norm_num)]; norm_num; linarith
    rw [hsplit, mul_pow]
    have hDn : 0 ≤ D ^ n := by positivity
    nlinarith [mul_le_mul_of_nonneg_left (hpow.trans hexp) hDn]
  exact_mod_cast key

/-- Counting form: from `n = 500` on, the keys differ in at most half of the worlds. -/
theorem card_keys_ne_abort {n : ℕ} (hn : 500 ≤ n) :
    (Finset.univ.filter (fun w : World n =>
      aliceKey w.1 w.2.1 w.2.2 ≠ bobKey' w.1 w.2.1 w.2.2)).card * 2 ≤ Fintype.card (World n) := by
  classical
  set A := Finset.univ.filter (fun w : World n => aliceKey w.1 w.2.1 w.2.2 ≠ bobKey' w.1 w.2.1 w.2.2)
  set N := Finset.univ.filter (fun w : World n => ∀ i j, w.2.1 i ≠ w.2.2 j)
  set F := Finset.univ.filter (fun w : World n => ∃ i j, collides i j w)
  set q := (Finset.univ.filter (fun xs : Points n => 20 ≤ (repeats xs).card)).card
  set D := n ^ 2 + 1
  set T := Fintype.card (Table n)
  have hW : Fintype.card (World n) = T * (D ^ n * D ^ n) := by
    simp [World, Fintype.card_prod, T, D]
  have hA : A.card ≤ N.card + F.card := by
    refine (Finset.card_le_card fun w hw => ?_).trans (Finset.card_union_le N F)
    simp only [A, Finset.mem_filter, Finset.mem_univ, true_and] at hw
    rcases disjoint_or_collision hw with h | h
    · exact Finset.mem_union_left _ (by simpa [N] using h)
    · refine Finset.mem_union_right _ ?_
      simp only [F, Finset.mem_filter, Finset.mem_univ, true_and]
      exact h
  have hN := card_disjoint_le n 20
  have hq : q * 20 ≤ D ^ n := card_many_repeats 20
  have hr := abort_tail hn
  have hF : F.card * 64 ≤ Fintype.card (World n) := by
    have h1 := card_collision_mul n
    have h2 := sixty_four_mul_sq_le_card_tag n
    have hpos : 0 < n ^ 2 := by positivity
    refine Nat.le_of_mul_le_mul_right (c := n ^ 2) ?_ hpos
    calc F.card * 64 * n ^ 2 = F.card * (64 * n ^ 2) := by ring
      _ ≤ F.card * Fintype.card (Tag n) := Nat.mul_le_mul_left _ h2
      _ ≤ n ^ 2 * Fintype.card (World n) := h1
      _ = _ := by ring
  have hN' : N.card * 960 ≤ 448 * Fintype.card (World n) := by
    rw [hW]
    calc N.card * 960 ≤ T * (q * D ^ n + D ^ n * (D + 20 - n) ^ n) * 960 :=
          Nat.mul_le_mul_right _ hN
      _ = T * (D ^ n * (q * 20) * 48 + D ^ n * ((D + 20 - n) ^ n * 12) * 80) := by ring
      _ ≤ T * (D ^ n * D ^ n * 48 + D ^ n * (5 * D ^ n) * 80) := by gcongr
      _ = _ := by ring
  omega

/-- The table and the two parties' points, sampled one after the other, are a uniform world. -/
theorem sample_eq_map (n : ℕ) (P : Table n → Points n → Points n → Bool) :
    (do
      let f ← Probability.PMF.uniformOfFintype (Table n)
      let xs ← Probability.PMF.uniformOfFintype (Points n)
      let ys ← Probability.PMF.uniformOfFintype (Points n)
      pure (P f xs ys) : PMF Bool) =
      (Probability.PMF.uniformOfFintype (World n)).map (fun w => P w.1 w.2.1 w.2.2) := by
  rw [← Probability.PMF.uniformOfFintype_prod, PMF.map_bind]
  refine congrArg _ (funext fun f => ?_)
  rw [← Probability.PMF.uniformOfFintype_prod, PMF.map_bind]
  simp only [PMF.map_bind]
  refine congrArg _ (funext fun xs => ?_)
  simp [Function.comp_def, PMF.map]

/-- **Correctness with an unpublished abort key.** For `n ≥ 500`, over a uniform table and uniform
points for both parties, Alice's key and Bob's key (`bobKey'`, his first point on abort) differ
with probability at most `1/2`. -/
theorem keys_ne_prob_le_abort {n : ℕ} (hn : 500 ≤ n) :
    ((do
      let f ← Probability.PMF.uniformOfFintype (Table n)
      let xs ← Probability.PMF.uniformOfFintype (Points n)
      let ys ← Probability.PMF.uniformOfFintype (Points n)
      pure (decide (aliceKey f xs ys ≠ bobKey' f xs ys)) : PMF Bool) true).toReal ≤ 1 / 2 := by
  classical
  rw [sample_eq_map n (fun f xs ys => decide (aliceKey f xs ys ≠ bobKey' f xs ys)),
    ← PMF.toOuterMeasure_apply_singleton, PMF.toOuterMeasure_map_apply,
    Probability.PMF.toOuterMeasure_uniformOfFintype_toReal,
    div_le_div_iff₀ (by exact_mod_cast Fintype.card_pos) (by norm_num)]
  have h := card_keys_ne_abort hn
  have e : (Finset.univ.filter (· ∈ (fun w : World n =>
      decide (aliceKey w.1 w.2.1 w.2.2 ≠ bobKey' w.1 w.2.1 w.2.2)) ⁻¹' {true})) =
      Finset.univ.filter (fun w : World n =>
        aliceKey w.1 w.2.1 w.2.2 ≠ bobKey' w.1 w.2.1 w.2.2) := by
    ext w; simp
  rw [e, one_mul]
  norm_cast

end SigabaNeo.MerklePuzzle
