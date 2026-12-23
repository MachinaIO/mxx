import MxxStd.Foundations.MerklePuzzle
import CslibFrontier.Languages.Probabilistic.RandomOracle
import CslibFrontier.Probability.IID
import Batteries.Tactic.OpenPrivate

/-! # Merkle's puzzle against a lazily sampled random oracle

`MerklePuzzle.lean` answers every query word by the tag of the point it decodes to, so words that
encode no point alias some point. The shared table in `SigabaNeoStd.Foundations.RandomOracle`
gives every distinct word an independent uniform tag, sampled on first query. This file proves the eavesdropper bound `2 (T + 1) / (n² + 1)` for that oracle.

**Models.**
* `fullModel n`: the lazily sampled oracle on all words. Its state is a cache
  `List Bool → Option (Tag n)` (`Cslib.RandomOracle.Cache`), initially empty, updated by
  `Cslib.RandomOracle.answer` with uniform tags (`fullHandle`).
* `lazyModel n`: a uniform table on the encoded points plus a lazy cache for all other words
  (`lazyHandle`). It is the eager completion of `fullModel` on the finitely many point words, so
  both give every search game the same success probability (`full_gain_eq`, by
  `OracleComp.run_interpret_simulation` and `RandomOracle.answer_complete`).

**Games.** `challengeWith fin` is the honest protocol with a finisher `fin` producing the
transcript and the solutions. `game n` (from `MerklePuzzle.lean`) is `challengeWith finish`:
solutions only on a true match. `keyGame n` is `challengeWith finishKey`: the solution is always
Bob's key, his matched point `ys j` on a match (true or false) and his first point `ys 0` on an
abort.

**Proof.** Every bound comes from one counting argument (`fixedCoins_lazy_bound`): it needs only
a `Hidden` point that all solutions decode to, moving with a relabeling of the domain while the
transcript does not. That covers the true match, the false match and the abort alike, so no
collision bound is needed. The eavesdropper's fresh non-point queries are answered from `T` uniform
tags drawn in advance (`run_lazy`); with the coins and those tags fixed, the answers do not depend
on the table or on the honest points, and the relabeling count of `fixedCoins_bound` goes through.

**Main results.** `full_key_gain_bound`, `fullModel_key_hard` (and `full_gain_bound`,
`fullModel_hard` for `game`); the same for `lazyModel` (`lazy_key_gain_bound`,
`lazyModel_key_hard`, `lazy_gain_bound`, `lazyModel_hard`).
-/

namespace SigabaNeo.MerklePuzzle

open Cslib

noncomputable section

open private word decode decode_word key key_of_success transcript_relabel key_relabel relabel
  labels labels_relabel replay matchPair finish
  from MxxStd.Foundations.MerklePuzzle

/-! ### Search games with a hidden point -/

/-- How the challenger turns both parties' points and tags into the transcript and the solutions. -/
abbrev Finisher (n : ℕ) :=
  Points n → Points n → (Fin n → List Bool) → (Fin n → List Bool) → List Bool × Set (List Bool)

/-- The honest protocol with a given finisher. `challengeWith finish = challenge`. -/
noncomputable def challengeWith {n : ℕ} (fin : Finisher n) :
    OracleProgram 1 (List Bool × Set (List Bool)) := do
  let xs ← ProbOracleComp.sample (ProbComp.uniform (Points n))
  let ys ← ProbOracleComp.sample (ProbComp.uniform (Points n))
  let a ← tags xs
  let b ← tags ys
  pure (fin xs ys a b)

/-- The instance of a world. `instWith finish = instanceOf`. -/
def instWith {n : ℕ} (fin : Finisher n) (w : World n) : List Bool × Set (List Bool) :=
  fin w.2.1 w.2.2 (labels w.1 w.2.1) (labels w.1 w.2.2)

/-- A point that every solution decodes to, that moves with a relabeling of the domain while the
transcript does not. This is all the counting argument of `fixedCoins_bound` uses. -/
structure Hidden {n : ℕ} (fin : Finisher n) where
  key : World n → Point n
  key_relabel : ∀ (π : Equiv.Perm (Point n)) w, key (relabel π w) = π (key w)
  transcript_relabel : ∀ (π : Equiv.Perm (Point n)) w,
    (instWith fin (relabel π w)).1 = (instWith fin w).1
  decode_of_mem : ∀ w out, out ∈ (instWith fin w).2 → decode n out = key w

/-- The original game: a true match reveals Bob's point, a false match or an abort nothing. -/
def hiddenFinish {n : ℕ} (hn : 0 < n) : Hidden (n := n) finish where
  key := key hn
  key_relabel := key_relabel hn
  transcript_relabel := transcript_relabel
  decode_of_mem w _ h := key_of_success hn w h

/-- **Bob's key as the solution.** The transcript is the protocol's (Alice's tags, then Bob's
announcement); on a match `(i, j)`, true or false, the solution is Bob's point `ys j`, and on an
abort his first point `ys 0`. -/
def finishKey {n : ℕ} (_xs ys : Points n) (a b : Fin n → List Bool) :
    List Bool × Set (List Bool) :=
  let publicTags := List.ofFn a
  match matchPair a b with
  | none => (encodeTuple ([] :: publicTags), if h : 0 < n then {word (ys ⟨0, h⟩)} else ∅)
  | some (i, j) => (encodeTuple ((true :: word i) :: publicTags), {word (ys j)})

/-- The challenger whose solution is Bob's key. -/
noncomputable def keyChallenge (n : ℕ) : OracleProgram 1 (List Bool × Set (List Bool)) :=
  challengeWith (n := n) finishKey

noncomputable def keyGame (n : ℕ) : OracleGame 1 := .search (keyChallenge n)

/-- Bob's key, as a point. -/
def bobPoint {n : ℕ} (hn : 0 < n) (w : World n) : Point n :=
  match matchPair (labels w.1 w.2.1) (labels w.1 w.2.2) with
  | none => w.2.2 ⟨0, hn⟩
  | some (_, j) => w.2.2 j

def hiddenKey {n : ℕ} (hn : 0 < n) : Hidden (n := n) finishKey where
  key := bobPoint hn
  key_relabel π w := by
    simp only [bobPoint, relabel, labels_relabel]
    split <;> rfl
  transcript_relabel π w := by
    simp only [instWith, finishKey, relabel, labels_relabel]
    split <;> rfl
  decode_of_mem w out h := by
    unfold instWith finishKey at h
    unfold bobPoint
    split at h <;> simp_all [decode_word]

/-! ### The lazily sampled model -/

/-- Answers already sampled for words that are not encoded points. -/
abbrev Cache (n : ℕ) := RandomOracle.Cache (fun _ : List Bool => Tag n)

abbrev LazyState (n : ℕ) := Table n × Cache n

/-- Whether a query word encodes a domain point. -/
def IsPoint (n : ℕ) (w : List Bool) : Prop := word (decode n w) = w

instance (n : ℕ) (w : List Bool) : Decidable (IsPoint n w) :=
  inferInstanceAs (Decidable (_ = _))

/-- Encoded points are answered from the table; every other word gets a lazily sampled tag. -/
noncomputable def lazyHandle (n : ℕ) (q : Fin 1 × List Bool) :
    StateT (LazyState n) PMF (List Bool) := fun s =>
  if IsPoint n q.2 then PMF.pure (List.ofFn (s.1 (decode n q.2)), s)
  else (RandomOracle.answer (fun _ => Probability.PMF.uniformOfFintype (Tag n)) q.2 s.2).map
    fun r => (List.ofFn r.1, (s.1, r.2))

/-- The lazily sampled random oracle: a uniform table on the points, and an initially empty cache
of independent uniform tags for all other words. -/
noncomputable abbrev lazyModel (n : ℕ) : OracleModel 1 where
  State := LazyState n
  initial := (Probability.PMF.uniformOfFintype (Table n)).map (·, fun _ => none)
  handle := lazyHandle n

/-! ### Answering from a presampled tag -/

/-- The answer to `q` when `t` is the tag a fresh non-point word would receive. -/
private def ans {n} (f : Table n) (m : Cache n) (t : Tag n) (q : Fin 1 × List Bool) : List Bool :=
  if IsPoint n q.2 then List.ofFn (f (decode n q.2)) else List.ofFn ((m q.2).getD t)

private def store {n} (m : Cache n) (t : Tag n) (q : Fin 1 × List Bool) : Cache n :=
  if IsPoint n q.2 ∨ (m q.2).isSome then m else Function.update m q.2 (some t)

private theorem lazyHandle_eq {n} (q : Fin 1 × List Bool) (f : Table n) (m : Cache n) :
    lazyHandle n q (f, m) = (Probability.PMF.uniformOfFintype (Tag n)).bind
      fun t => PMF.pure (ans f m t q, (f, store m t q)) := by
  unfold lazyHandle ans store
  by_cases hp : IsPoint n q.2
  · simp [hp, PMF.bind_const]
  · cases h : m q.2 with
    | some u => simp [hp, h, RandomOracle.answer, PMF.bind_const]
    | none =>
      simp [hp, h, RandomOracle.answer, PMF.map, PMF.bind_bind, Function.comp_def]

private abbrev Tree := OracleComp (fun _ : Fin 1 × List Bool => List Bool) (List Bool)

private def fallback (n : ℕ) : Tag n := fun _ => false

/-- The output on fixed presampled tags `vs`, one consumed per query. -/
private noncomputable def outL {n} (f : Table n) : Cache n → List (Tag n) → Tree → List Bool
  | _, _, .pure out => out
  | m, vs, .liftBind q next =>
    outL f (store m (vs.headD (fallback n)) q) vs.tail (next (ans f m (vs.headD (fallback n)) q))

/-- The queried domain points and the final guess, on fixed presampled tags. -/
private noncomputable def candL {n} (f : Table n) : Cache n → List (Tag n) → Tree → List (Point n)
  | _, _, .pure out => [decode n out]
  | m, vs, .liftBind q next => decode n q.2 ::
    candL f (store m (vs.headD (fallback n)) q) vs.tail (next (ans f m (vs.headD (fallback n)) q))

private theorem outL_mem {n} (f : Table n) (m : Cache n) (vs : List (Tag n)) (p : Tree) :
    decode n (outL f m vs p) ∈ candL f m vs p := by
  induction p generalizing m vs with
  | pure a => simp [outL, candL]
  | liftBind q next ih => exact List.mem_cons_of_mem _ (ih _ _ _)

private theorem candL_count {n} (f : Table n) {p : Tree} {b : ℕ}
    (h : p.IsQueryBounded b) (m : Cache n) (vs : List (Tag n)) : (candL f m vs p).length ≤ b + 1 := by
  induction h generalizing m vs with
  | pure a k => change 1 ≤ k+1; omega
  | liftBind q next r _ ih =>
    exact Nat.succ_le_succ (ih _ _ _)

private theorem visitL_swap {n} (f : Table n) (x z : Point n) (m : Cache n) (vs : List (Tag n))
    (p : Tree) (hx : x ∈ candL f m vs p) (hz : z ∉ candL f m vs p) :
    x ∈ candL (f ∘ Equiv.swap x z) m vs p := by
  induction p generalizing m vs with
  | pure a => exact hx
  | liftBind q next ih =>
    simp only [candL, List.mem_cons] at hx hz ⊢
    rcases hx with he | hm
    · exact Or.inl he
    · by_cases he : x = decode n q.2
      · exact Or.inl he
      · have hz' : decode n q.2 ≠ z := fun h => hz (Or.inl h.symm)
        have hq t : ans (f ∘ Equiv.swap x z) m t q = ans f m t q := by
          simp only [ans, Function.comp_apply, Equiv.swap_apply_of_ne_of_ne (Ne.symm he) hz']
        rw [hq]
        exact Or.inr (ih _ _ _ hm (fun h => hz (Or.inr h)))

private theorem successfulL {n} {fin : Finisher n} (H : Hidden fin) (adversary : List Bool → Tree)
    (q : ℕ) (hq : ∀ tr, (adversary tr).IsQueryBounded q) (vs : List (Tag n)) :
    (Finset.univ.filter (fun w : World n =>
      decode n (outL w.1 (fun _ => none) vs (adversary (instWith fin w).1)) = H.key w)).card *
      Fintype.card (Point n) ≤ 2 * (q+1) * Fintype.card (World n) := by
  classical
  let seen (w : World n) :=
    (candL w.1 (fun _ => none) vs (adversary (instWith fin w).1)).toFinset
  let swap (w : World n) (z : Point n) := relabel (Equiv.swap (H.key w) z) w
  have hk w z : H.key (swap w z) = z := by simp [swap, H.key_relabel]
  have undo w z : swap (swap w z) (H.key w) = w := by
    change relabel (Equiv.swap (H.key (swap w z)) (H.key w)) (swap w z) = w
    rw [hk]
    rw [Equiv.swap_comm z (H.key w)]
    dsimp only [swap, relabel, Equiv.symm_swap]
    ext <;> simp [Function.comp_def]
  have visit w z (hx : H.key w ∈ seen w) (hz : z ∉ seen w) : H.key w ∈ seen (swap w z) := by
    simp only [seen, List.mem_toFinset] at hx hz ⊢
    dsimp only [swap]
    rw [H.transcript_relabel]
    simpa only [relabel, Equiv.symm_swap] using visitL_swap _ _ _ _ _ _ hx hz
  apply le_trans _ (count_hits H.key seen swap (q+1)
    (fun w => (List.toFinset_card_le _).trans (candL_count _ (hq _) _ _)) hk undo visit)
  apply Nat.mul_le_mul_right
  apply Finset.card_le_card
  intro w hw
  simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hw ⊢
  exact List.mem_toFinset.mpr (hw ▸ outL_mem _ _ _ _)

open Classical in
/-- Number of successful tables and honest inputs for an attacker on a fixed random tape and fixed
presampled tags for its fresh non-point queries. -/
theorem fixedCoins_lazy_bound {n : ℕ} {fin : Finisher n} (H : Hidden fin) (A : Machine 1)
    (coins : List Bool) (vs : List (Tag n)) :
    (Finset.univ.filter (fun w : World n =>
      outL w.1 (fun _ => none) vs (replay A coins (instWith fin w).1) ∈ (instWith fin w).2)).card *
      (n^2+1) ≤ 2 * (coins.length + 1) * Fintype.card (World n) := by
  classical
  have hq tr : (replay A coins tr).IsQueryBounded coins.length := by
    simpa only [replay, Nat.mul_one] using A.machine.isCostBounded_runCoins
      (fun op bits => OracleComp.query (spec := fun _ : Fin 1 × List Bool => List Bool) (op, bits))
      1 (fun op bits => OracleComp.IsCostBounded.query (cost := fun _ => 1) (op,bits)) coins tr
  have hc := successfulL H (replay A coins) _ hq vs
  rw [Fintype.card_fin] at hc
  apply le_trans _ hc
  apply Nat.mul_le_mul_right
  apply Finset.card_le_card
  intro w hw
  simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hw ⊢
  exact H.decode_of_mem w _ hw

/-! ### Presampling the lazy tags -/

private theorem pmf_pure_eq {α : Type} (a : α) : (pure a : PMF α) = PMF.pure a := rfl

private theorem pmf_bind_eq {α β : Type} (p : PMF α) (f : α → PMF β) : p >>= f = p.bind f := rfl

/-- `K` presampled uniform tags. -/
def tagSamples (n K : ℕ) : PMF (List (Tag n)) :=
  (Probability.PMF.iid (Probability.PMF.uniformOfFintype (Tag n)) K).map List.ofFn

/-- A run with at most `K` queries against the lazy oracle answers like a run on `K` uniform tags
drawn in advance, the `i`-th query using the `i`-th tag if it needs a fresh one. -/
private theorem run_lazy {n} (f : Table n) {p : Tree} {K : ℕ} (hp : p.IsQueryBounded K)
    (m : Cache n) :
    ((OracleComp.interpret (lazyHandle n) p).run (f, m)).map Prod.fst =
      (tagSamples n K).map (fun vs => outL f m vs p) := by
  induction hp generalizing m with
  | pure a k =>
    simp only [OracleComp.run_interpret_pure, pmf_pure_eq, PMF.pure_map]
    exact (PMF.map_const _ _).symm
  | liftBind q next r _ ih =>
    have hr (vs : List (Tag n)) : outL f m vs (OracleComp.query q >>= next) = outL f
        (store m (vs.headD (fallback n)) q) vs.tail (next (ans f m (vs.headD (fallback n)) q)) := rfl
    simp only [hr]
    rw [OracleComp.run_interpret_bind, OracleComp.run_interpret_query, lazyHandle_eq]
    simp only [pmf_bind_eq, PMF.bind_bind, PMF.pure_bind, PMF.map_bind]
    simp only [tagSamples, Probability.PMF.iid, pmf_bind_eq, PMF.map_bind, PMF.map_comp,
      Function.comp_def, List.ofFn_succ, Fin.cons_zero, Fin.cons_succ, List.headD_cons,
      List.tail_cons]
    refine congrArg (PMF.bind _) (funext fun t => ?_)
    rw [ih]
    simp only [tagSamples, PMF.map_comp, Function.comp_def]

private theorem lazy_machine_law {n} (f : Table n) (m : Cache n) (A : Machine 1)
    (input : List Bool) :
    (A.runWith (lazyHandle n) input (f, m)).map Prod.fst =
      (BitString.uniformList A.time).bind fun coins =>
        (tagSamples n coins.length).map fun vs => outL f m vs (replay A coins input) := by
  let sumH := OracleComp.sumHandler (fun k => StateT.lift (ProbComp.unifOracle k)) (lazyHandle n)
  let coin : OracleProgram 1 Bool := ProbOracleComp.sample (ProbComp.uniform Bool)
  let query : Fin 1 → List Bool → OracleProgram 1 (List Bool) :=
    fun op bits => ProbOracleComp.query (op,bits)
  have hc (s : LazyState n) : (OracleComp.interpret sumH coin).run s =
      (Probability.PMF.uniformOfFintype Bool).map (fun bit => (bit, s)) := by
    rw [ProbOracleComp.run_interpret_sample, ProbComp.eval_uniform]
  have law := A.machine.run_interpret_runConfigFrom_eq_coins coin query sumH hc A.time
    (A.machine.initialConfig input) (f, m)
  have hq coins : (replay A coins input).IsQueryBounded coins.length := by
    simpa only [replay, Nat.mul_one] using A.machine.isCostBounded_runCoins
      (fun op bits => OracleComp.query (spec := fun _ : Fin 1 × List Bool => List Bool) (op, bits))
      1 (fun op bits => OracleComp.IsCostBounded.query (cost := fun _ => 1) (op,bits)) coins input
  have liftReplay coins : OracleComp.interpret (fun q => ProbOracleComp.query q)
      (replay A coins input) = A.machine.runCoins query coins input := by
    simp only [replay, Turing.MultiTapePTM.interpret_runCoins, OracleComp.interpret_query, query]
  have fixed coins : ((OracleComp.interpret sumH (A.machine.runCoins query coins input)).run
      (f, m)).map Prod.fst = (tagSamples n coins.length).map
        (fun vs => outL f m vs (replay A coins input)) := by
    rw [← liftReplay, OracleComp.interpret_interpret]
    simp only [sumH, ProbOracleComp.interpret_query]
    exact run_lazy f (hq coins) m
  unfold Machine.runWith ProbOracleComp.runWith OracleComp.runWith
  change ((OracleComp.interpret sumH (A.machine.run coin query A.time input)).run (f, m)).map
    Prod.fst = _
  simp only [Turing.MultiTapePTM.run, Turing.MultiTapePTM.runFrom, OracleComp.run_interpret_map,
    law, PMF.monad_map_eq_map, PMF.map_comp, PMF.map_bind]
  refine congrArg (PMF.bind _) (funext fun coins => ?_)
  have h := fixed coins
  simp only [Turing.MultiTapePTM.runCoins, Turing.MultiTapePTM.runFromCoins,
    OracleComp.run_interpret_map, PMF.monad_map_eq_map, PMF.map_comp] at h
  exact h

/-! ### The challenger against the lazy oracle -/

private theorem runWith_pi_query {σ : Type} (H : Fin 1 × List Bool → StateT σ PMF (List Bool))
    (s : σ) : ∀ {k : ℕ} (qs : Fin k → Fin 1 × List Bool) (O : Fin k → List Bool),
    (∀ i, H (qs i) s = PMF.pure (O i, s)) →
    ProbOracleComp.runWith H (OracleComp.pi fun i =>
      ProbOracleComp.query (spec := fun _ : Fin 1 × List Bool => List Bool) (qs i)) s =
      PMF.pure (O, s)
  | 0, _, O, _ => by
    rw [OracleComp.pi_zero, ProbOracleComp.runWith_pure]
    congr 2
    funext i
    exact i.elim0
  | k+1, qs, O, h => by
    rw [OracleComp.pi_succ, ProbOracleComp.runWith_bind, ProbOracleComp.runWith_query, h 0,
      PMF.pure_bind, ProbOracleComp.runWith_map,
      runWith_pi_query H s (fun i => qs i.succ) (fun i => O i.succ) (fun i => h i.succ),
      PMF.pure_map]
    show PMF.pure (Fin.cons (O 0) (fun i => O i.succ), s) = PMF.pure (O, s)
    congr 2
    funext i
    exact Fin.cases rfl (fun _ => rfl) i

private theorem lazyHandle_point {n} (x : Point n) (s : LazyState n) :
    lazyHandle n (0, word x) s = PMF.pure (List.ofFn (s.1 x), s) := by
  have hp : IsPoint n (word x) := by simp only [IsPoint, decode_word]
  simp only [lazyHandle, hp, ite_true, decode_word]

/-- The honest parties query only encoded points, so they leave the cache untouched. -/
private theorem challenge_lazy {n} (fin : Finisher n) (f : Table n) (m : Cache n) :
    ProbOracleComp.runWith (lazyHandle n) (challengeWith fin) (f, m) =
    (Probability.PMF.uniformOfFintype (Points n)).bind fun x =>
      (Probability.PMF.uniformOfFintype (Points n)).map fun y => (instWith fin (f,x,y), (f, m)) := by
  have ht (xs : Points n) : ProbOracleComp.runWith (lazyHandle n) (tags xs) (f, m) =
      PMF.pure (labels f xs, (f, m)) :=
    runWith_pi_query _ _ _ _ (fun i => lazyHandle_point (xs i) (f, m))
  simp only [challengeWith, ProbOracleComp.runWith_bind, ProbOracleComp.runWith_sample,
    ProbComp.eval_uniform, PMF.bind_map, Function.comp_def, ht, PMF.pure_bind,
    ProbOracleComp.runWith_pure]
  rfl

/-! ### The success probability -/

open Classical in
private def successL {n} (fin : Finisher n) (A : Machine 1) (coins : List Bool)
    (vs : List (Tag n)) (w : World n) : Bool :=
  decide (outL w.1 (fun _ => none) vs (replay A coins (instWith fin w).1) ∈ (instWith fin w).2)

/-- The coins of the eavesdropper together with its presampled tags. -/
private def coinsAndTags (n : ℕ) (A : Machine 1) : PMF (List Bool × List (Tag n)) :=
  (BitString.uniformList A.time).bind fun coins =>
    (tagSamples n coins.length).map fun vs => (coins, vs)

private theorem bind_coinsAndTags {n β} (A : Machine 1)
    (k : List Bool → List (Tag n) → β) :
    ((BitString.uniformList A.time).bind fun c => (tagSamples n c.length).map (k c)) =
      (coinsAndTags n A).bind fun cv => PMF.pure (k cv.1 cv.2) := by
  simp only [coinsAndTags, PMF.bind_bind]
  congr 1
  funext c
  rw [PMF.bind_map]
  rfl

private theorem bind_comm3 {α β γ δ ε : Type} (μ₁ : PMF α) (μ₂ : PMF β) (μ₃ : PMF γ)
    (D : PMF δ) (k : α → β → γ → δ → PMF ε) :
    (μ₁.bind fun a => μ₂.bind fun b => μ₃.bind fun c => D.bind fun d => k a b c d) =
      D.bind fun d => μ₁.bind fun a => μ₂.bind fun b => μ₃.bind fun c => k a b c d := by
  have h3 a b : (μ₃.bind fun c => D.bind fun d => k a b c d) =
      D.bind fun d => μ₃.bind fun c => k a b c d := PMF.bind_comm _ _ _
  simp only [h3]
  have h2 a : (μ₂.bind fun b => D.bind fun d => μ₃.bind fun c => k a b c d) =
      D.bind fun d => μ₂.bind fun b => μ₃.bind fun c => k a b c d := PMF.bind_comm _ _ _
  simp only [h2]
  exact PMF.bind_comm _ _ _

private theorem lazy_gain_law {n : ℕ} (fin : Finisher n) (A : Machine 1) :
    (OracleGame.search (challengeWith fin)).gain (lazyModel n) A =
      (((coinsAndTags n A).bind fun cv =>
        (Probability.PMF.uniformOfFintype (World n)).map (successL fin A cv.1 cv.2)) true).toReal := by
  classical
  unfold OracleGame.gain
  change ((_root_.PMF.bind ((Probability.PMF.uniformOfFintype (Table n)).map
      (·, fun _ => none)) (fun s =>
    (ProbOracleComp.runWith (lazyHandle n) (challengeWith fin) s).bind (fun z =>
      (A.runWith (lazyHandle n) z.1.1 z.2).bind
        (fun out => PMF.pure (decide (out.1 ∈ z.1.2)))))) true).toReal = _
  congr 2
  have hout (f : Table n) (z : List Bool × Set (List Bool)) :
      ((A.runWith (lazyHandle n) z.1 (f, fun _ => none)).bind
        fun out => PMF.pure (decide (out.1 ∈ z.2))) =
      (BitString.uniformList A.time).bind fun coins => (tagSamples n coins.length).map fun vs =>
        decide (outL f (fun _ => none) vs (replay A coins z.1) ∈ z.2) := by
    have h := congrArg (PMF.map fun out => decide (out ∈ z.2)) (lazy_machine_law f
      (fun _ => none) A z.1)
    simp only [PMF.map_comp, PMF.map_bind, Function.comp_def] at h
    rw [← h]
    rfl
  simp only [PMF.bind_map, Function.comp_def, challenge_lazy, PMF.bind_bind, hout,
    bind_coinsAndTags]
  rw [bind_comm3]
  rw [← Probability.PMF.uniformOfFintype_prod (Table n) (Points n × Points n),
    ← Probability.PMF.uniformOfFintype_prod (Points n) (Points n)]
  simp only [PMF.map_bind, PMF.map_comp, Function.comp_def]
  rfl

/-- Any clocked randomized machine's success probability against the lazily sampled oracle, in a
search game whose solutions all decode to a hidden point. -/
theorem lazy_gain_bound_with {n : ℕ} {fin : Finisher n} (H : Hidden fin) (A : Machine 1) :
    (OracleGame.search (challengeWith fin)).gain (lazyModel n) A ≤
      (2 * (A.time + 1) : ℝ) / (n^2 + 1) := by
  classical
  let B : ℝ := 2 * (A.time + 1) / (n^2+1)
  have hB : 0 ≤ B := by dsimp [B]; positivity
  rw [lazy_gain_law]
  change _ ≤ B
  rw [← ENNReal.toReal_ofReal hB]
  apply ENNReal.toReal_mono ENNReal.ofReal_ne_top
  apply Probability.PMF.bind_apply_le_on_support
  intro cv hc
  have hl : cv.1.length = A.time := by
    obtain ⟨coins, hcoins, hv⟩ := (PMF.mem_support_bind_iff _ _ _).mp hc
    obtain ⟨vs, _, rfl⟩ := (PMF.mem_support_map_iff _ _ _).mp hv
    exact BitString.length_of_mem_support_uniformList hcoins
  apply (ENNReal.toReal_le_toReal (PMF.apply_ne_top _ _) ENNReal.ofReal_ne_top).mp
  rw [ENNReal.toReal_ofReal hB]
  rw [← PMF.toOuterMeasure_apply_singleton, PMF.toOuterMeasure_map_apply,
    Probability.PMF.toOuterMeasure_uniformOfFintype_toReal]
  have h := fixedCoins_lazy_bound H A cv.1 cv.2
  rw [hl] at h
  have den : 0 < (Fintype.card (World n) : ℝ) := by exact_mod_cast Fintype.card_pos
  dsimp [B]
  rw [div_le_div_iff₀ den (by positivity)]
  simp only [Set.mem_preimage, Set.mem_singleton_iff, successL, decide_eq_true_eq]
  exact_mod_cast h

open Filter Topology in
/-- A gain bounded by `2 (T + 1) / (n² + 1)` gives quadratic cost per unit success. -/
theorem hard_of_bound (gain : ℕ → Machine 1 → ℝ) (nonneg : ∀ n A, 0 ≤ gain n A)
    (bound : ∀ n, 0 < n → ∀ A : Machine 1, gain n A ≤ (2 * (A.time + 1) : ℝ) / (n^2 + 1)) :
    HardGame gain (.polynomial 2 (by decide)) := by
  intro ε hε
  have limit := ((tendsto_rpow_atTop hε).comp
    (tendsto_natCast_atTop_atTop (R := ℝ))).eventually_ge_atTop 4
  filter_upwards [limit, eventually_gt_atTop (0 : ℕ)] with n hn hn0
  intro A
  have hp : 0 < (n : ℝ) := by exact_mod_cast hn0
  have clock : A.time ≤ A.cost := Nat.le_add_right ..
  have one := A.one_le_cost
  have h := (le_div_iff₀ (by positivity)).mp (bound n hn0 A)
  have hg := nonneg n A
  have finite : gain n A * (n : ℝ)^2 ≤ 4 * A.cost := by
    have h1 : (A.time : ℝ) ≤ A.cost := by exact_mod_cast clock
    have h2 : (1 : ℝ) ≤ A.cost := by exact_mod_cast one
    linarith
  have hfactor : (4 : ℝ) ≤ (n : ℝ)^ε := hn
  have hscale : (Growth.polynomial 2 (by decide)).bound (-ε) n = (n : ℝ)^2 / (n : ℝ)^ε := by
    simp only [Growth.bound, Growth.polynomial, Growth.scale, Rat.cast_zero, Rat.cast_one,
      Real.rpow_zero, Real.rpow_one, one_mul, Rat.cast_ofNat]
    rw [mul_comm, Real.rpow_mul (by norm_num), Real.rpow_logb (by norm_num) (by norm_num) hp,
      ← sub_eq_add_neg, Real.rpow_sub hp, Real.rpow_two]
  rw [hscale, div_mul_eq_mul_div, div_le_iff₀ (Real.rpow_pos_of_pos hp _), mul_comm]
  exact finite.trans (by simpa only [mul_comm] using
    mul_le_mul_of_nonneg_right hfactor (Nat.cast_nonneg A.cost))

theorem lazy_gain_nonneg {n : ℕ} (fin : Finisher n) (A : Machine 1) :
    0 ≤ (OracleGame.search (challengeWith fin)).gain (lazyModel n) A := by
  rw [lazy_gain_law]; positivity

/-! ### The two games against the split lazy model -/

theorem lazy_gain_bound {n : ℕ} (hn : 0 < n) (A : Machine 1) :
    (game n).gain (lazyModel n) A ≤ (2 * (A.time + 1) : ℝ) / (n^2 + 1) :=
  lazy_gain_bound_with (hiddenFinish hn) A

theorem lazyModel_hard :
    HardGame (fun n => (game n).gain (lazyModel n)) (.polynomial 2 (by decide)) :=
  hard_of_bound _ (fun n A => lazy_gain_nonneg (n := n) finish A) (fun _ hn A => lazy_gain_bound hn A)

theorem lazy_key_gain_bound {n : ℕ} (hn : 0 < n) (A : Machine 1) :
    (keyGame n).gain (lazyModel n) A ≤ (2 * (A.time + 1) : ℝ) / (n^2 + 1) :=
  lazy_gain_bound_with (hiddenKey hn) A

theorem lazyModel_key_hard :
    HardGame (fun n => (keyGame n).gain (lazyModel n)) (.polynomial 2 (by decide)) :=
  hard_of_bound _ (fun n A => lazy_gain_nonneg (n := n) finishKey A)
    (fun _ hn A => lazy_key_gain_bound hn A)

/-! ### The fully lazy oracle

Every distinct word, encoded point or not, gets an independent uniform tag on first query. The
split model `lazyModel` is its partial eager completion on the encoded points (`relate`), so the
two give every search game the same success probability (`full_gain_eq`). -/

/-- Answer every word from the cache, sampling a fresh uniform tag on a miss. -/
noncomputable def fullHandle (n : ℕ) (q : Fin 1 × List Bool) : StateT (Cache n) PMF (List Bool) :=
  fun C => (RandomOracle.answer (fun _ => Probability.PMF.uniformOfFintype (Tag n)) q.2 C).map
    fun r => (List.ofFn r.1, r.2)

/-- The lazily sampled random oracle on all words, from the empty cache. -/
noncomputable abbrev fullModel (n : ℕ) : OracleModel 1 where
  State := Cache n
  initial := PMF.pure fun _ => none
  handle := fullHandle n

private abbrev unifTag (n : ℕ) : Point n → PMF (Tag n) :=
  fun _ => Probability.PMF.uniformOfFintype (Tag n)

private def pointPart {n} (C : Cache n) : RandomOracle.Cache (fun _ : Point n => Tag n) :=
  fun x => C (word x)

private def nonPoint {n} (C : Cache n) : Cache n := fun w => if IsPoint n w then none else C w

/-- Complete the cache eagerly on the encoded points; keep the rest lazy. -/
private def relate {n} (C : Cache n) : PMF (LazyState n) :=
  (RandomOracle.complete (unifTag n) (pointPart C)).map fun f => (f, nonPoint C)

private theorem word_injective {n} : Function.Injective (word : Point n → List Bool) :=
  fun x y h => by rw [← decode_word x, h, decode_word]

private theorem isPoint_word {n} (x : Point n) : IsPoint n (word x) := by
  simp only [IsPoint, decode_word]

private theorem word_ne_of_not_isPoint {n} {w : List Bool} (hw : ¬IsPoint n w) (x : Point n) :
    word x ≠ w := fun h => hw (h ▸ isPoint_word x)

private theorem pointPart_update_point {n} (C : Cache n) (x : Point n) (v : Option (Tag n)) :
    pointPart (Function.update C (word x) v) = Function.update (pointPart C) x v := by
  funext y
  by_cases h : y = x
  · subst h; simp [pointPart]
  · simp [pointPart, Function.update_of_ne h, Function.update_of_ne (word_injective.ne h)]

private theorem nonPoint_update_point {n} (C : Cache n) (x : Point n) (v : Option (Tag n)) :
    nonPoint (Function.update C (word x) v) = nonPoint C := by
  funext w
  by_cases hw : IsPoint n w
  · simp [nonPoint, hw]
  · simp [nonPoint, hw, Function.update_of_ne (word_ne_of_not_isPoint hw x).symm]

private theorem pointPart_update_nonPoint {n} (C : Cache n) {w : List Bool} (hw : ¬IsPoint n w)
    (v : Option (Tag n)) : pointPart (Function.update C w v) = pointPart C := by
  funext y
  simp [pointPart, Function.update_of_ne (word_ne_of_not_isPoint hw y)]

private theorem nonPoint_update_nonPoint {n} (C : Cache n) {w : List Bool} (hw : ¬IsPoint n w)
    (v : Option (Tag n)) :
    nonPoint (Function.update C w v) = Function.update (nonPoint C) w v := by
  funext u
  by_cases hu : u = w
  · subst hu; simp [nonPoint, hw]
  · by_cases hp : IsPoint n u <;> simp [nonPoint, hp, Function.update_of_ne hu]

private theorem relate_empty (n : ℕ) : relate (n := n) (fun _ => none) = (lazyModel n).initial := by
  have hn : nonPoint (n := n) (fun _ => none) = fun _ => none := by
    funext w; by_cases hw : IsPoint n w <;> simp [nonPoint, hw]
  have hc : RandomOracle.complete (unifTag n) (pointPart (n := n) fun _ => none) =
      Probability.PMF.uniformOfFintype (Table n) := by
    change RandomOracle.complete (unifTag n) (fun _ => none) = _
    rw [RandomOracle.complete_empty]
    exact Probability.PMF.pi_uniformOfFintype
  simp only [relate, hn, hc]

private theorem answer_support {n} (Cp : RandomOracle.Cache (fun _ : Point n => Tag n)) (x : Point n)
    (r : Tag n × RandomOracle.Cache (fun _ : Point n => Tag n))
    (hr : r ∈ (RandomOracle.answer (unifTag n) x Cp).support) :
    r.2 = Function.update Cp x (some r.1) := by
  cases h : Cp x with
  | some v =>
    rw [RandomOracle.answer_of_some _ _ _ _ h, PMF.mem_support_pure_iff] at hr
    subst hr
    exact (Function.update_eq_self_iff.mpr h.symm).symm
  | none =>
    rw [RandomOracle.answer_of_none _ _ _ h, PMF.mem_support_map_iff] at hr
    obtain ⟨v, _, rfl⟩ := hr
    rfl

private theorem step_point {n} (q : Fin 1 × List Bool) (hq : IsPoint n q.2) (C : Cache n) :
    (fullHandle n q C).bind (fun r => (relate r.2).map (r.1, ·)) =
      (relate C).bind (lazyHandle n q) := by
  set x := decode n q.2
  have hx : word x = q.2 := hq
  set Cp := pointPart C
  have hfull : fullHandle n q C = (RandomOracle.answer (unifTag n) x Cp).map
      fun r => (List.ofFn r.1, Function.update C q.2 (some r.1)) := by
    unfold fullHandle
    have hCx : C q.2 = Cp x := by show C q.2 = C (word x); rw [hx]
    cases h : Cp x with
    | some v =>
      rw [RandomOracle.answer_of_some _ _ _ _ (hCx.trans h), RandomOracle.answer_of_some _ _ _ _ h]
      rw [PMF.pure_map, PMF.pure_map,
        (Function.update_eq_self_iff (f := C) (a := q.2)).mpr (hCx.trans h).symm]
    | none =>
      rw [RandomOracle.answer_of_none _ _ _ (hCx.trans h), RandomOracle.answer_of_none _ _ _ h]
      simp only [PMF.map_comp, Function.comp_def]
  have hac := RandomOracle.answer_complete (unifTag n) Cp x
  simp only [pmf_bind_eq] at hac
  have hlhs : (fullHandle n q C).bind (fun r => (relate r.2).map (r.1, ·)) =
      (((RandomOracle.answer (unifTag n) x Cp).bind fun r =>
        (RandomOracle.complete (unifTag n) r.2).map (r.1, ·)).map
          fun p => (List.ofFn p.1, (p.2, nonPoint C))) := by
    rw [hfull, PMF.bind_map, PMF.map_bind]
    apply Probability.PMF.bind_congr_on_support
    intro r hr
    simp only [Function.comp_apply, relate, PMF.map_comp, Function.comp_def]
    rw [← hx, pointPart_update_point, nonPoint_update_point, ← answer_support Cp x r hr]
  have hac' : ((RandomOracle.answer (unifTag n) x Cp).bind fun r =>
      (RandomOracle.complete (unifTag n) r.2).map (r.1, ·)) =
      (RandomOracle.complete (unifTag n) Cp).map (fun table => (table x, table)) := by
    rw [← hac]
  rw [hlhs, hac', PMF.map_comp]
  simp only [relate, PMF.bind_map, Function.comp_def, lazyHandle, hq, ite_true]
  rfl

private theorem step_nonPoint {n} (q : Fin 1 × List Bool) (hq : ¬IsPoint n q.2) (C : Cache n) :
    (fullHandle n q C).bind (fun r => (relate r.2).map (r.1, ·)) =
      (relate C).bind (lazyHandle n q) := by
  have hnp : nonPoint C q.2 = C q.2 := by simp [nonPoint, hq]
  unfold fullHandle
  simp only [relate, PMF.bind_map, Function.comp_def, lazyHandle, hq, ite_false]
  cases h : C q.2 with
  | some v =>
    rw [RandomOracle.answer_of_some _ _ _ _ h,
      RandomOracle.answer_of_some _ _ _ _ (hnp.trans h)]
    simp only [PMF.pure_map, PMF.pure_bind, PMF.map_comp, Function.comp_def]
    rfl
  | none =>
    rw [RandomOracle.answer_of_none _ _ _ h,
      RandomOracle.answer_of_none _ _ _ (hnp.trans h)]
    simp only [PMF.map_comp, Function.comp_def, PMF.bind_map, pointPart_update_nonPoint C hq,
      nonPoint_update_nonPoint C hq]
    simp only [PMF.map]
    rw [PMF.bind_comm]
    rfl

private theorem step {n} (q : ℕ ⊕ (Fin 1 × List Bool)) (C : Cache n) :
    (OracleComp.sumHandler (fun k => StateT.lift (ProbComp.unifOracle k)) (fullHandle n) q C).bind
      (fun r => (relate r.2).map (r.1, ·)) =
    (relate C).bind (OracleComp.sumHandler (fun k => StateT.lift (ProbComp.unifOracle k))
      (lazyHandle n) q) := by
  cases q with
  | inl k =>
    change ((ProbComp.unifOracle k) >>= fun a => pure (a, C)).bind _ =
      (relate C).bind fun s => (ProbComp.unifOracle k) >>= fun a => pure (a, s)
    simp only [pmf_bind_eq, pmf_pure_eq, PMF.bind_bind, PMF.pure_bind]
    simp only [PMF.map]
    exact PMF.bind_comm _ _ _
  | inr q =>
    change (fullHandle n q C).bind _ = (relate C).bind (lazyHandle n q)
    by_cases hq : IsPoint n q.2
    · exact step_point q hq C
    · exact step_nonPoint q hq C

open Classical in
/-- A search game's success probability is the law of one combined program. -/
private theorem gain_eq_run (O : OracleModel 1)
    (p : OracleProgram 1 (List Bool × Set (List Bool))) (A : Machine 1) :
    (OracleGame.search p).gain O A =
      ((O.initial.bind fun s => (ProbOracleComp.runWith O.handle (do
        let z ← p
        let out ← A.machine.runOracle A.time z.1
        pure (decide (out ∈ z.2))) s).map Prod.fst) true).toReal := by
  classical
  unfold OracleGame.gain
  change ((O.initial.bind (fun s =>
    (ProbOracleComp.runWith O.handle p s).bind (fun z =>
      (A.runWith O.handle z.1.1 z.2).bind (fun out => PMF.pure (decide (out.1 ∈ z.1.2)))))) true).toReal
    = _
  congr 3
  funext s
  simp only [ProbOracleComp.runWith_bind, ProbOracleComp.runWith_pure, PMF.map_bind,
    PMF.pure_map, Machine.runWith]

open Classical in
/-- **The fully lazy oracle and the split model are indistinguishable** in every search game. -/
theorem full_gain_eq {n : ℕ} (p : OracleProgram 1 (List Bool × Set (List Bool)))
    (A : Machine 1) :
    (OracleGame.search p).gain (fullModel n) A = (OracleGame.search p).gain (lazyModel n) A := by
  rw [gain_eq_run, gain_eq_run]
  congr 2
  set P : OracleProgram 1 Bool := do
    let z ← p
    let out ← A.machine.runOracle A.time z.1
    pure (decide (out ∈ z.2))
  have sim := OracleComp.run_interpret_simulation
    (OracleComp.sumHandler (fun k => StateT.lift (ProbComp.unifOracle k)) (fullHandle n))
    (OracleComp.sumHandler (fun k => StateT.lift (ProbComp.unifOracle k)) (lazyHandle n))
    relate (fun q C => step q C) P (fun _ => none)
  have h := congrArg (PMF.map Prod.fst) sim
  have hl (a : Bool × Cache n) : PMF.map (fun _ => a.1) (relate a.2) = PMF.pure a.1 :=
    PMF.map_const _ _
  simp only [PMF.map_bind, PMF.map_comp, Function.comp_def, hl] at h
  rw [relate_empty] at h
  rw [PMF.pure_bind]
  unfold ProbOracleComp.runWith OracleComp.runWith
  rw [← h]
  rw [PMF.map, PMF.bind]
  rfl

/-! ### The fully lazy oracle: final bounds -/

theorem full_key_gain_bound {n : ℕ} (hn : 0 < n) (A : Machine 1) :
    (keyGame n).gain (fullModel n) A ≤ (2 * (A.time + 1) : ℝ) / (n^2 + 1) := by
  rw [keyGame, full_gain_eq]; exact lazy_key_gain_bound hn A

/-- **Security against a lazily sampled random oracle on all words.** Recovering Bob's key (his
matched point, or his first point on an abort) costs `≳ n²` per unit success. -/
theorem fullModel_key_hard :
    HardGame (fun n => (keyGame n).gain (fullModel n)) (.polynomial 2 (by decide)) :=
  hard_of_bound _ (fun n A => by rw [keyGame, full_gain_eq]; exact lazy_gain_nonneg finishKey A)
    (fun _ hn A => full_key_gain_bound hn A)

theorem full_gain_bound {n : ℕ} (hn : 0 < n) (A : Machine 1) :
    (game n).gain (fullModel n) A ≤ (2 * (A.time + 1) : ℝ) / (n^2 + 1) := by
  rw [game, full_gain_eq]; exact lazy_gain_bound hn A

theorem fullModel_hard :
    HardGame (fun n => (game n).gain (fullModel n)) (.polynomial 2 (by decide)) :=
  hard_of_bound _ (fun n A => by rw [game, full_gain_eq]; exact lazy_gain_nonneg (n := n) finish A)
    (fun _ hn A => full_gain_bound hn A)

/-! ### Randomized adversary programs

The counting argument for any adversary program (not only a `Machine 1`) whose run, against every
stateful oracle, averages over coins `c ~ D` the runs of a fixed query tree `t c x` with at most
`q` queries. -/

open Classical in
/-- The search game as one program: the challenger, an adversary program on the transcript, and
the check of its output. -/
noncomputable def searchProg {n : ℕ} (fin : Finisher n)
    (adv : List Bool → OracleProgram 1 (List Bool)) : OracleProgram 1 Bool := do
  let z ← challengeWith fin
  let out ← adv z.1
  pure (decide (out ∈ z.2))

/-- The fully lazy oracle and the split model give every program the same output law. -/
theorem full_prog_eq {n : ℕ} (P : OracleProgram 1 Bool) :
    (ProbOracleComp.runWith (fullHandle n) P (fun _ => none)).map Prod.fst =
      (lazyModel n).initial.bind fun s =>
        (ProbOracleComp.runWith (lazyHandle n) P s).map Prod.fst := by
  have sim := OracleComp.run_interpret_simulation
    (OracleComp.sumHandler (fun k => StateT.lift (ProbComp.unifOracle k)) (fullHandle n))
    (OracleComp.sumHandler (fun k => StateT.lift (ProbComp.unifOracle k)) (lazyHandle n))
    relate (fun q C => step q C) P (fun _ => none)
  have h := congrArg (PMF.map Prod.fst) sim
  have hl (a : Bool × Cache n) : PMF.map (fun _ => a.1) (relate a.2) = PMF.pure a.1 :=
    PMF.map_const _ _
  simp only [PMF.map_bind, PMF.map_comp, Function.comp_def, hl] at h
  rw [relate_empty] at h
  unfold ProbOracleComp.runWith OracleComp.runWith
  rw [← h]
  rw [PMF.map, PMF.bind]
  rfl

open Classical in
private theorem lazy_prog_law {n : ℕ} (fin : Finisher n) {C : Type} (D : PMF C)
    (t : C → List Bool → Tree) (q : ℕ) (hq : ∀ c ∈ D.support, ∀ x, (t c x).IsQueryBounded q)
    (adv : List Bool → OracleProgram 1 (List Bool))
    (hdec : ∀ (σ : Type) (oracle : Fin 1 × List Bool → StateT σ PMF (List Bool)) x s,
      ProbOracleComp.runWith oracle (adv x) s =
        D.bind fun c => (OracleComp.interpret oracle (t c x)).run s) (f : Table n) :
    (ProbOracleComp.runWith (lazyHandle n) (searchProg fin adv) (f, fun _ => none)).map
        Prod.fst =
      (Probability.PMF.uniformOfFintype (Points n)).bind fun x =>
        (Probability.PMF.uniformOfFintype (Points n)).bind fun y =>
          D.bind fun c => (tagSamples n q).map fun vs =>
            decide (outL f (fun _ => none) vs (t c (instWith fin (f, x, y)).1) ∈
              (instWith fin (f, x, y)).2) := by
  classical
  unfold searchProg
  simp only [ProbOracleComp.runWith_bind, challenge_lazy, PMF.bind_bind, PMF.bind_map,
    PMF.map_bind, Function.comp_def, ProbOracleComp.runWith_pure, hdec]
  refine congrArg _ (funext fun x => congrArg _ (funext fun y => ?_))
  apply Probability.PMF.bind_congr_on_support
  intro c hc
  have h := run_lazy f (hq c hc (instWith fin (f, x, y)).1) (fun _ => none)
  have h2 := congrArg (PMF.map fun out : List Bool =>
    decide (out ∈ (instWith fin (f, x, y)).2)) h
  simp only [PMF.map_comp, Function.comp_def] at h2
  rw [← h2]
  simp only [PMF.map, PMF.pure_bind, Function.comp_def]

open Classical in
/-- **The eavesdropper bound for any randomized adversary program** against the fully lazy
oracle, in a search game whose solutions all decode to a hidden point. -/
theorem search_prog_bound {n : ℕ} {fin : Finisher n} (H : Hidden fin) {C : Type} (D : PMF C)
    (t : C → List Bool → OracleComp (fun _ : Fin 1 × List Bool => List Bool) (List Bool))
    (q : ℕ) (hq : ∀ c ∈ D.support, ∀ x, (t c x).IsQueryBounded q)
    (adv : List Bool → OracleProgram 1 (List Bool))
    (hdec : ∀ (σ : Type) (oracle : Fin 1 × List Bool → StateT σ PMF (List Bool)) x s,
      ProbOracleComp.runWith oracle (adv x) s =
        D.bind fun c => (OracleComp.interpret oracle (t c x)).run s) :
    (((ProbOracleComp.runWith (fullHandle n) (searchProg fin adv) (fun _ => none)).map
      Prod.fst) true).toReal ≤ (2 * (q + 1) : ℝ) / (n^2 + 1) := by
  classical
  let B : ℝ := 2 * (q + 1) / (n^2+1)
  have hB : 0 ≤ B := by dsimp [B]; positivity
  rw [full_prog_eq]
  simp only [lazyModel, PMF.bind_map, Function.comp_def, lazy_prog_law fin D t q hq adv hdec]
  let DT : PMF (C × List (Tag n)) := D.bind fun c => (tagSamples n q).map fun vs => (c, vs)
  let succ (cv : C × List (Tag n)) (w : World n) : Bool :=
    decide (outL w.1 (fun _ => none) cv.2 (t cv.1 (instWith fin w).1) ∈ (instWith fin w).2)
  have hDT (f : Table n) (x y : Points n) :
      (D.bind fun c => (tagSamples n q).map fun vs =>
        decide (outL f (fun _ => none) vs (t c (instWith fin (f, x, y)).1) ∈
          (instWith fin (f, x, y)).2)) = DT.bind fun cv => PMF.pure (succ cv (f, x, y)) := by
    simp only [DT, PMF.bind_bind]
    congr 1
    funext c
    rw [PMF.bind_map]
    rfl
  simp only [hDT]
  rw [bind_comm3]
  have hW (g : World n → Bool) :
      ((Probability.PMF.uniformOfFintype (Table n)).bind fun a =>
        (Probability.PMF.uniformOfFintype (Points n)).bind fun b =>
          (Probability.PMF.uniformOfFintype (Points n)).bind fun c => PMF.pure (g (a, b, c))) =
        (Probability.PMF.uniformOfFintype (World n)).map g := by
    rw [← Probability.PMF.uniformOfFintype_prod (Table n) (Points n × Points n),
      ← Probability.PMF.uniformOfFintype_prod (Points n) (Points n)]
    simp only [PMF.map_bind, PMF.map_comp, Function.comp_def]
    rfl
  simp only [hW]
  change _ ≤ B
  rw [← ENNReal.toReal_ofReal hB]
  apply ENNReal.toReal_mono ENNReal.ofReal_ne_top
  apply Probability.PMF.bind_apply_le_on_support
  intro cv hcv
  have hc : cv.1 ∈ D.support := by
    obtain ⟨c, hc, hv⟩ := (PMF.mem_support_bind_iff _ _ _).mp hcv
    obtain ⟨vs, _, rfl⟩ := (PMF.mem_support_map_iff _ _ _).mp hv
    exact hc
  apply (ENNReal.toReal_le_toReal (PMF.apply_ne_top _ _) ENNReal.ofReal_ne_top).mp
  rw [ENNReal.toReal_ofReal hB]
  rw [← PMF.toOuterMeasure_apply_singleton, PMF.toOuterMeasure_map_apply,
    Probability.PMF.toOuterMeasure_uniformOfFintype_toReal]
  have h := successfulL H (t cv.1) q (hq cv.1 hc) cv.2
  rw [Fintype.card_fin] at h
  have h' : (Finset.univ.filter (fun w : World n => succ cv w = true)).card * (n^2+1) ≤
      2 * (q + 1) * Fintype.card (World n) := by
    apply le_trans _ h
    apply Nat.mul_le_mul_right
    apply Finset.card_le_card
    intro w hw
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, succ, decide_eq_true_eq] at hw ⊢
    exact H.decode_of_mem w _ hw
  have den : 0 < (Fintype.card (World n) : ℝ) := by exact_mod_cast Fintype.card_pos
  dsimp [B]
  rw [div_le_div_iff₀ den (by positivity)]
  simp only [Set.mem_preimage, Set.mem_singleton_iff]
  exact_mod_cast h'

end

end SigabaNeo.MerklePuzzle
