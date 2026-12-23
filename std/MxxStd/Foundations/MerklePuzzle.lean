import CslibFrontier.Computability.Machines.Turing.MultiTape.Encodings.Nat.Bits
import CslibFrontier.Probability.PMF.Bind
import CslibFrontier.Probability.PMF.Uniform
import SigabaNeo.Trusted.Primitive
import SigabaNeo.Trusted.Assumption
import CslibFrontier.Languages.Probabilistic.Oracle.Vector
import CslibFrontier.Languages.Probabilistic.RandomOracle
import CslibFrontier.Probability.BitString
import MxxStd.Foundations.MerkleCounting
import CslibFrontier.Languages.Probabilistic.Oracle.Simulation
import CslibFrontier.Computability.Machines.Turing.MultiTape.Probabilistic.CoinTape.QueryBounds
import CslibFrontier.Computability.Machines.Turing.MultiTape.Probabilistic.CoinTape.Substitution

/-! # Merkle's random-oracle intersection puzzle

Each party hashes n independent points from a domain of size n²+1. Alice publishes her
tags. Bob announces the matching Alice index for his first matching tag, if there is one.
On successful agreement the eavesdropper must recover the common input from the transcript.
An abort or a false tag match gives no solution. The model samples fixed-width random
tags independently for every domain element and shares the table with the eavesdropper.

This file is the ideal analysis: an eavesdropper of cost `T` querying a uniformly random table
recovers the key with probability at most `2 (T + 1) / (n² + 1)` (`gain_bound`), so
`cost ≳ n² · Pr` (`model_hard`).

The submission to `QuadraticKeyAgreement` (`SigabaNeoStd.Foundations.KeyAgreement`) built on it is
in `MerklePuzzle/`: `Submission` (the three oracle machines and the `Spec` of the submission),
`Interface` (the bridge from the properties of `RandomOracle` to a lazily sampled oracle),
`Correctness` and `Lazy` (the probability analyses with aborts), `CorrectGlue` and `SecureGlue`
(from the machines' laws to the two requirements), and the machines `AliceOne`, `BobOne`,
`AliceTwo`.
-/

namespace SigabaNeo.MerklePuzzle

open Cslib

/-! ### The ideal model -/

/-- A challenger that samples and queries `ops` oracles. -/
abbrev OracleProgram (ops : ℕ) (α : Type) :=
  ProbOracleComp (fun _ : Fin ops × List Bool => List Bool) α

/-- An idealized oracle: a sampled state answering the queries. -/
structure OracleModel (ops : ℕ) where
  State : Type
  initial : PMF State
  handle : Fin ops × List Bool → StateT State PMF (List Bool)

/-- A search game whose challenger queries the oracles. -/
inductive OracleGame (ops : ℕ) where
  | search (instances : OracleProgram ops (List Bool × Set (List Bool)))

open Classical in
/-- The success probability of `A` in the game, the oracles answering both the challenger and `A`
from one sampled state. -/
noncomputable def OracleGame.gain {ops} (g : OracleGame ops) (O : OracleModel ops)
    (A : Machine ops) : ℝ :=
  match g with
  | .search p =>
    ((do
      let s ← O.initial
      let ((input, solutions), s') ← ProbOracleComp.runWith O.handle p s
      let (out, _) ← A.runWith O.handle input s'
      pure (decide (out ∈ solutions)) : PMF Bool) true).toReal

abbrev Points (n : ℕ) := Fin n → Fin (n^2 + 1)

private def word {n : ℕ} (x : Fin n) := Turing.MultiTapeTM.encNat x.val

noncomputable def tags {n : ℕ} (xs : Points n) : OracleProgram 1 (Fin n → List Bool) :=
  OracleComp.pi fun i => ProbOracleComp.query (0, word (xs i))

theorem tags_queries {n : ℕ} (xs : Points n) : (tags xs).IsQueryBounded n :=
  ProbOracleComp.isQueryBounded_pi_query _

private def matchPair {n : ℕ} (a b : Fin n → List Bool) :=
  (List.finRange n).findSome? (fun j =>
    ((List.finRange n).find? (fun i => a i == b j)).map (·, j))

private def finish {n : ℕ} (xs ys : Points n) (a b : Fin n → List Bool) :
    List Bool × Set (List Bool) :=
  let publicTags := List.ofFn a
  match matchPair a b with
  | none => (encodeTuple ([] :: publicTags), ∅)
  | some (i, j) =>
    (encodeTuple ((true :: word i) :: publicTags),
      if xs i = ys j then {word (ys j)} else ∅)

noncomputable def challenge (n : ℕ) : OracleProgram 1 (List Bool × Set (List Bool)) := do
  let xs ← ProbOracleComp.sample (ProbComp.uniform (Points n))
  let ys ← ProbOracleComp.sample (ProbComp.uniform (Points n))
  let a ← tags xs
  let b ← tags ys
  pure (finish xs ys a b)

theorem honest_queries (n : ℕ) : (challenge n).IsQueryBounded (n+n) := by
  unfold challenge
  have hs := ProbOracleComp.IsQueryBounded.sample (spec := fun _ : Fin 1 × List Bool => List Bool)
    (ProbComp.uniform (Points n))
  simpa only [zero_add, Nat.add_zero] using hs.bind (fun xs => hs.bind (fun ys =>
    (tags_queries xs).bind (fun a => (tags_queries ys).bind (fun b =>
      OracleComp.IsCostBounded.pure (finish xs ys a b) 0))))

abbrev Point (n : ℕ) := Fin (n^2 + 1)
abbrev Tag (n : ℕ) := Fin (4 * (n+1).log2 + 8) → Bool
abbrev Table (n : ℕ) := Point n → Tag n

private noncomputable def decode (n : ℕ) : List Bool → Point n := Function.invFun word

private theorem decode_word {n : ℕ} (x : Point n) : decode n (word x) = x :=
  Function.leftInverse_invFun (fun _ _ h => Fin.ext (Turing.MultiTapeTM.encNat.injective h)) x

private noncomputable def answer {n : ℕ} (f : Table n) (q : Fin 1 × List Bool) :=
  List.ofFn (f (decode n q.2))

/-- The random-oracle model: a uniform table `Point n → Tag n`, queried on encoded points. -/
noncomputable abbrev model (n : ℕ) : OracleModel 1 where
  State := Table n
  initial := Probability.PMF.uniformOfFintype _
  handle q f := (PMF.pure (List.ofFn (f (decode n q.2)))).map (·, f)

noncomputable def game (n : ℕ) : OracleGame 1 := .search (challenge n)

private theorem model_handle (n : ℕ) :
    (model n).handle = fun q (f : Table n) => (PMF.pure (answer f q)).map (·, f) := rfl

abbrev World (n : ℕ) := Table n × Points n × Points n

private def labels {n} (f : Table n) (xs : Points n) (i : Fin n) := List.ofFn (f (xs i))

def instanceOf {n} (w : World n) :=
  finish w.2.1 w.2.2 (labels w.1 w.2.1) (labels w.1 w.2.2)

/-- If the sampled table is injective, any shared point gives honest agreement. -/
private theorem agree_of_intersection {n} (f : Table n) (xs ys : Points n)
    (hf : Function.Injective f) (hit : ∃ i j, xs i = ys j) :
    (instanceOf (f,xs,ys)).2.Nonempty := by
  classical
  let a := labels f xs
  let b := labels f ys
  obtain ⟨i,j,hij⟩ := hit
  have hab : a i = b j := by simp [a,b,labels,hij]
  cases h : matchPair a b with
  | none =>
    have unmapped :=  List.findSome?_eq_none_iff.mp h j (List.mem_finRange j)
    have no : (List.finRange n).find? (fun i => a i == b j) = none := by simpa using unmapped
    have := List.find?_eq_none.mp no i (List.mem_finRange i)
    simp [hab] at this
  | some pair =>
    obtain ⟨j',_,he⟩ := List.exists_of_findSome?_eq_some h
    obtain ⟨i',hi,he'⟩ := Option.map_eq_some_iff.mp he
    subst pair
    have matched : a i' = b j' := by simpa using (List.find?_some (p := fun i => a i == b j') hi)
    have same : xs i' = ys j' := hf (List.ofFn_injective matched)
    change (finish xs ys a b).2.Nonempty
    simp [finish,h,same]

private theorem tag_space (n : ℕ) : (Fintype.card (Point n))^2 ≤ Fintype.card (Tag n) := by
  simp only [Point, Tag, Fintype.card_fun, Fintype.card_fin, Fintype.card_bool]
  have hp := Nat.lt_log2_self (n := n+1)
  rw [pow_succ] at hp
  rw [pow_add, Nat.mul_comm 4, pow_mul]
  have h : n^2+1 ≤ (n+1)^2 := by nlinarith
  calc (n^2+1)^2 ≤ ((n+1)^2)^2 := Nat.pow_le_pow_left h _
       _ = (n+1)^4 := by ring
       _ ≤ (2^(n+1).log2 * 2)^4 := Nat.pow_le_pow_left hp.le _
       _ ≤ _ := by ring_nf; omega

/-- At least one eighth of the equally likely oracle tables and honest coin choices
yield a shared secret, including the possibility of false tag matches in the other worlds. -/
theorem honest_agreement_count (n : ℕ) (hn : 0 < n) :
    Fintype.card (World n) ≤ 8 * Nat.card {w : World n // (instanceOf w).2.Nonempty} := by
  classical
  let F := {f : Table n // Function.Injective f}
  let A := {x : Points n // Function.Injective x}
  let G := F × (Σ x : A, {y : Points n // ∃ i j, x.1 i = y j})
  let send (g : G) : {w : World n // (instanceOf w).2.Nonempty} :=
    ⟨(g.1.1,g.2.1.1,g.2.2.1),agree_of_intersection _ _ _ g.1.2 g.2.2.2⟩
  have inj : Function.Injective send := by
    rintro ⟨⟨f,hf⟩,⟨x,hx⟩,⟨y,hy⟩⟩ ⟨⟨g,hg⟩,⟨z,hz⟩,⟨v,hv⟩⟩ h
    obtain ⟨rfl,rfl,rfl⟩ : f = g ∧ x = z ∧ y = v := by
      simpa [send] using congrArg Subtype.val h
    rfl
  have le := Fintype.card_le_of_injective send inj
  let m := n^2+1
  have z (x : A) : Fintype.card {y : Points n // ∃ i j, x.1 i = y j} = m^n-(m-n)^n := by
    simpa [m,Point] using matching_card x.1 x.2
  have hc : Fintype.card G = Fintype.card F * (Fintype.card A * (m^n-(m-n)^n)) := by
    simp [G, Fintype.card_sigma,z]
  have hF : Fintype.card (Table n) ≤ 2*Fintype.card F := by
    rw [← Nat.card_eq_fintype_card (α := F)]
    change _ ≤ 2*Nat.card {f : Point n → Tag n // Function.Injective f}
    rw [injective_card]
    simpa only [Table,Fintype.card_fun] using many_injective _ _ (tag_space n)
  have hA : Fintype.card (Points n) ≤ 2*Fintype.card A := by
    rw [← Nat.card_eq_fintype_card (α := A)]
    change _ ≤ 2*Nat.card {x : Fin n → Point n // Function.Injective x}
    rw [injective_card]
    simpa only [Points,Point,Fintype.card_fin,Fintype.card_fun] using many_injective (n^2+1) n (by omega)
  have hY : Fintype.card (Points n) ≤ 2*(m^n-(m-n)^n) := by
    simpa [Points,m,Fintype.card_fun] using many_matches n hn
  have hh := Nat.mul_le_mul hF (Nat.mul_le_mul hA hY)
  rw [Nat.card_eq_fintype_card]
  apply le_trans _ (Nat.mul_le_mul_left 8 le)
  rw [hc]
  simp only [World,Fintype.card_prod]
  convert hh using 1 <;> ring

/-- Probability of honest key agreement over the oracle table and the two independent samples. -/
theorem honest_agreement (n : ℕ) (hn : 0 < n) :
    (1 / 8 : ℝ) ≤ ((Probability.PMF.uniformOfFintype (World n)).toOuterMeasure
      {w | (instanceOf w).2.Nonempty}).toReal := by
  classical
  rw [Probability.PMF.toOuterMeasure_uniformOfFintype_toReal,
    div_le_div_iff₀ (by norm_num) (by exact_mod_cast Fintype.card_pos)]
  have bound := honest_agreement_count n hn
  rw [Nat.card_eq_fintype_card, Fintype.card_subtype] at bound
  simp only [one_mul, Set.mem_setOf_eq]
  rw [mul_comm _ (8 : ℝ)]
  exact_mod_cast bound

private def key {n} (hn : 0 < n) (w : World n) : Point n :=
  match matchPair (labels w.1 w.2.1) (labels w.1 w.2.2) with
  | none => w.2.1 ⟨0, hn⟩
  | some (_, j) => w.2.2 j

private theorem key_of_success {n} (hn : 0 < n) (w : World n) {out : List Bool}
    (hs : out ∈ (instanceOf w).2) : decode n out = key hn w := by
  unfold instanceOf finish at hs
  unfold key
  split <;> simp_all only [Set.mem_empty_iff_false, Prod.snd]
  split at hs <;> simp_all [decode_word]

private def relabel {n} (π : Equiv.Perm (Point n)) (w : World n) : World n :=
  (w.1 ∘ π.symm, π ∘ w.2.1, π ∘ w.2.2)

private theorem labels_relabel {n} (π : Equiv.Perm (Point n)) (f : Table n) (x : Points n) :
    labels (f ∘ π.symm) (π ∘ x) = labels f x := by funext i; simp [labels]

private theorem key_relabel {n} (hn : 0 < n) (π : Equiv.Perm (Point n)) (w : World n) :
    key hn (relabel π w) = π (key hn w) := by
  simp only [key, relabel, labels_relabel]
  split <;> rfl

private theorem transcript_relabel {n} (π : Equiv.Perm (Point n)) (w : World n) :
    (instanceOf (relabel π w)).1 = (instanceOf w).1 := by
  simp only [instanceOf, relabel, labels_relabel, finish]
  split <;> rfl

private abbrev Tree := OracleComp (fun _ : Fin 1 × List Bool => List Bool) (List Bool)

/-- On fixed coins, record each queried domain point and the final guess. -/
private noncomputable def candidates {n} (f : Table n) : Tree → List (Point n)
  | .pure out => [decode n out]
  | .liftBind q next => decode n q.2 :: candidates f (next (answer f q))

private noncomputable def output {n} (f : Table n) : Tree → List Bool
  | .pure out => out
  | .liftBind q next => output f (next (answer f q))

private theorem output_mem {n} (f : Table n) (p : Tree) :
    decode n (output f p) ∈ candidates f p := by
  induction p with
  | pure a => simp [output, candidates]
  | liftBind q next ih => exact List.mem_cons_of_mem _ (ih _)

private theorem candidate_count {n} (f : Table n) {p : Tree} {b : ℕ}
    (h : p.IsQueryBounded b) : (candidates f p).length ≤ b + 1 := by
  induction h with
  | pure a k => change 1 ≤ k+1; omega
  | liftBind q next r _ ih =>
    change (candidates f (next (answer f q))).length + 1 ≤ (r+1)+1
    exact Nat.succ_le_succ (ih (answer f q))

private theorem visit_swap {n} (f : Table n) (x z : Point n) (p : Tree)
    (hx : x ∈ candidates f p) (hz : z ∉ candidates f p) :
    x ∈ candidates (f ∘ Equiv.swap x z) p := by
  induction p with
  | pure a => exact hx
  | liftBind q next ih =>
    simp only [candidates, List.mem_cons] at hx hz ⊢
    rcases hx with he | hm
    · exact Or.inl he
    · by_cases he : x = decode n q.2
      · exact Or.inl he
      · have hz' : decode n q.2 ≠ z := fun h => hz (Or.inl h.symm)
        have hq : answer (f ∘ Equiv.swap x z) q = answer f q := by
          simp only [answer, Function.comp_apply, Equiv.swap_apply_of_ne_of_ne (Ne.symm he) hz']
        rw [hq]
        exact Or.inr (ih _ hm (fun h => hz (Or.inr h)))

private theorem successful_worlds {n} (hn : 0 < n) (adversary : List Bool → Tree) (q : ℕ)
    (hq : ∀ tr, (adversary tr).IsQueryBounded q) :
    (Finset.univ.filter (fun w : World n =>
      decode n (output w.1 (adversary (instanceOf w).1)) = key hn w)).card *
      Fintype.card (Point n) ≤ 2 * (q+1) * Fintype.card (World n) := by
  classical
  let seen (w : World n) := (candidates w.1 (adversary (instanceOf w).1)).toFinset
  let swap (w : World n) (z : Point n) := relabel (Equiv.swap (key hn w) z) w
  have hk w z : key hn (swap w z) = z := by simp [swap, key_relabel]
  have undo w z : swap (swap w z) (key hn w) = w := by
    change relabel (Equiv.swap (key hn (swap w z)) (key hn w)) (swap w z) = w
    rw [hk]
    rw [Equiv.swap_comm z (key hn w)]
    dsimp only [swap, relabel, Equiv.symm_swap]
    ext <;> simp [Function.comp_def]
  have visit w z (hx : key hn w ∈ seen w) (hz : z ∉ seen w) : key hn w ∈ seen (swap w z) := by
    simp only [seen, List.mem_toFinset] at hx hz ⊢
    dsimp only [swap]
    rw [transcript_relabel]
    simpa only [relabel, Equiv.symm_swap] using visit_swap _ _ _ _ hx hz
  apply le_trans _ (count_hits (key hn) seen swap (q+1)
    (fun w => (List.toFinset_card_le _).trans (candidate_count _ (hq _))) hk undo visit)
  apply Nat.mul_le_mul_right
  apply Finset.card_le_card
  intro w hw
  simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hw ⊢
  exact List.mem_toFinset.mpr (hw ▸ output_mem _ _)

private def replay (A : Machine 1) (coins input : List Bool) : Tree :=
  A.machine.runCoins (fun op bits => OracleComp.query (op, bits)) coins input

open Classical in
/-- Number of successful ROM tables and honest inputs for an attacker on a fixed random tape. -/
theorem fixedCoins_bound {n : ℕ} (hn : 0 < n) (A : Machine 1) (coins : List Bool) :
    (Finset.univ.filter (fun w : World n =>
      output w.1 (replay A coins (instanceOf w).1) ∈ (instanceOf w).2)).card *
      (n^2+1) ≤ 2 * (coins.length + 1) * Fintype.card (World n) := by
  classical
  have hq tr : (replay A coins tr).IsQueryBounded coins.length := by
    simpa only [replay, Nat.mul_one] using A.machine.isCostBounded_runCoins
      (fun op bits => OracleComp.query (spec := fun _ : Fin 1 × List Bool => List Bool) (op, bits))
      1 (fun op bits => OracleComp.IsCostBounded.query (cost := fun _ => 1) (op,bits)) coins tr
  have hc := successful_worlds hn (replay A coins) _ hq
  rw [Fintype.card_fin] at hc
  apply le_trans _ hc
  apply Nat.mul_le_mul_right
  apply Finset.card_le_card
  intro w hw
  simp only [Finset.mem_filter, Finset.mem_univ, true_and, decide_eq_true_eq] at hw ⊢
  exact key_of_success hn w hw

private theorem eval_output {n} (f : Table n) (p : Tree) :
    OracleComp.interpret (m := PMF) (fun q => PMF.pure (answer f q)) p = PMF.pure (output f p) := by
  induction p with
  | pure _ => rfl
  | liftBind q next ih =>
    change OracleComp.interpret _ (OracleComp.query q >>= next) = _
    rw [OracleComp.interpret_bind, OracleComp.interpret_query]
    exact (PMF.pure_bind _ _).trans (ih (answer f q))

private theorem challenge_law {n} (f : Table n) :
    ProbOracleComp.runWith (model n).handle (challenge n) f =
    (Probability.PMF.uniformOfFintype (Points n)).bind fun x =>
      (Probability.PMF.uniformOfFintype (Points n)).map fun y => (instanceOf (f,x,y), f) := by
  rw [model_handle]
  rw [ProbOracleComp.runWith_readOnly (fun q (s : Table n) => PMF.pure (answer s q))]
  have hr := ProbOracleComp.eval_run (challenge n) (fun q => pure (answer f q))
  simp only [ProbComp.eval_pure] at hr
  unfold OracleComp.evalWith
  rw [← hr]
  simp only [challenge, ProbOracleComp.run_bind, ProbOracleComp.run_sample, tags,
    ProbOracleComp.run_pi_query, pure_bind, ProbOracleComp.run_pure, ProbComp.eval_bind,
    ProbComp.eval_uniform, ProbComp.eval_pure, PMF.map_bind, PMF.pure_map]
  simp only [PMF.map, PMF.bind_bind, Function.comp_apply, PMF.pure_bind, answer, labels, instanceOf, decode_word]
  rfl

private theorem machine_law {n} (f : Table n) (A : Machine 1) (input : List Bool) :
    A.runWith (model n).handle input f = (BitString.uniformList A.time).map
      (fun coins => (output f (replay A coins input), f)) := by
  let ext := fun q : Fin 1 × List Bool => PMF.pure (answer f q)
  let handler := OracleComp.sumHandler ProbComp.unifOracle ext
  let coin : OracleProgram 1 Bool := ProbOracleComp.sample (ProbComp.uniform Bool)
  let query : Fin 1 → List Bool → OracleProgram 1 (List Bool) := fun op bits => ProbOracleComp.query (op,bits)
  have hc : OracleComp.interpret handler coin = Probability.PMF.uniformOfFintype Bool := by
    rw [show OracleComp.interpret handler coin = (ProbComp.uniform Bool).eval from ProbOracleComp.interpret_sample ..]
    exact ProbComp.eval_uniform Bool
  have law := A.machine.interpret_runConfigFrom_eq_coins coin query handler hc A.time
    (A.machine.initialConfig input)
  have obs := congrArg (PMF.map (fun cfg => cfg.tapes.output)) law
  have liftReplay coins : OracleComp.interpret (fun q => ProbOracleComp.query q)
      (replay A coins input) = A.machine.runCoins query coins input := by
    simp only [replay, Turing.MultiTapePTM.interpret_runCoins, OracleComp.interpret_query, query]
  have fixed coins : OracleComp.interpret handler (A.machine.runCoins query coins input) =
      PMF.pure (output f (replay A coins input)) := by
    rw [← liftReplay, OracleComp.interpret_interpret]
    simpa only [handler, ProbOracleComp.interpret_query] using eval_output f (replay A coins input)
  unfold Machine.runWith
  rw [model_handle]
  rw [ProbOracleComp.runWith_readOnly (fun q (s : Table n) => PMF.pure (answer s q))]
  change (OracleComp.interpret handler (A.machine.run coin query A.time input)).map _ = _
  have h : OracleComp.interpret handler (A.machine.run coin query A.time input) =
      (BitString.uniformList A.time).bind (fun coins =>
        OracleComp.interpret handler (A.machine.runCoins query coins input)) := by
    simpa only [Turing.MultiTapePTM.run, Turing.MultiTapePTM.runFrom, Turing.MultiTapePTM.runCoins,
      Turing.MultiTapePTM.runFromCoins, OracleComp.interpret_map, PMF.monad_map_eq_map, PMF.map_bind] using obs
  simp only [h, fixed, PMF.map, PMF.bind_bind, Function.comp_apply, PMF.pure_bind]
  rfl

open Classical in
private noncomputable def success {n} (A : Machine 1) (coins : List Bool) (w : World n) : Bool :=
  decide (output w.1 (replay A coins (instanceOf w).1) ∈ (instanceOf w).2)

private theorem gain_law (n : ℕ) (A : Machine 1) :
    (game n).gain (model n) A =
      (((BitString.uniformList A.time).bind fun coins =>
        (Probability.PMF.uniformOfFintype (World n)).map (success A coins)) true).toReal := by
  classical
  unfold game OracleGame.gain
  change ((_root_.PMF.bind (Probability.PMF.uniformOfFintype (Table n)) (fun f =>
    (ProbOracleComp.runWith (model n).handle (challenge n) f).bind (fun z =>
      (A.runWith (model n).handle z.1.1 z.2).bind (fun out => PMF.pure (decide (out.1 ∈ z.1.2)))))) true).toReal = _
  congr 2
  rw [← Probability.PMF.uniformOfFintype_prod (Table n) (Points n × Points n),
    ← Probability.PMF.uniformOfFintype_prod (Points n) (Points n)]
  conv_rhs => simp only [PMF.map_bind, PMF.map_comp, Function.comp_def, PMF.map, PMF.bind_bind, PMF.pure_bind, Function.comp_apply]
  rw [PMF.bind_comm (BitString.uniformList A.time) (Probability.PMF.uniformOfFintype (Table n))]
  congr 1
  funext f
  change ((ProbOracleComp.runWith (model n).handle (challenge n) f).bind
    (fun z : (List Bool × Set (List Bool)) × Table n =>
      (A.runWith (model n).handle z.1.1 z.2).bind (fun out => PMF.pure (decide (out.1 ∈ z.1.2))))) = _
  rw [challenge_law f]
  simp only [PMF.bind_bind, PMF.bind_map, Function.comp_apply]
  rw [PMF.bind_comm (BitString.uniformList A.time) (Probability.PMF.uniformOfFintype (Points n))]
  congr 1
  funext xs
  rw [PMF.bind_comm (BitString.uniformList A.time) (Probability.PMF.uniformOfFintype (Points n))]
  congr 1
  funext ys
  dsimp only [Function.comp_apply]
  rw [machine_law f A (instanceOf (f,xs,ys)).1]
  simp only [PMF.bind_map, Function.comp_def]
  rfl

/-- Any clocked randomized machine's unconditional success probability in the ROM game. -/
theorem gain_bound {n : ℕ} (hn : 0 < n) (A : Machine 1) :
    (game n).gain (model n) A ≤ (2 * (A.time + 1) : ℝ) / (n^2 + 1) := by
  classical
  let B : ℝ := 2 * (A.time + 1) / (n^2+1)
  have hB : 0 ≤ B := by dsimp [B]; positivity
  rw [gain_law]
  change _ ≤ B
  rw [← ENNReal.toReal_ofReal hB]
  apply ENNReal.toReal_mono ENNReal.ofReal_ne_top
  apply Probability.PMF.bind_apply_le_on_support
  intro coins hc
  have hl := BitString.length_of_mem_support_uniformList hc
  apply (ENNReal.toReal_le_toReal (PMF.apply_ne_top _ _) ENNReal.ofReal_ne_top).mp
  rw [ENNReal.toReal_ofReal hB]
  rw [← PMF.toOuterMeasure_apply_singleton, PMF.toOuterMeasure_map_apply,
    Probability.PMF.toOuterMeasure_uniformOfFintype_toReal]
  have h := fixedCoins_bound hn A coins
  rw [hl] at h
  have den : 0 < (Fintype.card (World n) : ℝ) := by exact_mod_cast Fintype.card_pos
  dsimp [B]
  rw [div_le_div_iff₀ den (by positivity)]
  simp only [Set.mem_preimage, Set.mem_singleton_iff, success, decide_eq_true_eq]
  exact_mod_cast h

open Filter Topology

/-- The ROM requires quadratic cost per unit success, while the protocol uses at most 2n queries. -/
theorem model_hard : HardGame (fun n => (game n).gain (model n)) (.polynomial 2 (by decide)) := by
  intro ε hε
  have limit := ((tendsto_rpow_atTop hε).comp
    (tendsto_natCast_atTop_atTop (R := ℝ))).eventually_ge_atTop 4
  filter_upwards [limit, eventually_gt_atTop (0 : ℕ)] with n hn hn0
  intro A
  have hp : 0 < (n : ℝ) := by exact_mod_cast hn0
  have clock : A.time ≤ A.cost := Nat.le_add_right ..
  have one := A.one_le_cost
  have h := (le_div_iff₀ (by positivity)).mp (gain_bound hn0 A)
  have hg : 0 ≤ (game n).gain (model n) A := by rw [gain_law]; positivity
  have finite : (game n).gain (model n) A * (n : ℝ)^2 ≤ 4 * A.cost := by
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

end SigabaNeo.MerklePuzzle
