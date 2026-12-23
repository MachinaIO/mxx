import MxxPEPrimitive.PECore.BranchingProgram
import MxxPEPrimitive.PECore.AgreementHiding
import SigabaNeoStd.Machines.Prog.FamilyCost

/-! Read-once branching programs with one fresh byte at each security-indexed layer. -/

namespace AdvancedEncryption.PE.BranchingProgram.Growing

abbrev Attribute (n : ℕ) := Fin n → Symbol w8

def encAttribute (n : ℕ) : Attribute n ↪ List Bool where
  toFun x := (List.ofFn x).flatMap (symbolBits w8)
  inj' _ _ h := List.ofFn_injective (flatMap_symbolBits_injective w8 h)

theorem attribute_length {n : ℕ} (x : Attribute n) : (encAttribute n x).length = 8*n := by
  change ((List.ofFn x).flatMap (symbolBits w8)).length = 8*n
  rw [List.length_flatMap]
  simp only [Function.comp_def, List.map_ofFn, length_symbolBits,
    List.sum_ofFn, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  exact Nat.mul_comm _ _

/-- At the empty index the output is constant. Every positive index has one output
layer preceded by exactly the transitions needed to read the other bytes. -/
def Program (states : ℕ) : ℕ → Type
  | 0 => Bool
  | t+1 => LayeredProgram (Symbol w8) states t

def output {S : ℕ} (positive : 0 < S) : (n : ℕ) → Program S n → Attribute n → Bool
  | 0, bit, _ => bit
  | t+1, F, x => F.output ⟨0, positive⟩ (fun i => x i.castSucc) (x (Fin.last t))

def univ (S : ℕ) (positive : 0 < S) (n : ℕ) : Universe where
  Attr := Attribute n
  Msg := Bool
  encAttr := encAttribute n
  encMsg := BranchingProgram.encMsg
  Req := Program S n
  req F x := output positive n F x = false
  desc := []

open SigabaNeo SigabaNeo.DSL

/-- The problem for the state count `S` (chosen once for the whole family): predicate encryption
for the universes `univ S positive`, with the predicates `Pred` (left to the submission), at the
linear-use parameters and attribute hiding at `Growth.linearExponent`, without oracles. -/
noncomputable def primitive (S : ℕ) (positive : 0 < S)
    (Pred : (n : ℕ) → FunctionClass (univ S positive n).Attr Bool) : SigabaNeo.Primitive :=
  PredicateEncryption (univ S positive) linearUseParams SigabaNeo.Growth.linearExponent Pred []

/-- The problem for a family of implementations: its predicates are the words its `eval`
authorizes. -/
noncomputable abbrev primitiveOf (S : ℕ) (positive : 0 < S) (I : ℕ → Impl sig) :
    SigabaNeo.Primitive :=
  primitive S positive fun n => preds (linearUseParams n) (I n)

/-- A cost rate is matched by any function eventually equal to a matching one. -/
theorem matches_congr {f g : ℕ → ℕ} {r : CostRate} (hfg : ∀ᶠ n in Filter.atTop, f n = g n)
    (h : CostRate.Matches f r) : CostRate.Matches g r := by
  cases r with
  | none =>
    obtain ⟨K, hK⟩ := h
    exact ⟨K, by filter_upwards [hK, hfg] with n hn he; rwa [← he]⟩
  | some t =>
    refine ⟨fun ε hε => ?_, fun ε hε => ?_⟩
    · filter_upwards [h.upper ε hε, hfg] with n hn he; rwa [← he]
    · filter_upwards [h.lower ε hε, hfg] with n hn he; rwa [← he]

/-- A cost at most polynomial of degree `d`, and at least `n^d` on all large `n`, is tight of
degree `d`. -/
theorem tight_of_bounds {f : ℕ → ℕ} {d : ℕ} (hd : 0 < d) (up : PolyCost f d)
    (low : ∀ᶠ n in Filter.atTop, n^d ≤ f n) :
    TightCost f (.polynomial d (by exact_mod_cast hd)) := by
  apply TightCost.of_polynomial _ (up.costLe hd) 1
  filter_upwards [low] with n h
  rw [one_mul]
  convert (show (n:ℝ)^d ≤ (f n : ℝ) by exact_mod_cast h) using 1
  norm_num

/-- The same for a family built from index `1` on: `g (t+1) = f t`. -/
theorem tight_of_shifted_bounds {f g : ℕ → ℕ} {d : ℕ} (hd : 0 < d) (hg : ∀ t, g (t+1) = f t)
    (up : PolyCost f d) (low : ∀ t, (t+1)^d ≤ f t) :
    TightCost g (.polynomial d (by exact_mod_cast hd)) := by
  have up' : PolyCost (fun n => f (n-1)) d := by
    obtain ⟨C, hC⟩ := up
    exact ⟨C, fun n => (hC (n-1)).trans (Nat.mul_le_mul_left _ (Nat.pow_le_pow_left (by omega) _))⟩
  have h := tight_of_bounds hd up' (by
    filter_upwards [Filter.eventually_gt_atTop 0] with n hn
    obtain ⟨t, rfl⟩ := Nat.exists_eq_succ_of_ne_zero hn.ne'
    simpa using low t)
  refine matches_congr (r := some _) ?_ h
  filter_upwards [Filter.eventually_gt_atTop 0] with n hn
  obtain ⟨t, rfl⟩ := Nat.exists_eq_succ_of_ne_zero hn.ne'
  simp [hg]

/-- The submission of a family of implementations: no oracles, its four machines, the premises of
each requirement and the claimed cost of each algorithm. -/
noncomputable def submissionOf {S : ℕ} {hS : 0 < S} {R : Registry} (I : ℕ → Impl sig)
    (deps : PredicateEncryption.Req → List (Premise R)) (cost : PredicateEncryption.Alg → CostRate) :
    Submission (primitiveOf S hS I) R where
  uses := []
  impl n := toImpl (I n)
  deps := deps
  cost := cost

/-- Assemble a family submission from the security reductions (attribute hiding in the indexed
form of the experiment), the algorithm laws at every size, and the cost of each machine. -/
theorem spec_of_indexed {S : ℕ} {hS : 0 < S} {R : Registry} (I : ℕ → Impl sig)
    (deps : PredicateEncryption.Req → List (Premise R)) (cost : PredicateEncryption.Alg → CostRate)
    (hc : (∀ d ∈ deps .correctness, d.Holds) →
      ∀ n, Correct (univ S hS n) (linearUseParams n) (I n))
    (he : (∀ d ∈ deps .expressiveness, d.Holds) →
      ∀ n, Expressive (univ S hS n) (linearUseParams n) (I n))
    (hs : (∀ d ∈ deps .attributeHiding, d.Holds) →
      IndexedAttributeHiding (univ S hS) linearUseParams Growth.linearExponent I)
    (hcost : ∀ a, CostRate.Matches (fun n => ((toImpl (I n)).machine a).cost) (cost a))
    (hfull : ∀ a, ∀ᶠ n in Filter.atTop,
      ((toImpl (I n)).machine a).executionCost ((submissionOf (hS := hS) I deps cost).oracle.queryCost n) =
        ((toImpl (I n)).machine a).cost) :
    Spec (primitiveOf S hS I) R (submissionOf (hS := hS) I deps cost) := by
  refine ⟨?_, fun a => ?_⟩
  · intro i hd J _
    cases i with
    | correctness =>
      exact correctness_of_correct _ _ _ _ (hc hd) J
    | expressiveness =>
      exact expressiveness_of_expressive _ _ _ _ (he hd) J
    | attributeHiding =>
      exact Hiding.attributeHiding_of_indexed _ _ _ _ (hs hd) J
  · exact matches_congr (hfull a |>.mono fun n hn => hn.symm) (hcost a)

/-- Assemble a family submission from the numerical security reductions, the algorithm
laws at every size, and the cost of each machine built for those sizes. -/
theorem spec_of_pointwise {S : ℕ} {hS : 0 < S} {R : Registry} (I : ℕ → Impl sig)
    (deps : PredicateEncryption.Req → List (Premise R)) (cost : PredicateEncryption.Alg → CostRate)
    (hc : (∀ d ∈ deps .correctness, d.Holds) →
      ∀ n, Correct (univ S hS n) (linearUseParams n) (I n))
    (he : (∀ d ∈ deps .expressiveness, d.Holds) →
      ∀ n, Expressive (univ S hS n) (linearUseParams n) (I n))
    (hs : (∀ d ∈ deps .attributeHiding, d.Holds) →
      ∀ᶠ n in Filter.atTop, AttributeHiding (univ S hS n) (linearUseParams n) (I n))
    (hcost : ∀ a, CostRate.Matches (fun n => ((toImpl (I n)).machine a).cost) (cost a))
    (hfull : ∀ a, ∀ᶠ n in Filter.atTop,
      ((toImpl (I n)).machine a).executionCost ((submissionOf (hS := hS) I deps cost).oracle.queryCost n) =
        ((toImpl (I n)).machine a).cost) :
    Spec (primitiveOf S hS I) R (submissionOf (hS := hS) I deps cost) :=
  spec_of_indexed I deps cost hc he (fun hd => indexedHiding_of_concrete (univ S hS)
    linearUseParams I (Filter.Eventually.of_forall (fun _ => le_rfl)) (hs hd)) hcost hfull

end AdvancedEncryption.PE.BranchingProgram.Growing
