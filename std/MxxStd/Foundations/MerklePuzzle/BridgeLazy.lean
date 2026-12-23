import MxxStd.Foundations.MerklePuzzle.Games

/-! # From the shared table to lazy sampling

Every table in the conditional law after public queries agrees with the first reply
at each recorded input. The direct model and the history-based lazy oracle therefore
give the same next reply on every reachable history. The private channel is closed
in both experiments. The invariant lifts to arbitrary adaptive oracle programs.
-/

namespace SigabaNeo.MerklePuzzle.Interface

open Cslib SigabaNeo SigabaNeo.DSL SigabaNeo.Foundations

/-- The public transcript obtained by tagging each recorded hash query with channel zero. -/
def histOf (lg : List (Bits × Bits)) : List ExtEntry := lg.map fun e => (0, e.1, e.2)

theorem roExt_answer_histOf (J : OracleImpl 2) (lg : List (Bits × Bits)) (q : ℕ × Bits) :
    (roExt J).answer (histOf lg) q =
      if h : q.1 < 2 then J (lg.map fun e => ((0 : Fin 2), e.1, e.2)) (⟨q.1, h⟩, q.2)
      else PMF.pure [] := by
  simp only [roExt, Ext.ofImpl, histOf]
  congr 2
  induction lg with
  | nil => rfl
  | cons e lg ih => simp

theorem roExt_answer_histOf_zero (J : OracleImpl 2) (lg : List (Bits × Bits)) (x : Bits) :
    (roExt J).answer (histOf lg) (0, x) = J (lg.map fun e => ((0 : Fin 2), e.1, e.2)) (0, x) := by
  rw [roExt_answer_histOf]
  rfl

theorem lazyImpl_histOf (ℓ : ℕ → ℕ) (κ : ℕ) (lg : List (Bits × Bits)) (x : Bits) :
    lazyImpl ℓ κ (lg.map fun e => ((0 : Fin 2), e.1, e.2)) (0, x) =
      match lg.lookup x with
      | some a => PMF.pure a
      | none => (uniform (BitVec (ℓ κ))).map bits := by
  have : (((lg.map fun e => ((0 : Fin 2), e.1, e.2)).filter fun e => e.1 = 0).map
      fun e => e.2) = lg := by
    induction lg with
    | nil => rfl
    | cons e lg ih => simp [ih]
  simp only [lazyImpl, ite_true]
  rw [this]
  rfl

-- The Regev proof reuses the same chronological lookup convention.
theorem lookup_append {β : Type} (l₁ l₂ : List (Bits × β)) (y : Bits) :
    (l₁ ++ l₂).lookup y = (l₁.lookup y).or (l₂.lookup y) :=
  List.lookup_append

theorem lookup_single {β : Type} (x y : Bits) (b : β) :
    [(x, b)].lookup y = if y = x then some b else none := by
  by_cases h : y = x
  · subst h; simp [List.lookup]
  · have he : (y == x) = false := by simpa using h
    simp [List.lookup, he, h]

namespace Direct

variable (ℓ : ℕ → ℕ) (κ : ℕ)

private abbrev History := List (Bits × Bits)

private def raw (lg : History) := lg.map fun e ↦ ((0 : Fin 2), e.1, e.2)

private noncomputable abbrev M := RandomOracle.model ℓ κ

private theorem hash (x : Bits) (T : Bits ⇀ BitVec (ℓ κ)) :
    (M ℓ κ).step 0 x T = match T x with
      | some y => PMF.pure (bits y, T)
      | none => (uniform (BitVec (ℓ κ))).map fun y ↦ (bits y, T.set x y) := by
  simp [M, RandomOracle.model, StatefulOracle.inputs, StatefulOracle.encode]
  cases T.get x <;> simp [PMF.map, Function.comp_def]

/-- Every possible table records exactly the public history's answers. -/
private def Valid (lg : History) : Prop :=
  ∀ T ∈ ((M ℓ κ).replay (raw lg)).support, ∀ x, (T x).map bits = lg.lookup x

private theorem reply (lg : History) (hv : Valid ℓ κ lg) (x : Bits) :
    (M ℓ κ).toImpl (raw lg) (0, x) = lazyImpl ℓ κ (raw lg) (0, x) := by
  rw [StatefulOracle.toImpl, PMF.map_bind]
  refine (Probability.PMF.bind_congr_on_support _ _ (fun _ ↦ lazyImpl ℓ κ (raw lg) (0, x))
    ?_).trans (PMF.bind_const _ _)
  intro T hT
  dsimp only
  rw [hash, raw, lazyImpl_histOf, ← hv T hT x]
  cases T.get x <;> simp [PMF.pure_map, PMF.map_comp, Function.comp_def]

private theorem after (lg : History) (hv : Valid ℓ κ lg) (x a : Bits)
    (ha : a ∈ ((M ℓ κ).toImpl (raw lg) (0, x)).support) :
    Valid ℓ κ (lg ++ [(x, a)]) := by
  intro U hU y
  have h : (a, U) ∈ (((M ℓ κ).replay (raw lg)).bind ((M ℓ κ).step 0 x)).support := by
    rw [← StatefulOracle.toImpl_step]
    refine (PMF.mem_support_bind_iff _ _ _).mpr ⟨a, ha, ?_⟩
    exact (PMF.mem_support_map_iff _ _ _).mpr ⟨U, by simpa [raw] using hU, rfl⟩
  obtain ⟨T, hT, hstep⟩ := (PMF.mem_support_bind_iff _ _ _).mp h
  rw [lookup_append, lookup_single, ← hv T hT y]
  rw [hash] at hstep
  cases hx : T.get x with
  | some v =>
    rw [hx, PMF.mem_support_pure_iff] at hstep
    cases hstep
    by_cases he : y = x
    · subst y
      simp [hx]
    · simp [he]
  | none =>
    rw [hx, PMF.mem_support_map_iff] at hstep
    obtain ⟨v, _, hv'⟩ := hstep
    cases hv'
    by_cases he : y = x
    · subst y
      simp [hx]
    · simp [he, PartialMap.get_set_ne T v he]

private def Reachable (log : List ExtEntry) : Prop :=
  ∃ lg, log = histOf lg ∧ Valid ℓ κ lg

private theorem pub (J : OracleImpl 2) (i : Fin 2) (x : Bits) (lg : History) :
    pubQuery (roExt J) (i, x) (histOf lg) =
      if i = 0 then (J (raw lg) (0, x)).map fun a ↦ (a, histOf (lg ++ [(x, a)]))
      else PMF.pure ([], histOf lg) := by
  have hi : i = 0 ∨ i = 1 := by omega
  rcases hi with rfl | rfl
  · rw [ite_eq_left rfl]
    change ((roExt J).answer (histOf lg) (0, x)).map
      (fun a ↦ (a, histOf lg ++ [(0, x, a)])) = _
    rw [roExt_answer_histOf_zero]
    simp [histOf, raw]
  · rfl

/-- Full output laws agree for public callers, including adaptive ones. -/
theorem runWith_eq_lazy {α : Type} {J : ℕ → OracleImpl 2} (hJ : (RandomOracle ℓ).Holds J)
    (p : OProg α) :
    ProbOracleComp.runWith (pubQuery (roExt (J κ))) p [] =
      ProbOracleComp.runWith (pubQuery (roExt (lazyImpl ℓ κ))) p [] := by
  change J = (fun j ↦ (RandomOracle.model ℓ j).toImpl) at hJ
  subst J
  let actual := pubQuery (n := 2) (roExt (M ℓ κ).toImpl)
  let ideal := pubQuery (n := 2) (roExt (lazyImpl ℓ κ))
  have sim := ProbOracleComp.runWith_map_state_of_invariant actual ideal id (Reachable ℓ κ)
    (by
      rintro ⟨i, x⟩ _ ⟨lg, rfl, hv⟩ a log ha
      dsimp only [actual] at ha
      rw [pub] at ha
      split at ha
      · obtain ⟨z, hz, e⟩ := (PMF.mem_support_map_iff _ _ _).mp ha
        cases e
        exact ⟨_, rfl, after ℓ κ lg hv x _ hz⟩
      · rw [PMF.mem_support_pure_iff] at ha
        cases ha
        exact ⟨lg, rfl, hv⟩)
    (by
      rintro ⟨i, x⟩ _ ⟨lg, rfl, hv⟩
      change PMF.map id (pubQuery _ (i, x) (histOf lg)) = pubQuery _ (i, x) (histOf lg)
      rw [PMF.map_id, pub, pub, reply ℓ κ lg hv])
    p [] (by
      refine ⟨[], rfl, ?_⟩
      intro T h
      change T ∈ (PMF.pure (∅ : Bits ⇀ BitVec (ℓ κ))).support at h
      rw [PMF.mem_support_pure_iff] at h
      subst T
      intro x
      rfl)
  change PMF.map id _ = _ at sim
  rw [PMF.map_id] at sim
  exact sim

end Direct
end SigabaNeo.MerklePuzzle.Interface
