import MxxStd.Examples.RegevPKE.Interaction

/-!
# Finite storage for the reduction

One query adds at most one entry. The inlining theorem asks for handlers
that preserve their storage invariant even on the last slot. We therefore
truncate after insertion and prove that truncation is never observed in a
clock-bounded interaction.
-/

namespace SigabaNeo.Examples.RegevPKE
open SigabaNeo.Lattices Cslib Cslib.Probability Matrix
open SigabaNeo.DSL SigabaNeo.Foundations
open ROM
noncomputable section
namespace CPA

variable {κ : ℕ}

def answerBound (κ : ℕ) :=
  matrixBits κ + (κ + rows κ * width κ) + (dim κ * width κ + width κ)

def Fits (s : Session κ) : Prop :=
  s.cache.length ≤ budget κ ∧ ∀ e ∈ s.cache, e.1.length ≤ budget κ

theorem fits_empty (κ : ℕ) : Fits ({} : Session κ) := by simp [Fits]

def truncate (s : Session κ) := {s with cache := s.cache.take (budget κ)}

theorem truncate_eq {s : Session κ} (h : s.cache.length ≤ budget κ) : truncate s = s := by
  simp [truncate,List.take_of_length_le h]

def limited (ρ : Seed κ) (p : Pair κ) (b : Bool) : Responder (Session κ) := fun q s ↦
  (respond ρ p b (masks p) q s).map fun z ↦ (z.1,truncate z.2)

private theorem step_shape (ρ : Seed κ) (p : Pair κ) (b : Bool) (q : Query) (s : Session κ)
    (z : Bits × Session κ) (hz : z ∈ (respond ρ p b (masks p) q s).support) :
    (z.2.cache = s.cache ∨ ∃ A, z.2.cache = (q.2,A)::s.cache) ∧ z.1.length ≤ answerBound κ := by
  have hm : rows κ * dim κ * width κ ≤ answerBound κ := by
    unfold answerBound matrixBits; omega
  rcases q with ⟨o,x⟩
  fin_cases o
  · cases (PMF.mem_support_pure_iff ..).mp hz
    exact ⟨.inl rfl,Nat.zero_le _⟩
  · change z ∈ (hash ρ p.1 x s).support at hz
    unfold hash at hz
    split at hz
    · cases (PMF.mem_support_pure_iff ..).mp hz
      exact ⟨.inl rfl,by simpa using hm⟩
    · split at hz
      · cases (PMF.mem_support_pure_iff ..).mp hz
        exact ⟨.inl rfl,by simpa using hm⟩
      · obtain ⟨A,_,rfl⟩ := (PMF.mem_support_map_iff ..).mp hz
        exact ⟨.inr ⟨A,rfl⟩,by simpa using hm⟩
  · cases (PMF.mem_support_pure_iff ..).mp hz
    exact ⟨.inl rfl,Nat.zero_le _⟩
  · cases (PMF.mem_support_pure_iff ..).mp hz
    refine ⟨.inl rfl,?_⟩
    simp only [pk,publicKey,List.length_append,List.length_ofFn,vector_length,answerBound]
    omega
  · simp only [respond] at hz
    split at hz
    · cases (PMF.mem_support_pure_iff ..).mp hz
      exact ⟨.inl rfl,Nat.zero_le _⟩
    · split at hz
      · cases (PMF.mem_support_pure_iff ..).mp hz
        exact ⟨.inl rfl,Nat.zero_le _⟩
      · obtain ⟨c,_,rfl⟩ := (PMF.mem_support_map_iff ..).mp hz
        refine ⟨.inl rfl,?_⟩
        simp only [ciphertext_length,answerBound]
        omega

theorem limited_inv (ρ : Seed κ) (p : Pair κ) (b : Bool) (q : Query) (s : Session κ)
    (hq : q.2.length ≤ budget κ) (hs : Fits s) (z : Bits × Session κ)
    (hz : z ∈ (limited ρ p b q s).support) : Fits z.2 ∧ z.1.length ≤ answerBound κ := by
  obtain ⟨t,ht,rfl⟩ := (PMF.mem_support_map_iff ..).mp hz
  obtain ⟨hc,hl⟩ := step_shape ρ p b q s t ht
  refine ⟨⟨by simp [truncate],fun e he ↦ ?_⟩,hl⟩
  have hm : e ∈ t.2.cache := List.mem_of_mem_take he
  rcases hc with h | ⟨A,h⟩ <;> rw [h] at hm
  · exact hs.2 e hm
  · rcases List.mem_cons.mp hm with rfl | h'
    · exact hq
    · exact hs.2 e h'

open ProbOracleComp in
theorem limited_eq (ρ : Seed κ) (p : Pair κ) (b : Bool) {α : Type} (P : Program α)
    {n : ℕ} (hp : P.IsQueryBounded n) (s : Session κ) (h : s.cache.length + n ≤ budget κ) :
    runWith (limited ρ p b) P s = runWith (respond ρ p b (masks p)) P s := by
  induction P using ProbOracleComp.induction generalizing n s with
  | pure a => simp
  | sample_bind i k ih =>
    rw [sample_unifFin] at hp
    have hc := (OracleComp.IsCostBounded.liftBind_iff
      (spec := probOracleSpec (fun _ : Query ↦ Bits)) (α := α) (n := n)
      (cost := Sum.elim (fun _ ↦ 0) (fun _ ↦ 1)) (q := Sum.inl i) (cont := k)).mp hp
    rw [runWith_sample_bind,runWith_sample_bind]
    exact congrArg _ (funext fun a ↦ ih a (hc.2 a) s h)
  | query_bind q k ih =>
    have hc := (OracleComp.IsCostBounded.liftBind_iff
      (spec := probOracleSpec (fun _ : Query ↦ Bits)) (α := α) (n := n)
      (cost := Sum.elim (fun _ ↦ 0) (fun _ ↦ 1)) (q := Sum.inr q) (cont := k)).mp hp
    simp only [Sum.elim_inr] at hc
    simp only [runWith_bind,runWith_query,limited,PMF.bind_map,Function.comp_def]
    apply PMF.bind_congr_support
    intro z hz
    have hlen : z.2.cache.length ≤ s.cache.length + 1 := by
      rcases (step_shape ρ p b q s z hz).1 with he | ⟨A,he⟩ <;> simp [he]
    rw [truncate_eq (by omega)]
    exact ih z.1 (hc.2 z.1) z.2 (by omega)

theorem run_limited (ρ : Seed κ) (p : Pair κ) (b : Bool) (M : Machine 5)
    (hm : M.time ≤ budget κ) :
    M.runWith (limited ρ p b) (input κ) {} =
      M.runWith (respond ρ p b (masks p)) (input κ) {} :=
  limited_eq ρ p b _ (M.machine.query_bounds_runOracle M.time (input κ)).1 _
    (by simpa using hm)

end CPA
end

end SigabaNeo.Examples.RegevPKE
