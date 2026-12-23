import MxxStd.Examples.RegevPKE.Interaction
import MxxStd.Examples.RegevPKE.Leftover

/-!
# An adaptive, single challenge

Moving the unshifted ciphertext to the beginning of the interaction lets us
apply the leftover hash lemma to the joint law of the key and the mask.
In the uniform game we move the draw back to the challenge, where translation
invariance applies even when the messages depend on earlier responses.
-/

namespace SigabaNeo.Examples.RegevPKE
open SigabaNeo.Lattices Cslib Cslib.Probability Matrix
open SigabaNeo.DSL SigabaNeo.Foundations
open ROM
noncomputable section
namespace CPA

variable {κ : ℕ} (ρ : Seed κ) (p : Pair κ)

private theorem hash_spent (x : Bits) (s : Session κ) (z : Bits × Session κ)
    (hz : z ∈ (hash ρ p.1 x s).support) : z.2.spent = s.spent := by
  unfold hash at hz
  split at hz
  · cases (PMF.mem_support_pure_iff ..).mp hz
    rfl
  · split at hz
    · cases (PMF.mem_support_pure_iff ..).mp hz
      rfl
    · obtain ⟨_,_,rfl⟩ := (PMF.mem_support_map_iff ..).mp hz
      rfl

private theorem cases_query (q : Query) (s : Session κ) :
    (∃ L : PMF (Bits × Session κ), (∀ b D, respond ρ p b D q s = L) ∧
      ∀ z ∈ L.support, z.2.spent = s.spent) ∨
    (s.spent = false ∧ ∃ v, ∀ b D, respond ρ p b D q s =
      D.map fun c ↦ (ciphertext (shift (choose b v) c),{s with spent := true})) := by
  have idle : ∀ w : Bits, ∀ z ∈ (PMF.pure (w,s)).support, z.2.spent = s.spent := by
    rintro w z hz
    cases (PMF.mem_support_pure_iff ..).mp hz
    rfl
  rcases q with ⟨o,x⟩
  fin_cases o
  · exact .inl ⟨_,fun _ _ ↦ rfl, idle []⟩
  · exact .inl ⟨_,fun _ _ ↦ rfl, hash_spent ρ p x s⟩
  · exact .inl ⟨_,fun _ _ ↦ rfl, idle []⟩
  · exact .inl ⟨_,fun _ _ ↦ rfl, idle (pk ρ p)⟩
  · simp only [respond]
    cases (fromBits x : Option (Bool × Bool)) with
    | none => exact .inl ⟨_,fun _ _ ↦ rfl,idle []⟩
    | some v =>
      cases h : s.spent
      · exact .inr ⟨rfl,v,fun _ _ ↦ rfl⟩
      · exact .inl ⟨_,fun _ _ ↦ rfl,fun z hz ↦ (idle [] z hz).trans h⟩

open ProbOracleComp in
private theorem spent {α : Type} (P : Program α) (s : Session κ) (hs : s.spent = true)
    (b : Bool) (D D' : PMF (CT κ)) :
    runWith (respond ρ p b D) P s = runWith (respond ρ p b D') P s := by
  induction P using ProbOracleComp.induction generalizing s with
  | pure a => simp
  | sample_bind n k ih => simp only [runWith_sample_bind,ih _ _ hs]
  | query_bind q k ih =>
    obtain ⟨L,hL,hl⟩ | ⟨hf,_⟩ := cases_query ρ p q s
    · simp only [runWith_bind,runWith_query,hL]
      exact PMF.bind_congr_support _ fun z hz ↦ ih z.1 z.2 ((hl z hz).trans hs)
    · simp [hs] at hf

open ProbOracleComp in
theorem draw_early {α : Type} (P : Program α) (s : Session κ) (b : Bool) (D : PMF (CT κ)) :
    runWith (respond ρ p b D) P s =
      D.bind fun c ↦ runWith (respond ρ p b (PMF.pure c)) P s := by
  induction P using ProbOracleComp.induction generalizing s with
  | pure a => simp
  | sample_bind n k ih =>
    simp only [runWith_sample_bind]
    rw [PMF.bind_comm D]
    exact congrArg _ (funext fun i ↦ ih i s)
  | query_bind q k ih =>
    simp only [runWith_bind,runWith_query]
    obtain ⟨L,hL,_⟩ | ⟨_,v,hv⟩ := cases_query ρ p q s
    · simp only [hL]
      rw [PMF.bind_comm D]
      exact congrArg _ (funext fun z ↦ ih z.1 z.2)
    · simp only [hv,PMF.bind_map,PMF.pure_bind,Function.comp_def]
      congr 1
      funext c
      exact spent ρ p _ _ rfl b _ _

theorem uniform_independent (b : Bool) :
    respond ρ p b (unif (CT κ)) = respond ρ p false (unif (CT κ)) := by
  funext q s
  obtain ⟨L,hL,_⟩ | ⟨_,v,hv⟩ := cases_query ρ p q s
  · rw [hL,hL]
  · have h (m : Bool) :
        (unif (CT κ)).map (fun c ↦ (ciphertext (shift m c),{s with spent := true})) =
        (unif (CT κ)).map (fun c ↦ (ciphertext c,{s with spent := true})) := by
      have he := congrArg (PMF.map fun c : CT κ ↦ (ciphertext c,{s with spent := true}))
        (uniform_shift m)
      rw [PMF.map_comp] at he
      exact he
    rw [hv,hv,h,h]

def fixed (M : Machine 5) (b : Bool) (z : Pair κ × CT κ) :=
  (unif (Seed κ)).bind fun seed ↦ interaction M b seed z.1 (PMF.pure z.2)

theorem early (M : Machine 5) (b : Bool) (p : Pair κ) (D : PMF (CT κ)) :
    ((unif (Seed κ)).bind fun seed ↦ interaction M b seed p D) =
      (D.map (p,·)).bind (fixed M b) := by
  simp only [interaction,Machine.runWith,fixed,PMF.bind_map,Function.comp_def]
  rw [PMF.bind_comm D]
  congr 1
  funext seed
  rw [draw_early,PMF.map_bind]

/-- The ideal law has no challenge bit. -/
def idealOutput (κ : ℕ) (M : Machine 5) : PMF Bits :=
  (randomKey κ).bind fun p ↦ (unif (Seed κ)).bind fun seed ↦
    interaction M false seed p (unif (CT κ))

theorem uniform_output (M : Machine 5) (b : Bool) :
    ((randomKey κ).bind fun p ↦ (unif (CT κ)).map (p,·)).bind (fixed M b) =
      idealOutput κ M := by
  rw [PMF.bind_bind,idealOutput]
  congr 1
  funext p
  rw [← early]
  simp only [interaction,uniform_independent]

def delta (κ : ℕ) := loss (rows κ) (dim κ) (width κ)

theorem output_close (κ : ℕ) (M : Machine 5) (b : Bool) :
    CloseTo ((randomKey κ).bind (simulate M b)) (idealOutput κ M) (ENNReal.ofReal (delta κ)) := by
  have hm : 0 < rows κ := by unfold rows; omega
  have h := (masks_close hm (dim κ) (width κ)).bind_left (fixed M b)
  rw [← uniform_output M b]
  have he : (randomKey κ).bind (simulate M b) =
      ((randomKey κ).bind fun p ↦ (masks p).map (p,·)).bind (fixed M b) := by
    rw [PMF.bind_bind]
    exact congrArg _ (funext fun p ↦ early M b p (masks p))
  rw [he]
  simp only [masks,PMF.map_comp,Function.comp_def]
  exact h

theorem statistical (κ : ℕ) (M : Machine 5) (b : Bool) :
    |prob ((randomKey κ).bind (simulate M b)) accepts - prob (idealOutput κ M) accepts| ≤
      delta κ :=
  CloseTo.abs_toReal_sub_le (loss_nonneg ..) (output_close κ M b) {w | accepts w = true}

end CPA
end

end SigabaNeo.Examples.RegevPKE
