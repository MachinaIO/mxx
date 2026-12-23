import MxxStd.Examples.RegevPKE.Interaction

/-!
# Recording and forgetting queries

The full transcript retains the DSL oracle logs. Its hash history includes
the internal call made by encryption. Projecting to a cache and a single
flag gives the small state used by the simulator for every adaptive program.
-/

namespace SigabaNeo.Examples.RegevPKE
open SigabaNeo.Lattices Cslib Cslib.Probability Matrix
open SigabaNeo.DSL SigabaNeo.Foundations
open ROM
noncomputable section
namespace CPA

structure Transcript (κ : ℕ) where
  log : History κ
  keys : List (Bits × Bits) := []
  calls : List (Bits × Bits) := []

variable {κ : ℕ}

def start (ρ : Seed κ) (p : Pair κ) : Transcript κ := ⟨[(List.ofFn ρ,p.1)],[],[]⟩

def compact (ρ : Seed κ) (s : Transcript κ) : Session κ :=
  ⟨book (List.ofFn ρ) s.log,!s.calls.isEmpty⟩

def valid (I : ROM.Impl) (ρ : Seed κ) (p : Pair κ) (s : Transcript κ) : Prop :=
  Good I s.log ∧ s.log.lookup (List.ofFn ρ) = some p.1

def sendCipher (ρ : Seed κ) (p : Pair κ) (s : Transcript κ) (q : Bits)
    (c : CT κ) : Bits × Transcript κ :=
  (ciphertext c,{s with
    log := s.log ++ [(List.ofFn ρ,p.1)]
    calls := s.calls ++ [(q,ciphertext c)]})

def record (ρ : Seed κ) (p : Pair κ) (b : Bool) : Responder (Transcript κ) :=
  fun q s ↦ match q.1.val with
  | 1 => (draw s.log q.2).map fun A ↦ (matrix A, {s with log := s.log ++ [(q.2,A)]})
  | 3 => PMF.pure (pk ρ p,{s with keys := s.keys ++ [(q.2,pk ρ p)]})
  | 4 => match (fromBits q.2 : Option (Bool × Bool)) with
    | none => PMF.pure ([],s)
    | some v =>
      if s.calls.isEmpty then (unif (Coins (rows κ))).map fun r ↦
        sendCipher ρ p s q.2 (encrypt p (choose b v) r)
      else PMF.pure ([],s)
  | _ => PMF.pure ([],s)

variable {I : ROM.Impl} {ρ : Seed κ} {p : Pair κ} {s : Transcript κ}

theorem valid_start (hg : Good I ([] : History κ)) (ρ : Seed κ) (p : Pair κ) :
    valid I ρ p (start ρ p) := by
  have hm : p.1 ∈ (draw [] (List.ofFn ρ)).support := by simp [draw,unif]
  exact ⟨extend hg hm,recorded hm⟩

theorem valid_append (hs : valid I ρ p s) {x : Bits} {A : ArrayA κ}
    (ha : A ∈ (draw s.log x).support) :
    valid I ρ p {s with log := s.log ++ [(x,A)]} := by
  refine ⟨extend hs.1 ha,?_⟩
  simp only [MerklePuzzle.Interface.lookup_append,hs.2]
  rfl

theorem preserve (I : ROM.Impl) (ρ : Seed κ) (p : Pair κ) (b : Bool)
    (q : Query) (s : Transcript κ) (hs : valid I ρ p s) (a : Bits) (t : Transcript κ)
    (ht : (a,t) ∈ (record ρ p b q s).support) : valid I ρ p t := by
  rcases q with ⟨o,x⟩
  fin_cases o
  · cases (PMF.mem_support_pure_iff ..).mp ht
    exact hs
  · obtain ⟨A,ha,h⟩ := (PMF.mem_support_map_iff ..).mp ht
    cases h
    exact valid_append hs ha
  · cases (PMF.mem_support_pure_iff ..).mp ht
    exact hs
  · cases (PMF.mem_support_pure_iff ..).mp ht
    exact hs
  · change (a,t) ∈ (match (fromBits x : Option (Bool × Bool)) with
      | none => PMF.pure (([] : Bits),s)
      | some v => if s.calls.isEmpty then (unif (Coins (rows κ))).map fun r ↦
          sendCipher ρ p s x (encrypt p (choose b v) r)
        else PMF.pure ([],s)).support at ht
    split at ht
    · cases (PMF.mem_support_pure_iff ..).mp ht
      exact hs
    · split at ht
      · obtain ⟨r,_,h⟩ := (PMF.mem_support_map_iff ..).mp ht
        cases h
        have hm : p.1 ∈ (draw s.log (List.ofFn ρ)).support := by simp [draw,hs.2]
        exact valid_append hs hm
      · cases (PMF.mem_support_pure_iff ..).mp ht
        exact hs

theorem project_hash (hs : valid I ρ p s) (x : Bits) :
    (draw s.log x).map (fun A ↦ (matrix A,compact ρ {s with log := s.log ++ [(x,A)]})) =
      hash ρ p.1 x (compact ρ s) := by
  by_cases hx : x = List.ofFn ρ
  · subst x
    simp [draw,hs.2,hash,compact,book_add,store]
  · simp only [hash,hx,ite_false,compact, book_add, store,book_lookup _ _ _ hx, draw]
    cases s.log.lookup x <;> simp

theorem project (I : ROM.Impl) (ρ : Seed κ) (p : Pair κ) (b : Bool)
    (q : Query) (s : Transcript κ) (hs : valid I ρ p s) :
    (record ρ p b q s).map (fun (a,t) ↦ (a,compact ρ t)) =
      respond ρ p b (masks p) q (compact ρ s) := by
  rcases q with ⟨o,x⟩
  fin_cases o
  · exact PMF.pure_map ..
  · simp only [record, PMF.map_comp]
    exact project_hash hs x
  · exact PMF.pure_map ..
  · exact PMF.pure_map ..
  · simp only [record, respond]
    cases (fromBits x : Option (Bool × Bool))
    · exact PMF.pure_map ..
    · cases hc : s.calls <;>
        simp [hc,compact,sendCipher,book_add,store,masks,encrypt,PMF.map_comp,Function.comp_def]

theorem compact_start (ρ : Seed κ) (p : Pair κ) : compact ρ (start ρ p) = {} := by
  simp [compact,start,book,store]

theorem interaction_record (M : Machine 5) (b : Bool) (ρ : Seed κ) (p : Pair κ)
    (hg : Good I ([] : History κ)) :
    (M.runWith (record ρ p b) (input κ) (start ρ p)).map Prod.fst =
      interaction M b ρ p (masks p) := by
  have he := ProbOracleComp.runWith_map_state_of_invariant _ _ _ _
    (preserve I ρ p b) (project I ρ p b) (M.machine.runOracle M.time (input κ)) _
    (valid_start hg ρ p)
  unfold interaction Machine.runWith
  rw [compact_start] at he
  rw [← he,PMF.map_comp]
  rfl

end CPA
end

end SigabaNeo.Examples.RegevPKE
