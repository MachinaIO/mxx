import MxxStd.Examples.RegevPKE.Machines
import MxxStd.Foundations.MerklePuzzle.Interface

/-!
# The shared random oracle, conditioned on its public history

The shared-table bridge applies to whole interactive programs. Test a
particular reply with a program that continues only on that reply. Equality
of the two test probabilities gives equality of the conditional experiments
whenever the reply has positive probability. This avoids imposing any
condition on the oracle's behaviour at unreachable histories.
-/

namespace SigabaNeo.Examples.RegevPKE
open SigabaNeo.Lattices Cslib Cslib.Probability Matrix
open SigabaNeo.DSL SigabaNeo.Foundations
open SigabaNeo.MerklePuzzle.Interface

noncomputable section
namespace ROM

abbrev Impl := OracleImpl oracle.ops
abbrev ext (I : Impl) := Ext.of oracle I
abbrev ideal (κ : ℕ) := roExt (lazyImpl matrixBits κ)
abbrev History (κ : ℕ) := List (Bits × ArrayA κ)

variable {κ : ℕ}

def raw (h : History κ) := h.map fun e ↦ (e.1, matrix e.2)
def view (h : History κ) := histOf (raw h)

theorem view_add (h : History κ) (x : Bits) (A : ArrayA κ) :
    view (h ++ [(x,A)]) = view h ++ [(0,x,matrix A)] := by
  simp [view, raw, histOf]

def outcome (E : Ext) (log : List ExtEntry) (p : OProg Bool) : PMF Bool :=
  (ProbOracleComp.runWith (pubQuery E) p log).map Prod.fst

def Good (I : Impl) (h : History κ) : Prop :=
  ∀ p : OProg Bool, outcome (ext I) (view h) p true = outcome (ideal κ) (view h) p true

private theorem query_join (J : OracleImpl 2) (K : OracleImpl 0) (q : Fin 2 × Bits) :
    pubQuery (ext (J.append K)) q = pubQuery (roExt J) q := by
  funext log
  rcases q with ⟨i,x⟩
  fin_cases i
  · change ((ext (J.append K)).answer log (0,x)).map _ =
      ((roExt J).answer log (0,x)).map _
    exact congrArg (PMF.map (fun a ↦ (a,log ++ [(0,x,a)]))) (append_zero_apply J K log 0 (by decide) x)
  · rfl

theorem initial {I : ℕ → Impl} (hI : oracle.Holds I) (κ : ℕ) :
    Good (I κ) ([] : History κ) := by
  obtain ⟨J,K,hJ,_,rfl⟩ := hI
  intro p
  have h := (progProb_congr (query_join (J κ) (K κ)) p).trans (ro_bridge hJ κ p)
  unfold progProb prob at h
  have e : {b : Bool | id b = true} = {true} := rfl
  rw [e, PMF.toOuterMeasure_apply_singleton, PMF.toOuterMeasure_apply_singleton] at h
  exact (ENNReal.toReal_eq_toReal_iff' (PMF.apply_ne_top _ _) (PMF.apply_ne_top _ _)).mp h

def test (x a : Bits) (p : OProg Bool) : OProg Bool := do
  let y ← ProbOracleComp.query (⟨0,Nat.zero_lt_two⟩,x)
  if y = a then p else pure false

private theorem test_law (E : Ext) (hE : 0 < E.ops ∧ E.isPublic 0 = true)
    (log : List ExtEntry) (x a : Bits) (p : OProg Bool) :
    outcome E log (test x a p) true =
      E.answer log (0,x) a * outcome E (log ++ [(0,x,a)]) p true := by
  have hq : pubQuery E ((⟨0,Nat.zero_lt_two⟩ : Fin O.ops),x) log =
      (E.answer log (0,x)).map (fun b ↦ (b,log ++ [(0,x,b)])) := by
    change E.query false 0 x log = _
    rw [Ext.query, ite_eq_left ⟨hE.1, .inr hE.2⟩]
  unfold outcome test
  rw [ProbOracleComp.runWith_bind, ProbOracleComp.runWith_query, hq, PMF.bind_map,
      PMF.map_bind, PMF.bind_apply, tsum_eq_single a]
  · simp only [Function.comp_apply, ite_true]
  · intro b hb
    simp [hb, ProbOracleComp.runWith_pure]

theorem answer {I : Impl} {h : History κ} (hg : Good I h) (x : Bits) :
    (ext I).answer (view h) (0,x) = (ideal κ).answer (view h) (0,x) := by
  ext a
  have he := hg (test x a (pure true))
  rw [test_law _ ⟨Nat.zero_lt_two,rfl⟩,test_law _ ⟨Nat.zero_lt_two,rfl⟩] at he
  simpa [outcome, ProbOracleComp.runWith_pure] using he

def draw (h : History κ) (x : Bits) : PMF (ArrayA κ) :=
  match h.lookup x with
  | some A => PMF.pure A
  | none => unif (ArrayA κ)

theorem raw_lookup (h : History κ) (x : Bits) :
    (raw h).lookup x = (h.lookup x).map matrix := by
  induction h with
  | nil => rfl
  | cons e h ih =>
    by_cases he : x = e.1
    · simp [raw, List.lookup, he]
    · have hne : (x == e.1) = false := by simpa using he
      simp [raw, List.lookup, hne] at ih ⊢
      exact ih

private theorem uniform_bits_matrix (κ : ℕ) :
    (uniform (BitVec (matrixBits κ))).map bits = (unif (ArrayA κ)).map matrix := by
  rw [uniform_matrix]
  let k := matrixBits κ
  refine Encode.uniform_map_enc (⟨bits,HasBits.bits_injective,?_⟩ : Encode.FixedEnc (BitVec k) k) ?_
  · intro b
    exact List.length_ofFn (f := fun i : Fin k ↦ b.getLsbD i.val)
  · rw [Fintype.card_eq_nat_card, Nat.card_congr (⟨BitVec.toFin, BitVec.ofFin, fun _ ↦ rfl,
      fun _ ↦ rfl⟩ : BitVec k ≃ Fin (2 ^ k)), Nat.card_eq_fintype_card, Fintype.card_fin]

theorem ideal_answer (h : History κ) (x : Bits) :
    (ideal κ).answer (view h) (0,x) = (draw h x).map matrix := by
  rw [view, roExt_answer_histOf_zero, lazyImpl_histOf, raw_lookup]
  unfold draw
  cases h.lookup x
  · exact uniform_bits_matrix κ
  · simp

theorem query {I : Impl} {h : History κ} (hg : Good I h) (x : Bits) :
    (ext I).query false 0 x (view h) =
      (draw h x).map fun A ↦ (matrix A, view (h ++ [(x,A)])) := by
  rw [Ext.query, ite_eq_left ⟨Nat.zero_lt_two, Or.inr rfl⟩,answer hg,ideal_answer,PMF.map_comp]
  simp [Function.comp_def, view_add]

theorem extend {I : Impl} {h : History κ} (hg : Good I h) {x : Bits} {A : ArrayA κ}
    (ha : A ∈ (draw h x).support) : Good I (h ++ [(x,A)]) := by
  intro p
  have he := hg (test x (matrix A) p)
  rw [test_law _ ⟨Nat.zero_lt_two,rfl⟩, test_law _ ⟨Nat.zero_lt_two,rfl⟩, answer hg x] at he
  have hm : matrix A ∈ ((ideal κ).answer (view h) (0,x)).support := by
    rw [ideal_answer,PMF.mem_support_map_iff]
    exact ⟨A,ha,rfl⟩
  rw [view_add]
  exact (ENNReal.mul_right_inj hm (PMF.apply_ne_top _ _)).mp he

theorem recorded {h : History κ} {x : Bits} {A : ArrayA κ} (ha : A ∈ (draw h x).support) :
    (h ++ [(x,A)]).lookup x = some A := by
  rw [lookup_append]
  unfold draw at ha
  split at ha
  · rename_i B hb
    obtain rfl : A = B := by simpa using ha
    rw [hb]
    rfl
  · rename_i hn
    simp [hn,List.lookup]

theorem repeat_query {I : Impl} {h : History κ} (hg : Good I h) {x : Bits} {A : ArrayA κ}
    (hit : h.lookup x = some A) :
    (ext I).query false 0 x (view h) = PMF.pure (matrix A, view (h ++ [(x,A)])) := by
  simp [query hg,draw,hit]

end ROM
end

end SigabaNeo.Examples.RegevPKE
