import MxxStd.Foundations.PolyUHF.Framed
import MxxStd.Foundations.PolyUHF.Lengths
import MxxStd.Machines.ExecutionWords

/-!
# Compiled binary polynomial hashes

The input is the primitive's complete parameter word, key and message. The
machine contains the feedback word for this index. The execution cost includes
the corresponding transition table and a witnessed worst-case run.
-/

namespace SigabaNeo.Foundations.PolyUHF.Binary

open SigabaNeo.Tape

noncomputable def machine (puf : Bool) (κ : ℕ) : Machine :=
  FramedKit.machineC (program puf (feedback (width κ))) 0 1
    (clock puf (width κ) (inputLen puf κ))

noncomputable def impl {Alg : Type} (sig : Alg → AlgSig) (puf : Bool) (κ : ℕ) : Impl sig where
  machine _ := machine puf κ
  deterministic _ _ := FramedKit.deterministic_machineC _ (coinFree_program _ _) 0 1 _

theorem machine_run (puf : Bool) (κ : ℕ) (x : List Bool) (hx : x.length ≤ inputLen puf κ) :
    (machine puf κ).run x =
      PMF.pure (Prog.run (program puf (feedback (width κ))).flat (inputStore 0 x) 1) := by
  have ht := time_le_clock puf (feedback (width κ)) (inputLen puf κ)
    (by rw [length_feedback]; exact width_le_inputLen _ _)
  rw [length_feedback] at ht
  rw [machine, FramedKit.run_machineC _ (wf_program _ _) 0 1 ht x hx,
    FramedKit.law_eq_run_flat_of_coinFree _ (coinFree_program _ _), PMF.pure_map]

private theorem length_call (pw k m : List Bool) :
    (encodeTuple [pw, k, m]).length = 2 * pw.length + 2 * k.length + 2 * m.length + 3 := by
  simp only [Prog.encodeTuple_cons, Prog.encodeTuple_nil, List.length_append, Prog.length_frame,
    List.length_nil]
  ring

/-- For every admitted call the decoded answer is exactly the specified field polynomial. -/
theorem hashIs {Alg : Type} {sig : Alg → AlgSig} (a : Alg) (ha : (sig a).outputs.length = 1)
    (puf : Bool) (κ : ℕ) :
    UHF.HashIs (params puf κ).keyLen (params puf κ).msgLens
      (fun k m ↦ DSL.AlgCall.ofImpl (impl sig puf κ) a
        (UHF.boundParamsWord (params puf κ)) [k, m]) (hash puf (width κ)) := by
  intro k m hk hm
  obtain ⟨v, hv, hm⟩ := isMsg.mp hm
  have hx : (encodeTuple [UHF.boundParamsWord (params puf κ), k, m]).length ≤ inputLen puf κ := by
    rw [length_call, inputLen, hk, hm]
    gcongr
  have hk' : (feedback (width κ)).length ≤ k.length := by
    rw [length_feedback, hk]
    simp only [params]
    split <;> omega
  change (impl sig puf κ).run a _ _ = _
  simp only [Impl.run, impl, machine_run _ _ _ hx, PMF.pure_map, ha]
  rw [run_program _ _ _ _ _ hk', digest_eq puf k m hk v (hv.trans (le_max_right _ _)) hm,
    show (1 : ℕ) = [hash puf (width κ) k m].length from rfl, decodeTuple_encodeTuple]

/-- Including the four states added around the compiled program. -/
def stateCount (puf : Bool) (κ : ℕ) : ℕ :=
  60 * width κ + (if puf then 3098 else 2478) + 4

def charged (puf : Bool) (κ : ℕ) : ℕ :=
  clock puf (width κ) (inputLen puf κ) +
    6 * stateCount puf κ * 3 ^ 9 * 3 ^ 0 * Machine.entryBits 9 (stateCount puf κ) 0

/-- The raw-input loader can spend the full clock. -/
theorem executionCost_eq (puf : Bool) (κ : ℕ) (c : Fin 0 × List Bool → ℕ) :
    (machine puf κ).executionCost c = charged puf κ := by
  rw [machine, (Trace.full_machineC _ _ _ _).cost c, FramedKit.cost_machineC, program_size,
    length_feedback]
  rfl

private theorem width_poly : PolyCost width 1 := (PolyCost.const 1).max PolyCost.index

private theorem hashT_poly (puf : Bool) :
    PolyCost (fun κ ↦ hashT puf (width κ) (8 * inputLen puf κ)) 5 := by
  have hw : PolyCost (fun κ ↦ workload puf (width κ)) 2 := by
    cases puf
    · exact ((PolyCost.const 6).add ((PolyCost.const 14).mul width_poly)).add
        ((PolyCost.const 11).mul (width_poly.pow 2))
    · exact ((PolyCost.const 16).add ((PolyCost.const 25).mul width_poly)).add
        ((PolyCost.const 11).mul (width_poly.pow 2))
  have hM := (PolyCost.const 8).mul (inputLen_poly puf)
  have hn := width_poly.add (PolyCost.const 1)
  exact (hn.mul (((PolyCost.const 2).mul (hM.add hn)).add (PolyCost.const 5))).add
    ((((PolyCost.const 2).mul hM).add (PolyCost.const 3)).mul hw)

/-- The degree-six term comes from the quadratic reader on a cubic parameter encoding.
The field computation, including the literal, contributes at most degree five. -/
theorem charged_poly (puf : Bool) : PolyCost (charged puf) 6 := by
  have hL := inputLen_poly puf
  have ht : PolyCost (fun κ ↦ clock puf (width κ) (inputLen puf κ)) 6 := by
    simp only [clock_eq]
    exact ((((PolyCost.const 1956).mul (hL.pow 2)).add ((PolyCost.const 694).mul hL)).add
      (PolyCost.const 75)).add (hashT_poly puf)
  have hs : PolyCost (stateCount puf) 1 :=
    (((PolyCost.const 60).mul width_poly).add (PolyCost.const (if puf then 3098 else 2478))).add
      (PolyCost.const 4)
  have he : PolyCost (fun κ ↦ Machine.entryBits 9 (stateCount puf κ) 0) 1 :=
    (PolyCost.const (4 + 4 * 9 + 4 * 0 + Nat.size 0)).add hs.size
  exact ht.add (((((PolyCost.const 6).mul hs).mul (PolyCost.const (3 ^ 9))).mul
    (PolyCost.const (3 ^ 0))).mul he)

theorem pow_le_charged (puf : Bool) (κ : ℕ) : κ ^ 6 ≤ charged puf κ := by
  have h := Nat.pow_le_pow_left (cube_le_inputLen puf κ) 2
  rw [← pow_mul] at h
  rw [charged, clock_eq]
  exact h.trans (by omega)

theorem tight_cost (puf : Bool) :
    TightCost (fun κ ↦ (machine puf κ).executionCost (Oracle.none.queryCost κ))
      (.polynomial 6 (by decide)) := by
  have heq : (fun κ ↦ (machine puf κ).executionCost (Oracle.none.queryCost κ)) =
      charged puf := funext fun κ ↦ executionCost_eq puf κ _
  rw [heq]
  apply TightCost.of_polynomial (a := ((6 : ℕ) : ℚ)) (by decide)
    ((charged_poly puf).costLe (by decide)) 1
  apply Filter.Eventually.of_forall
  intro κ
  rw [Rat.cast_natCast, Real.rpow_natCast, one_mul]
  exact_mod_cast pow_le_charged puf κ

end SigabaNeo.Foundations.PolyUHF.Binary
