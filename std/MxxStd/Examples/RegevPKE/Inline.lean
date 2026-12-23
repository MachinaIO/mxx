import MxxStd.Examples.RegevPKE.Challenge
import MxxStd.Machines.Inline.SupportInv

/-! # Running an arbitrary adversary with compiled oracle handlers -/

namespace SigabaNeo.Examples.RegevPKE.Handler
open SigabaNeo.Tape SigabaNeo.Tape.Prog SigabaNeo.Inline SigabaNeo.DSL
open Cslib Cslib.Probability Code ROM CPA
open scoped SigabaNeo.Tape.Prog

variable {κ : ℕ}

noncomputable section

def routines (κ : ℕ) (b : Bool) (o : Fin 5) : Routine (81+3) :=
  Routine.ofXProg (.prog (routineP κ b o)) (fun _ ↦ workspace κ)

def tableSize (κ : ℕ) (b : Bool) := 1 + ∑ o : Fin 5, (9 + (routineP κ b o).size)

def stepTime (κ : ℕ) (b : Bool) :=
  tableSize κ b * (2 * (workspace κ + tableSize κ b) + 5)^8

def inline (κ : ℕ) (b : Bool) (M : Machine 5) : Machine :=
  M.inlineOracleInit (routines κ b) (input κ) (stateBound κ) (stepTime κ b) (answerBound κ)

theorem routine_states (b : Bool) (o : Fin 5) :
    (routines κ b o).states = (routineP κ b o).size := by
  change Fintype.card (XProg.prog (routineP κ b o)).State = _
  rw [XProg.card_state,XProg.size_prog]

theorem time_le (b : Bool) (o : Fin 5) : (routines κ b o).time ≤ stepTime κ b := by
  have h : (routineP κ b o).size ≤ tableSize κ b :=
    calc
      _ ≤ 9 + (routineP κ b o).size := Nat.le_add_left ..
      _ ≤ ∑ i : Fin 5, (9 + (routineP κ b i).size) :=
        Finset.single_le_sum (f := fun i ↦ 9 + (routineP κ b i).size)
          (fun _ _ ↦ Nat.zero_le _) (Finset.mem_univ o)
      _ ≤ _ := Nat.le_add_left ..
  have ht := ((checked b o (κ := κ)).loops.resources _ (workspace κ)
    (fun _ ↦ workspace κ) (fun _ ↦ le_rfl)).1
  apply ht.trans
  unfold stepTime
  gcongr

theorem handles (M : Machine 5) (hm : M.time ≤ budget κ) (ρ : Seed κ) (p : Pair κ) (b : Bool) :
    Handles M (routines κ b) (limited ρ p b) (encode ρ p) CPA.Fits
      (stepTime κ b) (answerBound κ) where
  time_le := time_le b
  runs := by
    intro o x s hx hs
    have hw : Tape.Fits (frame x [] (encode ρ p s)) (fun _ ↦ workspace κ) := by
      have hl := encode_length ρ p hs
      intro i
      simp only [frame,layout,workspace]
      split_ifs <;> first | exact Nat.zero_le _ | omega
    have hr := Routine.runs_ofXProg (.prog (routineP κ b o)) (checked b o).wf _ _ hw
    rw [XProg.law_prog,law_routine ρ p x s b hs (hx.trans hm)] at hr
    exact hr
  inv := fun o x s hx hs ↦ limited_inv ρ p b (o,x) s (hx.trans hm) hs

theorem run_inline (M : Machine 5) (hm : M.time ≤ budget κ)
    (ρ : Seed κ) (p : Pair κ) (b : Bool) :
    (inline κ b M).run (encode ρ p {}) =
      (M.runWith (limited ρ p b) (input κ) {}).map fun z ↦ pairOut z.1 (encode ρ p z.2) :=
  M.run_inlineOracleInit _ _ _ _ _ _ _ _ (handles M hm ρ p b)
    (fun _ ↦ encode_length ρ p) _ (fits_empty κ) _ rfl

theorem final_bounds (M : Machine 5) (hm : M.time ≤ budget κ)
    (ρ : Seed κ) (p : Pair κ) (b : Bool) (z : Bits × Session κ)
    (hz : z ∈ (M.runWith (limited ρ p b) (input κ) {}).support) :
    z.1.length ≤ budget κ ∧ (encode ρ p z.2).length ≤ stateBound κ := by
  obtain ⟨hl,hs⟩ := M.runWith_support_inv _ _ (fun o x s hx hs r hr ↦
    ((handles M hm ρ p b).inv o x s hx hs r hr).1) _ _ (fits_empty κ) z hz
  exact ⟨hl.trans hm,encode_length ρ p hs⟩

end

end SigabaNeo.Examples.RegevPKE.Handler
