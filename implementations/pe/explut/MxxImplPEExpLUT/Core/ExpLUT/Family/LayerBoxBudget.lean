import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerKeyWordClock
import MxxImplPEExpLUT.Core.ExpLUT.Prog.KeyBoxLoop

namespace AdvancedEncryption.ExpLUT.LayerFamily.BoxBudget
open SigabaNeo SigabaNeo.Tape Tape.MVM Tape.Prog Tape.Prog.PackedDegree AdvancedEncryption.ExpLUT.Prog

abbrev digitOps := Code.seq (.op .dig rTd rTa rDi) (.seq (.op .add rFa rFa rTd)
  (.seq (.op .dig rTd rTnb rDi) (.op .add rFa rFa rTd)))
abbrev startOps := Code.seq boxLoadC (.seq (.op .add rTa rTx rRR)
  (.seq (.op .sub rTnb rRR rTx) (.seq (.cp rDi rTBk) (.cp rDc rTKB))))

def Templates (D : Dims) (v : Fin 105 → ℕ) : Prop :=
  ∀ j, 35 ≤ j.val → j.val ≤ 38 → v j ≤ (enc D.N D.K (fun _ => []) j).length

theorem Templates.after {D : Dims} {v} (h : Templates D v) (p : Code) :
    Templates D ((compile p).lenBoundT v) := fun j lo hi =>
  (XProg.lenBoundT_of_preserves _ _ (compile_preserves_template lo hi p) v).le.trans (h j lo hi)

theorem Templates.down {D : Dims} {v w : Fin 105 → ℕ} (h : Templates D v)
    (smaller : ∀ j, w j ≤ v j) : Templates D w := fun j lo hi => (smaller j).trans (h j lo hi)

private def input (D : Dims) (M : ℕ) (digit : Bool) (j : Fin 105) :=
  if 35 ≤ j.val ∧ j.val ≤ 38 then (enc D.N D.K (fun _ => []) j).length
  else if digit ∧ j = tR rDi then D.K else M

noncomputable def budget (D : Dims) (M : ℕ) (digit : Bool) :=
  (compile (if digit then digitOps else startOps)).timeBoundT (input D M digit)

theorem bounded (D : Dims) (M : ℕ) (digit : Bool) (v : Fin 105 → ℕ)
    (shape : Templates D v) (fit : ∀ j, v j ≤ M) (idx : digit → v (tR rDi) ≤ D.K) :
    (compile (if digit then digitOps else startOps)).timeBoundT v ≤ budget D M digit := by
  apply XProg.timeBoundT_mono
  intro j
  unfold input
  split_ifs with h h
  · exact shape j h.1 h.2
  · exact h.2 ▸ idx h.1
  · exact fit j

private def rank (digit : Bool) (j : ℕ) := if j = 35 ∨ j = 36 then 2 else
  if j = 37 ∨ j = 38 then 4 else if digit ∧ j = (tR rDi).val then 2 else 11
private def layout (digit : Bool) := (List.range 105).foldr (fun j s => (2^(rank digit j+1)-1)+(s <<< 16)) 0

set_option maxRecDepth 120000
set_option maxHeartbeats 500000
noncomputable def fixedBudget (D : Dims) (M : ℕ) (p : Code) :=
  (compile p).timeBoundT (input D M false)

theorem fixed_le (D : Dims) (M : ℕ) (p : Code) (l : Fin 105 → ℕ)
    (shape : Templates D l) (fit : ∀ j, l j ≤ M) : (compile p).timeBoundT l ≤ fixedBudget D M p := by
  apply XProg.timeBoundT_mono
  intro j
  simp only [input,Bool.false_eq_true,false_and,ite_false]
  split
  · exact shape j (by omega) (by omega)
  · exact fit j

def cert (p : Code) (d : ℕ) := closed 11 5 (layout false) d (compile p).flat

private theorem input_degrees (b : ℕ) (m : ℕ → ℕ) (hm : PolyCost m 11) (digit : Bool) :
    FitsDegrees (fun j : Fin 105 => grade 11 (layout digit) j.val)
      (fun t => input (dimensions b (t+1)) (m t) digit) := by
  let D t := dimensions b (t+1)
  let v t := input (D t) (m t) digit
  have hu : PolyCost (unitSize b) 1 := ⟨b+16,fun n => by simp [unitSize]⟩
  have hn₀ : PolyCost (fun n => (dimensions b n).N) 2 := ⟨_,ring_size_upper b⟩
  have hn := hn₀.succIndex
  have hk : PolyCost (fun t => (D t).K) 2 := ((PolyCost.const 1024).mul (hu.pow 2)).succIndex
  have shape : FitsDegrees (fun j : Fin 105 => grade 11 (layout digit) j.val) v := by
    have eq : ∀ j : Fin 105, grade 11 (layout digit) j.val = rank digit j.val := by cases digit <;> decide +kernel
    intro j; change PolyCost _ (grade 11 (layout digit) j.val); rw [eq]
    by_cases h : 35 ≤ j.val ∧ j.val ≤ 38
    · obtain ⟨lo,hi⟩ := h
      have cases : j = 35 ∨ j = 36 ∨ j = 37 ∨ j = 38 := by
        rcases (by omega : j.val = 35 ∨ j.val = 36 ∨ j.val = 37 ∨ j.val = 38) with e|e|e|e
        all_goals first | exact Or.inl (Fin.ext e) | exact Or.inr (Or.inl (Fin.ext e))
                         | exact Or.inr (Or.inr (Or.inl (Fin.ext e))) | exact Or.inr (Or.inr (Or.inr (Fin.ext e)))
      rcases cases with rfl|rfl|rfl|rfl
      all_goals simp [v,input,rank,MVM.enc,MVM.encX]
      exacts [hk,hn,hn.mul hk,hn.mul hk]
    · have n35 : j.val ≠ 35 := by omega
      have n36 : j.val ≠ 36 := by omega
      have n37 : j.val ≠ 37 := by omega
      have n38 : j.val ≠ 38 := by omega
      simp only [rank,n35,n36,n37,n38,or_self,ite_false,v,input,h,Fin.val_inj]
      split <;> first | exact hk | exact hm
  exact shape

theorem fixed_degree (b : ℕ) (m : ℕ → ℕ) (hm : PolyCost m 11) (p : Code) (d : ℕ)
    (ok : cert p d = true) :
    PolyCost (fun t => fixedBudget (dimensions b (t+1)) (m t) p) d :=
  ((DegreePhase.of_closed ok _ (input_degrees b m hm false)).1).mono fun t => XProg.timeBoundT_le_flat ..

private def counterInput (D : Dims) (M : ℕ) (r : Fin 64) (j : Fin 105) :=
  if j = tR r then min (input D M false j) D.K else input D M false j

noncomputable def counterBudget (D : Dims) (M : ℕ) (r : Fin 64) (p : Code) :=
  (compile p).timeBoundT (counterInput D M r)

theorem counter_le (D : Dims) (M : ℕ) (r : Fin 64) (p : Code) (l : Fin 105 → ℕ)
    (shape : Templates D l) (fit : ∀ j, l j ≤ M) (small : l (tR r) ≤ D.K) :
    (compile p).timeBoundT l ≤ counterBudget D M r p := by
  apply XProg.timeBoundT_mono
  intro j
  have base : l j ≤ input D M false j := by
    simp only [input,Bool.false_eq_true,false_and,ite_false]
    split <;> first | exact shape j (by omega) (by omega) | exact fit j
  unfold counterInput
  split
  next h => exact le_min base (h ▸ small)
  next => exact base

def counterCert (r : Fin 64) (p : Code) (d : ℕ) :=
  closed 11 5 (write (layout false) (tR r).val 7) d (compile p).flat

theorem counter_degree (b : ℕ) (m : ℕ → ℕ) (hm : PolyCost m 11) (r : Fin 64) (p : Code) (d : ℕ)
    (ok : counterCert r p d = true) :
    PolyCost (fun t => counterBudget (dimensions b (t+1)) (m t) r p) d := by
  let D t := dimensions b (t+1)
  let l t := counterInput (D t) (m t) r
  have fits : FitsDegrees (fun j : Fin 105 => grade 11 (layout false) j.val) l :=
    fun j => (input_degrees b m hm false j).mono fun t => by
      dsimp only [l,counterInput]; split <;> first | exact min_le_left .. | exact le_rfl
  have hu : PolyCost (unitSize b) 1 := ⟨b+16,fun n => by simp [unitSize]⟩
  have hk : PolyCost (fun t => (D t).K) 2 := ((PolyCost.const 1024).mul (hu.pow 2)).succIndex
  have small : PolyCost (fun t => l t (tR r)) 2 := hk.mono fun t => by simp [l,counterInput]
  have shape := FitsDegrees.write (v := 7) (tR r) (by decide) fits small
  exact ((DegreePhase.of_closed ok l shape).1).mono fun t => XProg.timeBoundT_le_flat ..

theorem degree (b : ℕ) (m : ℕ → ℕ) (hm : PolyCost m 11) (digit : Bool) :
    PolyCost (fun t => budget (dimensions b (t+1)) (m t) digit) (if digit then 20 else 22) := by
  have test : ∀ x : Bool, closed 11 5 (layout x) (if x then 20 else 22)
      (compile (if x then digitOps else startOps)).flat = true := by decide +kernel
  exact ((DegreePhase.of_closed (test digit) _ (input_degrees b m hm digit)).1).mono fun t => XProg.timeBoundT_le_flat ..

end AdvancedEncryption.ExpLUT.LayerFamily.BoxBudget
