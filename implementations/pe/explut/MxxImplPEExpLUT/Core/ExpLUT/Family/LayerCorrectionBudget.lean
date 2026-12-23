import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerCorrectionArithmetic

namespace AdvancedEncryption.ExpLUT.LayerFamily
open SigabaNeo SigabaNeo.Tape SigabaNeo.Tape.MVM AdvancedEncryption.ExpLUT.Prog

/-- The four dimension templates are immutable throughout a compiled coordinate pass. -/
def CorrectionTemplates (D : Dims) (v : Fin 105 → ℕ) : Prop :=
  ∀ j, 35 ≤ j.val → j.val ≤ 38 → v j = (enc D.N D.K (fun _ => []) j).length

theorem CorrectionTemplates.after {D : Dims} {v : Fin 105 → ℕ}
    (h : CorrectionTemplates D v) (p : Code) : CorrectionTemplates D ((compile p).lenBoundT v) :=
  fun j lo hi => (XProg.lenBoundT_of_preserves _ _ (compile_preserves_template lo hi p) v).trans (h j lo hi)

private def dotInput (D : Dims) (M : ℕ) (j : Fin 105) :=
  if 35 ≤ j.val ∧ j.val ≤ 38 then (enc D.N D.K (fun _ => []) j).length
  else if j = tR rZ then D.N*D.K
  else if j = tR rQc then D.K
  else if j = tR rQk then 2*D.N
  else M

noncomputable def correctionDotBudget (D : Dims) (M : ℕ) :=
  (compile autDotC).timeBoundT (dotInput D M)

theorem correction_dot_le_budget (D : Dims) (M : ℕ) (v : Fin 105 → ℕ)
    (shape : CorrectionTemplates D v) (fit : ∀ i, v i ≤ M)
    (z : v (tR rZ) ≤ D.N*D.K) (c : v (tR rQc) ≤ D.K) (e : v (tR rQk) ≤ 2*D.N) :
    (compile autDotC).timeBoundT v ≤ correctionDotBudget D M := by
  apply XProg.timeBoundT_mono
  intro j
  unfold dotInput
  split_ifs with h hz hc he
  · exact (shape j h.1 h.2).le
  · exact hz ▸ z
  · exact hc ▸ c
  · exact he ▸ e
  · exact fit j

theorem correction_dot_budget_degree (b : ℕ) (m : ℕ → ℕ) (hm : PolyCost m 11) :
    PolyCost (fun t => correctionDotBudget (dimensions b (t+1)) (m t)) 21 := by
  let D t := dimensions b (t+1)
  let v t := dotInput (D t) (m t)
  have hu : PolyCost (unitSize b) 1 := ⟨b+16,fun n => by simp [unitSize]⟩
  have hn₀ : PolyCost (fun n => (dimensions b n).N) 2 := ⟨_,ring_size_upper b⟩
  have hn := hn₀.succIndex
  have hk : PolyCost (fun t => (D t).K) 2 := ((PolyCost.const 1024).mul (hu.pow 2)).succIndex
  have hR := hn.mul hk
  let cap t := m t + (D t).K + 2*(D t).N + (D t).N*(D t).K
  have hcap : PolyCost cap 11 := ((hm.add hk).add ((PolyCost.const 2).mul hn)).add hR
  have fit (t) (j : Fin 105) : v t j ≤ cap t := by
    dsimp only [v,dotInput,cap]
    split_ifs with h
    · have cases : j = 35 ∨ j = 36 ∨ j = 37 ∨ j = 38 := by
        rcases h with ⟨a,b⟩
        rcases (by omega : j.val = 35 ∨ j.val = 36 ∨ j.val = 37 ∨ j.val = 38) with e|e|e|e
        all_goals first | exact Or.inl (Fin.ext e) | exact Or.inr (Or.inl (Fin.ext e))
                         | exact Or.inr (Or.inr (Or.inl (Fin.ext e))) | exact Or.inr (Or.inr (Or.inr (Fin.ext e)))
      rcases cases with rfl|rfl|rfl|rfl <;> simp [MVM.enc,MVM.encX] <;> omega
    all_goals omega
  have shape t : CorrectionTemplates (D t) (v t) := by
    intro j lo hi; simp [v,dotInput,lo,hi]
  have z t : v t (tR rZ) = (D t).N*(D t).K := by simp [v,dotInput,tR]
  have c t : v t (tR rQc) = (D t).K := by simp [v,dotInput,tR]
  have e t : v t (tR rQk) = 2*(D t).N := by simp [v,dotInput,tR]
  have widths := WordClock.widths_of_dimensions b (hcap.mono fun t => Tape.Prog.supB_le_of (fit t))
    hn hk shape (fun t => (z t).le)
  let R t := (D t).N*(D t).K
  let M t := cap t + (D t).K*R t
  have full : PolyCost M 11 := hcap.add (hk.mul hR)
  exact correction_aut_dot_degree (v := v) (M := M) (R := R) widths full (fun t j => (fit t j).trans (Nat.le_add_right ..))
    (fun t => (shape t 37 (by decide) (by decide)).le.trans (by simp [R,MVM.enc,MVM.encX]))
    (fun t => by rw [c]; exact Nat.add_le_add_right (fit t _) _)
    (hk.mono fun t => (c t).le) (((PolyCost.const 2).mul hn).mono fun t => (e t).le)

end AdvancedEncryption.ExpLUT.LayerFamily
