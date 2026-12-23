import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerBlockCost
import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerTailCertificate

namespace AdvancedEncryption.ExpLUT.LayerFamily
open SigabaNeo SigabaNeo.Tape Tape.Prog Tape.Sym Prog EncW EncTight
open Tape.Prog.SpecT

private def stageClock (ρ : List ℕ) (w : Poly) := (2*top ρ+3)*pEval ρ w
private def finalClock (ρ : List ℕ) :=
  stageClock ρ (sweepWork cinbotP tailRegisters) + (stageClock ρ innerWork +
    (stageClock ρ (sweepWork c0P tailRegisters) + stageClock ρ (sweepWork cmP tailRegisters)))

private theorem tail_layout (ρ : List ℕ) : TB tailP ρ tailRegisters tailRegisters (finalClock ρ) :=
  (block_layout bottom_restores ρ).seq ((cin_layout ρ).seq ((block_layout constant_restores ρ).seq
    (block_layout message_restores ρ)))

set_option maxHeartbeats 6400000 in
attribute [local irreducible] PolyCost in
private theorem final_degree (S : ℕ) : PolyCost (fun t => finalClock (environment S t)) 26 := by
  have h := env_degrees S
  have hm : PolyCost (capacity S) 11 := (loader_capacity_degree S).max (.const _)
  have prim := ((PolyCost.const 2).mul hm).add (.const 3)
  have inner := (h.polyCost (sweepWork cinBody innerRegisters)).weaken inner_sweeps
  have nvar := h.polyCost layerVariable
  have ndeg : pDegree blockWeights layerVariable = 1 := by decide
  rw [ndeg] at nvar
  have innerCost : PolyCost (fun t => stageClock (environment S t) innerWork) 26 := by
    simp only [stageClock,innerWork,pEval_pAdd,pEval_pMul,pEval_pC]
    exact prim.mul ((PolyCost.const 1).add ((nvar.mul (inner.add (.const 2))).add (.const 1)))
  exact (prim.mul ((h.polyCost _).weaken bottom_sweeps)).add
    (innerCost.add ((prim.mul ((h.polyCost _).weaken constant_sweeps)).add
      (prim.mul ((h.polyCost _).weaken message_sweeps))))

set_option maxRecDepth 12000 in
set_option maxHeartbeats 6000000 in
private theorem tail_slots (D : Dims) (n S M : ℕ) (j : Fin 104) (hj : 15 ≤ j.val ∧ j.val < 39 ∨ j.val = 1) :
    initB (EncW.Layer.encInitOps D n S) (fun _ => 0) (tailSlot j) ≤ bnd (blockEnv D M n) tailRegisters j := by
  obtain ⟨j,h⟩ := j
  change 15 ≤ j ∧ j < 39 ∨ j = 1 at hj
  have h39 : j < 39 := by omega
  interval_cases j <;> try omega
  all_goals simp only [EncW.Layer.encInitOps,EncW.Layer.publicInitOps,EncW.Layer.coinInitOps,
    EncW.Layer.templateInitOps,finRange8,zeroInit,List.map_cons,List.map_nil,List.cons_append,
    List.nil_append,initB]
  all_goals norm_num [Function.update_apply, bSlot,helperSlot,autSlot,tailSlot,phaseSlot,Fin.ext_iff,
    bnd,aGet,tailRegisters,tailLayout,pNK,pK,pN,pn,pm,p2NKK,mo,pC,pEval,mEval,blockEnv,vars,
    List.getD,length_wd,layerVariable,EncW.Layer.rotationLength_eq]
  all_goals first | omega | (apply le_of_eq; ring)

private theorem tail_fits (D : Dims) (n S M : ℕ) (l : Fin 104 → ℕ) (cap : ∀ i, l i ≤ M)
    (init : ∀ i, l i ≤ initB (EncW.Layer.encInitOps D n S) (fun _ => 0) (tailSlot i)) (j : Fin 104) :
    l j ≤ bnd (blockEnv D M n) tailRegisters j := by
  by_cases hj : 15 ≤ j.val ∧ j.val < 39 ∨ j.val = 1
  · exact (init j).trans (tail_slots _ _ _ _ _ hj)
  have hg : aGet tailRegisters j.val = pTop := by
    by_cases small : j.val < 39
    · obtain ⟨j,h⟩ := j
      change j < 39 at small
      change ¬(15 ≤ j ∧ j < 39 ∨ j = 1) at hj
      interval_cases j <;> first | rfl | omega
    · unfold tailRegisters tailLayout aGet
      rw [List.getD_eq_getElem?_getD,List.getElem?_append_right (by change 39 ≤ j.val; omega)]
      change ((List.replicate 65 pTop)[j.val-39]?).getD [] = pTop
      simp only [List.getElem?_replicate,ite_eq_left (by omega : j.val-39 < 65),Option.getD_some]
  rw [bnd,hg,pEval_of_isTop (p := pTop) rfl]
  exact cap j

set_option maxHeartbeats 6400000 in
theorem final_clock_degree (S : ℕ) (hS : 0 < S) :
    PolyCost (fun t => timeBoundT (map (coreTape ∘ tailSlot) tailP)
      (tailEntry (dimensions (address S) (t+1)) (t+1) S (loaderEntry S hS t))) 26 := by
  apply (final_degree S).mono
  intro t
  let D := dimensions (address S) (t+1)
  let l := tailEntry D (t+1) S (loaderEntry S hS t)
  have fit : ∀ i, l i ≤ capacity S t := tail_entry_space S hS t
  apply (tail_layout (environment S t) 326 _ (coreTape_inj.comp tailSlot_inj) l _ fit).2.2
  intro j
  by_cases hz : j = 0
  · subst j
    change _ ≤ pEval (environment S t) pTop
    rw [pEval_of_isTop (p := pTop) rfl]
    exact fit _
  · change lenBoundT (map (coreTape ∘ autSlot) (autBlocksP D 0 D.b))
      (afterHelpers S hS t) (coreTape (tailSlot j)) ≤ _
    have apart (i : Fin 85) : autSlot i ≠ tailSlot j :=
      phaseSlot_separate (by decide) (by decide) (by decide) i j hz
    rw [lenBoundT_map_off (coreTape ∘ autSlot) _ (fun i e => apart i (coreTape_inj e)),
      after_helpers_off tailSlot j (fun i => phaseSlot_separate (by decide) (by decide) (by decide) i j hz)
        (fun i => phaseSlot_separate (by decide) (by decide) (by decide) i j hz)]
    exact tail_fits D (t+1) S (capacity S t) (fun j => arithmeticEntry S hS t (coreTape (tailSlot j)))
      (fun i => ((loader_bounds_at_entry S hS t).2.1 _).trans (le_max_left ..))
      (fun i => (loader_bounds_at_entry S hS t).1 _) j

end AdvancedEncryption.ExpLUT.LayerFamily
