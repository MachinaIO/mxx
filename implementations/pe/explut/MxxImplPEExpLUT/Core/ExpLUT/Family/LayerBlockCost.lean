import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerBlockCertificate

/-! Symbolic sweep bounds for the repeated arithmetic blocks. -/
namespace AdvancedEncryption.ExpLUT.LayerFamily
open SigabaNeo SigabaNeo.Tape Tape.Prog Tape.Sym Prog EncW EncTight
open Tape.Prog.SpecT

def blockEnv (D : Dims) (M n : ℕ) := vars M D.N D.K (gD D) (2^D.b) (D.mb + D.K) n
noncomputable def capacity (S t : ℕ) := max (loaderCapacity S t) (2^address S)
noncomputable def environment (S t : ℕ) := blockEnv (dimensions (address S) (t+1)) (capacity S t) (t+1)

theorem env_degrees (S : ℕ) : Degrees (environment S) blockWeights := by
  let b := address S
  have hn : PolyCost (fun n => (dimensions b n).N) 2 := ⟨_,ring_size_upper b⟩
  have hk : PolyCost (fun n => (dimensions b n).K) 2 :=
    ⟨1024*(b+16)^2,fun n => by change 1024*((b+16)*(n+1))^2 ≤ _; rw [mul_pow,←mul_assoc]⟩
  have hu : PolyCost (unitSize b) 1 := ⟨b+16,fun _ => by simp [unitSize]⟩
  have hm : PolyCost (fun n => (dimensions b n).mb) 4 :=
    ((PolyCost.const 3).mul (hn.mul hk)).add ((PolyCost.const 408).mul hu)
  have hg : PolyCost (fun n => gD (dimensions b n)) 2 :=
    (PolyCost.const 1).add (((PolyCost.const 2).mul hn).div _)
  exact .cons ((loader_capacity_degree S).max (.const _)) (.cons hn.succIndex (.cons hk.succIndex
    (.cons hg.succIndex (.cons (.const (2^b)) (.cons (hm.add hk).succIndex (.cons
      (show PolyCost (fun n : ℕ => n+1) 1 from ⟨1, by simp⟩) .nil))))))

private def blockTime {k} (p : Tape.Prog k) (σ : Asg) (ρ : List ℕ) (W : ℕ) :=
  (2*top ρ+3)*pEval ρ (sweepWork p σ) +
    2*((W+1)*(2*(top ρ+(W+1))+5)) + 2*(2*top ρ+3)

theorem helper_rounds (D : Dims) (M n j r : ℕ) (hw : 2^D.b ≤ M) (hj : j+r ≤ D.b) :
    let ρ := blockEnv D M n
    TB (helperPairsP D j r) ρ σHE σHE
      (r*blockTime hBlkP σHE ρ (2^D.b) + (2*M+3)) := by
  let ρ := blockEnv D M n
  induction r generalizing j with
  | zero =>
    simpa only [Nat.zero_mul,Nat.zero_add,helperPairsP, show top ρ = M from rfl] using TB.cpSelf 0 ρ σHE
  | succ r ih =>
    have wa : (List.replicate (2^j) false).length ≤ 2^D.b := by
      simp only [List.length_replicate]; exact Nat.pow_le_pow_right (by decide) (by omega)
    have wb : (List.replicate (2^D.b-2^j) false).length ≤ 2^D.b := by
      simp only [List.length_replicate]; exact Nat.sub_le ..
    have slotA : bnd ρ σHE (5 : Fin 69) = 2^D.b := by
      simp [ρ,blockEnv,vars,bnd,σHE,pn,mo,pEval,mEval,aGet]
    have slotB : bnd ρ σHE (6 : Fin 69) = 2^D.b := by
      simp [ρ,blockEnv,vars,bnd,σHE,pn,mo,pEval,mEval,aGet]
    have run := round_layout (block_layout helper_restores ρ) 5 6 _ _
      (wa.trans_eq slotA.symm) (wb.trans_eq slotB.symm) wa wb hw
    have first : TB (helperRoundP D j) ρ σHE σHE (blockTime hBlkP σHE ρ (2^D.b)) := by
      simpa only [helperRoundP,blockTime,Nat.add_assoc] using run
    simpa only [helperPairsP,Nat.succ_mul,Nat.add_assoc,Nat.add_left_comm,Nat.add_comm] using
      first.seq (ih (j+1) (by omega))


theorem aut_rounds (D : Dims) (M n j r : ℕ) (hw : 2^D.b ≤ M) (hj : j+r ≤ D.b) :
    let ρ := blockEnv D M n
    TB (autBlocksP D j r) ρ σAE σAE
      (r*blockTime autBlkP σAE ρ (2^D.b) + (2*M+3)) := by
  let ρ := blockEnv D M n
  induction r generalizing j with
  | zero =>
    simpa only [Nat.zero_mul,Nat.zero_add,autBlocksP, show top ρ = M from rfl] using TB.cpSelf 0 ρ σAE
  | succ r ih =>
    have wa : (List.replicate (2^j) false).length ≤ 2^D.b := by
      simp only [List.length_replicate]; exact Nat.pow_le_pow_right (by decide) (by omega)
    have wb : (List.replicate (2^D.b-2^j) false).length ≤ 2^D.b := by
      simp only [List.length_replicate]; exact Nat.sub_le ..
    have slotA : bnd ρ σAE (7 : Fin 85) = 2^D.b := by
      simp [ρ,blockEnv,vars,bnd,σAE,pn,mo,pEval,mEval,aGet]
    have slotB : bnd ρ σAE (8 : Fin 85) = 2^D.b := by
      simp [ρ,blockEnv,vars,bnd,σAE,pn,mo,pEval,mEval,aGet]
    have run := round_layout (block_layout aut_restores ρ) 7 8 _ _
      (wa.trans_eq slotA.symm) (wb.trans_eq slotB.symm) wa wb hw
    have first : TB (autRoundP D j) ρ σAE σAE (blockTime autBlkP σAE ρ (2^D.b)) := by
      simpa only [autRoundP,blockTime,Nat.add_assoc] using run
    simpa only [autBlocksP,Nat.succ_mul,Nat.add_assoc,Nat.add_left_comm,Nat.add_comm] using
      first.seq (ih (j+1) (by omega))


set_option maxHeartbeats 1200000 in
attribute [local irreducible] PolyCost in
private theorem phase_degree {k} {p : Tape.Prog k} {σ : Asg} {d : ℕ}
    (S : ℕ) (hd : pDegree blockWeights (sweepWork p σ) ≤ d) :
    PolyCost (fun t => (address S)*blockTime p σ (environment S t) (2^address S) +
      (2*capacity S t+3)) (11+d) := by
  have topCost : PolyCost (capacity S) 11 := (loader_capacity_degree S).max (.const _)
  have prim := ((PolyCost.const 2).mul topCost).add (.const 3)
  have h := ((env_degrees S).polyCost (sweepWork p σ)).weaken hd
  let w := 2^address S+1
  have lit := (PolyCost.const 2).mul ((PolyCost.const w).mul (((PolyCost.const 2).mul
    (topCost.add (.const w))).add (.const 5)))
  apply (((PolyCost.const (address S)).mul (((prim.mul h).add lit).add ((PolyCost.const 2).mul prim))).add prim).weaken
  simp only [Nat.zero_add,Nat.max_zero]
  omega


set_option maxRecDepth 12000 in
set_option maxHeartbeats 4000000 in
private theorem helper_slots (D : Dims) (n S M : ℕ) (j : Fin 69) (hj : j.val < 16)
    (small : j.val ≠ 0 ∧ j.val ≠ 2 ∧ j.val ≠ 3) :
    initB (EncW.Layer.encInitOps D n S) (fun _ => 0) (helperSlot j) ≤
      bnd (blockEnv D M n) σHE j := by
  obtain ⟨j,h⟩ := j
  change j < 16 at hj
  change j ≠ 0 ∧ j ≠ 2 ∧ j ≠ 3 at small
  interval_cases j <;> try omega
  all_goals simp only [EncW.Layer.encInitOps,EncW.Layer.publicInitOps,EncW.Layer.coinInitOps,
    EncW.Layer.templateInitOps,finRange8,zeroInit,List.map_cons,List.map_nil,List.cons_append,
    List.nil_append,initB]
  all_goals norm_num [Function.update_apply, bSlot,helperSlot,autSlot,tailSlot,phaseSlot,Fin.ext_iff,
    bnd,aGet,σHE,pNK,pK,pN,pn,pm,p2NKK,mo,pC,pEval,mEval,blockEnv,vars,List.getD,length_wd]
  all_goals (apply le_of_eq; ring)

private theorem helper_fits (D : Dims) (n S M : ℕ) (l : Fin 69 → ℕ)
    (cap : ∀ i, l i ≤ M) (init : ∀ i, l i ≤ initB (EncW.Layer.encInitOps D n S) (fun _ => 0) (helperSlot i))
    (j : Fin 69) : l j ≤ bnd (blockEnv D M n) σHE j := by
  have fallback (hg : aGet σHE j.val = pTop) : l j ≤ bnd (blockEnv D M n) σHE j := by
    rw [bnd,hg,pEval_of_isTop (p := pTop) rfl]
    exact cap j
  by_cases hj : j.val < 16
  · by_cases small : j.val ≠ 0 ∧ j.val ≠ 2 ∧ j.val ≠ 3
    · exact (init j).trans (helper_slots _ _ _ _ _ hj small)
    · apply fallback
      have e : j.val = 0 ∨ j.val = 2 ∨ j.val = 3 := by omega
      rcases e with h | h | h <;> rw [h] <;> rfl
  · apply fallback
    unfold σHE aGet
    rw [List.getD_eq_getElem?_getD,List.getElem?_append_right (by change 16 ≤ j.val; omega)]
    change ((List.replicate 53 pTop)[j.val-16]?).getD [] = pTop
    simp only [List.getElem?_replicate,ite_eq_left (by omega : j.val-16 < 53),Option.getD_some]

set_option maxRecDepth 12000 in
set_option maxHeartbeats 4000000 in
private theorem aut_slots (D : Dims) (n S M : ℕ) (j : Fin 85) (hj : j.val < 20)
    (small : j.val ≠ 0 ∧ j.val ≠ 2 ∧ j.val ≠ 3 ∧ j.val ≠ 4 ∧ j.val ≠ 5) :
    initB (EncW.Layer.encInitOps D n S) (fun _ => 0) (autSlot j) ≤
      bnd (blockEnv D M n) σAE j := by
  obtain ⟨j,h⟩ := j
  change j < 20 at hj
  change j ≠ 0 ∧ j ≠ 2 ∧ j ≠ 3 ∧ j ≠ 4 ∧ j ≠ 5 at small
  interval_cases j <;> try omega
  all_goals simp only [EncW.Layer.encInitOps,EncW.Layer.publicInitOps,EncW.Layer.coinInitOps,
    EncW.Layer.templateInitOps,finRange8,zeroInit,List.map_cons,List.map_nil,List.cons_append,
    List.nil_append,initB]
  all_goals norm_num [Function.update_apply, bSlot,helperSlot,autSlot,tailSlot,phaseSlot,Fin.ext_iff,
    bnd,aGet,σAE,pNK,pK,pN,pn,pm,p2NKK,mo,pC,pEval,mEval,blockEnv,vars,List.getD,length_wd]
  all_goals (apply le_of_eq; ring)

private theorem aut_fits (D : Dims) (n S M : ℕ) (l : Fin 85 → ℕ)
    (cap : ∀ i, l i ≤ M) (init : ∀ i, l i ≤ initB (EncW.Layer.encInitOps D n S) (fun _ => 0) (autSlot i))
    (j : Fin 85) : l j ≤ bnd (blockEnv D M n) σAE j := by
  have fallback (hg : aGet σAE j.val = pTop) : l j ≤ bnd (blockEnv D M n) σAE j := by
    rw [bnd,hg,pEval_of_isTop (p := pTop) rfl]
    exact cap j
  by_cases hj : j.val < 20
  · by_cases small : j.val ≠ 0 ∧ j.val ≠ 2 ∧ j.val ≠ 3 ∧ j.val ≠ 4 ∧ j.val ≠ 5
    · exact (init j).trans (aut_slots _ _ _ _ _ hj small)
    · apply fallback
      have e : j.val = 0 ∨ j.val = 2 ∨ j.val = 3 ∨ j.val = 4 ∨ j.val = 5 := by omega
      rcases e with h | h | h | h | h <;> rw [h] <;> rfl
  · apply fallback
    unfold σAE aGet
    rw [List.getD_eq_getElem?_getD,List.getElem?_append_right (by change 20 ≤ j.val; omega)]
    change ((List.replicate 65 pTop)[j.val-20]?).getD [] = pTop
    simp only [List.getElem?_replicate,ite_eq_left (by omega : j.val-20 < 65),Option.getD_some]

noncomputable def afterRow (S : ℕ) (hS : 0 < S) (t : ℕ) :=
  lenBoundT (map (coreTape ∘ bSlot) mrowP) (arithmeticEntry S hS t)

private theorem after_row_space (S : ℕ) (hS : 0 < S) (t : ℕ) :
    ∀ i, afterRow S hS t i ≤ capacity S t :=
  Sym.lenBoundT_le_const _ (noGrow_mrowP.map _) fun i =>
    ((loader_bounds_at_entry S hS t).2.1 i).trans (le_max_left ..)

theorem row_off {k} (slot : Fin k → Fin 321) (j : Fin k)
    (sep : ∀ i, bSlot i ≠ slot j) (S : ℕ) (hS : 0 < S) (t : ℕ) :
    afterRow S hS t (coreTape (slot j)) = arithmeticEntry S hS t (coreTape (slot j)) :=
  lenBoundT_map_off _ _ (fun i e => sep i (coreTape_inj e)) _

set_option maxHeartbeats 6400000 in
theorem helper_clock_degree (S : ℕ) (hS : 0 < S) :
    PolyCost (fun t => timeBoundT (map (coreTape ∘ helperSlot)
      (helperPairsP (dimensions (address S) (t+1)) 0 (address S))) (afterRow S hS t)) 21 := by
  apply (phase_degree S helper_sweeps).mono
  intro t
  let D := dimensions (address S) (t+1)
  let ρ := environment S t
  have e := helper_rounds D (capacity S t) (t+1) 0 D.b (le_max_right ..) (by omega)
  apply (e 326 _ (coreTape_inj.comp helperSlot_inj) _ _ (after_row_space S hS t)).2.2
  intro j
  by_cases hz : j = 0
  · subst j
    change _ ≤ pEval ρ pTop
    rw [pEval_of_isTop (p := pTop) rfl]
    exact after_row_space S hS t _
  · change afterRow S hS t (coreTape (helperSlot j)) ≤ _
    rw [row_off helperSlot j (fun i => phaseSlot_separate (by decide) (by decide) (by decide) i j hz)]
    exact helper_fits D (t+1) S (capacity S t) (fun j => arithmeticEntry S hS t (coreTape (helperSlot j)))
      (fun i => ((loader_bounds_at_entry S hS t).2.1 _).trans (le_max_left ..))
      (fun i => (loader_bounds_at_entry S hS t).1 _) j

noncomputable def afterHelpers (S : ℕ) (hS : 0 < S) (t : ℕ) :=
  lenBoundT (map (coreTape ∘ helperSlot) (helperPairsP (dimensions (address S) (t+1)) 0 (address S)))
    (afterRow S hS t)

theorem after_helpers_off {k} (slot : Fin k → Fin 321) (j : Fin k)
    (hb : ∀ i, bSlot i ≠ slot j) (hh : ∀ i, helperSlot i ≠ slot j) (S : ℕ) (hS : 0 < S) (t : ℕ) :
    afterHelpers S hS t (coreTape (slot j)) = arithmeticEntry S hS t (coreTape (slot j)) := by
  unfold afterHelpers
  rw [lenBoundT_map_off (coreTape ∘ helperSlot) _ (fun i e => hh i (coreTape_inj e)),row_off _ _ hb]

set_option maxHeartbeats 6400000 in
theorem aut_clock_degree (S : ℕ) (hS : 0 < S) :
    PolyCost (fun t => timeBoundT (map (coreTape ∘ autSlot)
      (autBlocksP (dimensions (address S) (t+1)) 0 (address S))) (afterHelpers S hS t)) 25 := by
  apply (phase_degree S aut_sweeps).mono
  intro t
  let D := dimensions (address S) (t+1)
  let ρ := environment S t
  have fit : ∀ i, afterHelpers S hS t i ≤ capacity S t :=
    helper_space (D := D) _ (le_max_right ..) 0 D.b (by omega) _ (after_row_space S hS t)
  have e := aut_rounds D (capacity S t) (t+1) 0 D.b (le_max_right ..) (by omega)
  apply (e 326 _ (coreTape_inj.comp autSlot_inj) _ _ fit).2.2
  intro j
  by_cases hz : j = 0
  · subst j
    change _ ≤ pEval ρ pTop
    rw [pEval_of_isTop (p := pTop) rfl]
    exact fit _
  · change afterHelpers S hS t (coreTape (autSlot j)) ≤ _
    rw [after_helpers_off autSlot j (fun i => phaseSlot_separate (by decide) (by decide) (by decide) i j hz)
      (fun i => phaseSlot_separate (by decide) (by decide) (by decide) i j hz)]
    exact aut_fits D (t+1) S (capacity S t) (fun j => arithmeticEntry S hS t (coreTape (autSlot j)))
      (fun i => ((loader_bounds_at_entry S hS t).2.1 _).trans (le_max_left ..))
      (fun i => (loader_bounds_at_entry S hS t).1 _) j

end AdvancedEncryption.ExpLUT.LayerFamily
