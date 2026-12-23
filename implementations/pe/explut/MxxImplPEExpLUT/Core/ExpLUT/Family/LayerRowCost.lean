import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerOutputCost
import SigabaNeoStd.Machines.Prog.WeightedPolynomial

namespace AdvancedEncryption.ExpLUT.LayerFamily
open SigabaNeo SigabaNeo.Tape Tape.Prog Tape.Sym Prog EncW
open SigabaNeo.Tape.Prog.SpecT SigabaNeo.Encode

private def columns (D : Dims) := D.mb + D.K
private noncomputable def rowEnv (S t : ℕ) :=
  let D := dimensions (address S) (t+1)
  vars (loaderCapacity S t) D.N D.K (columns D) 0 0 0

private theorem column_count (D : Dims) :
    (Enum.list (α := BCol (Wb D) D.K)).length = columns D := by
  change ((Enum.list (α := Fin D.mb)).map Sum.inl ++ (Enum.list (α := Fin D.K)).map Sum.inr).length = _
  simp [columns,len_fin]

private theorem row_env_degrees (S : ℕ) : Degrees (rowEnv S) [11,2,2,4,0,0,0] := by
  let b := address S
  have hn : PolyCost (fun n => (dimensions b n).N) 2 := ⟨_,ring_size_upper b⟩
  have hk : PolyCost (fun n => (dimensions b n).K) 2 :=
    ⟨1024*(b+16)^2,fun n => by change 1024*((b+16)*(n+1))^2 ≤ _; rw [mul_pow,←mul_assoc]⟩
  have hu : PolyCost (unitSize b) 1 := ⟨b+16,fun _ => by simp [unitSize]⟩
  have hm : PolyCost (fun n => (dimensions b n).mb) 4 :=
    ((PolyCost.const 3).mul (hn.mul hk)).add ((PolyCost.const 408).mul hu)
  exact .cons (loader_capacity_degree S) (.cons hn.succIndex (.cons hk.succIndex
    (.cons (hm.add hk).succIndex (.cons (.const 0) (.cons (.const 0) (.cons (.const 0) .nil))))))

set_option maxRecDepth 12000 in
set_option maxHeartbeats 4000000 in
private theorem row_loader_slots (D : Dims) (n S M : ℕ) (j : Fin 66) (hj : j.val < 14)
    (small : j.val ≠ 0 ∧ j.val ≠ 4 ∧ j.val ≠ 5) :
    EncTight.initB (EncW.Layer.encInitOps D n S) (fun _ => 0) (bSlot j) ≤
      bnd (vars M D.N D.K (columns D) 0 0 0) σM j := by
  obtain ⟨j,h⟩ := j
  change j < 14 at hj
  change j ≠ 0 ∧ j ≠ 4 ∧ j ≠ 5 at small
  interval_cases j <;> try omega
  all_goals simp only [EncW.Layer.encInitOps,EncW.Layer.publicInitOps,EncW.Layer.coinInitOps,
    EncW.Layer.templateInitOps,finRange8,zeroInit,column_count,List.map_cons,List.map_nil,List.cons_append,
    List.nil_append,EncTight.initB]
  all_goals norm_num [Function.update_apply, bSlot,helperSlot,autSlot,tailSlot,phaseSlot, Fin.ext_iff,
    bnd, aGet, σM, σM',pNK,pK,pN,pm,p2NKK,mo,pEval,mEval,vars,List.getD]
  all_goals (apply le_of_eq; ring)

private theorem row_fits_aux (D : Dims) (n S M : ℕ) (l : Fin 66 → ℕ)
    (cap : ∀ j, l j ≤ M)
    (init : ∀ j, l j ≤ EncTight.initB (EncW.Layer.encInitOps D n S) (fun _ => 0) (bSlot j))
    (j : Fin 66) : l j ≤ bnd (vars M D.N D.K (columns D) 0 0 0) σM j := by
  have fallback (hg : aGet σM j.val = pTop) : l j ≤ bnd (vars M D.N D.K (columns D) 0 0 0) σM j := by
    rw [bnd,hg,pEval_of_isTop (p := pTop) rfl]
    exact cap j
  by_cases hj : j.val < 14
  · by_cases small : j.val ≠ 0 ∧ j.val ≠ 4 ∧ j.val ≠ 5
    · exact (init j).trans (row_loader_slots _ _ _ _ _ hj small)
    · apply fallback
      have e : j.val = 0 ∨ j.val = 4 ∨ j.val = 5 := by omega
      rcases e with h | h | h <;> rw [h] <;> rfl
  · apply fallback
    have len : σM'.length = 14 := rfl
    simp only [σM, aGet, List.getD_eq_getElem?_getD,
      List.getElem?_append_right (by omega : σM'.length ≤ j.val),len,List.getElem?_replicate,
      ite_eq_left (by omega : j.val-14 < 52),Option.getD_some]

private theorem row_fits (S : ℕ) (hS : 0 < S) (t : ℕ) (j : Fin 66) :
    arithmeticEntry S hS t (coreTape (bSlot j)) ≤ bnd (rowEnv S t) σM j :=
  row_fits_aux (dimensions (address S) (t+1)) (t+1) S (loaderCapacity S t)
    (fun j => arithmeticEntry S hS t (coreTape (bSlot j)))
    (fun j => (loader_bounds_at_entry S hS t).2.1 (coreTape (bSlot j)))
    (fun j => (loader_bounds_at_entry S hS t).1 (bSlot j)) j

/-- The full first matrix-row phase costs O(n^23) on the compiled loader's tapes. -/
theorem first_row_clock_degree (S : ℕ) (hS : 0 < S) :
    PolyCost (fun t => timeBoundT (map (coreTape ∘ bSlot) mrowP) (arithmeticEntry S hS t)) 23 := by
  have h := (row_env_degrees S).polyCost wM
  have degree : pDegree [11,2,2,4,0,0,0] wM = 12 := by decide
  rw [degree] at h
  apply ((((PolyCost.const 2).mul (loader_capacity_degree S)).add (.const 3)).mul h).mono
  intro t
  exact ((sound_of_check check_mrowP) (rowEnv S t) 326 _ (coreTape_inj.comp bSlot_inj) _
    (row_fits S hS t) (loader_bounds_at_entry S hS t).2.1).2

end AdvancedEncryption.ExpLUT.LayerFamily
