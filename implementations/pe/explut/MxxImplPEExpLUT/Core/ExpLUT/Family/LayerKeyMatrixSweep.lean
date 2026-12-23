import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerKeyEvaluatorClock
import SigabaNeoStd.Machines.Prog.PackedDegree

namespace AdvancedEncryption.ExpLUT.LayerFamily
open SigabaNeo SigabaNeo.Tape SigabaNeo.Tape.MVM AdvancedEncryption.ExpLUT.Prog
open Tape.Prog.PackedDegree

def keyRegisterDegree : ℕ → ℕ
  | 35 | 36 | 68 | 72 | 98 | 102 | 103 => 2
  | 37 | 38 | 104 => 4
  | 62 | 63 | 64 | 65 | 66 => 0
  | _ => 11

def keyRegisterLayout := (List.range 105).foldr (fun j s => (2^(keyRegisterDegree j+1)-1)+(s <<< 16)) 0
private abbrev g (i : Fin 105) := grade 11 keyRegisterLayout i.val
private abbrev load := Code.cp rCst rTransitions
private abbrev step := stepK cfA
private abbrev scales (b t : ℕ) := dimensions b (t+1)

set_option maxRecDepth 100000
set_option maxHeartbeats 700000

private theorem step_clock {l : ℕ → Fin 105 → ℕ} (fit : ∀ k, PolyCost (fun t => l t k) (g k)) :
    PolyCost (fun t => (compile stepPre).timeBoundT (l t)) 25 := by
  have ok : closed 11 5 keyRegisterLayout 25 (compile stepPre).flat = true := by decide +kernel
  obtain ⟨C,pos,cap⟩ := common_input fit
  obtain ⟨f,hf,bound⟩ := closed_bound ok C pos
  exact hf.mono fun t => (XProg.timeBoundT_le_flat _ _).trans ((bound t _ (cap t)).1)

private theorem index_keeps (S : ℕ) (hS : 0 < S) (t j : ℕ) (i : Fin 105) (ne : i ≠ tR rCst)
    (pr : (compile step).Preserves i) (cp : (compile load).Preserves i) :
    keyLayerInput S hS t j i = keyEvalInput S hS t i := by
  unfold keyLayerInput
  rw [tailB,Function.update_of_ne ne,key_iterate_keeps _ _ _ ne pr]
  exact XProg.lenBoundT_of_preserves _ _ cp _

private theorem final_keeps (S : ℕ) (hS : 0 < S) (t : ℕ) (i : Fin 105) (ne : i ≠ tR rCst)
    (pr : (compile step).Preserves i) (cp : (compile load).Preserves i) :
    keyFinalLayerInput S hS t i = keyEvalInput S hS t i :=
  (XProg.lenBoundT_of_preserves _ _ (show (compile (.rep rCst step)).Preserves i from
    ⟨Ne.symm ne,pr⟩) _).trans (XProg.lenBoundT_of_preserves _ _ cp _)

theorem key_layer_grades (S : ℕ) (hS : 0 < S) (l : ℕ → Fin 105 → ℕ)
    (space : PolyCost (fun t => supB (l t)) 11)
    (keep : ∀ t i, i ≠ tR rCst → (compile step).Preserves i → (compile load).Preserves i →
      l t i = keyEvalInput S hS t i) (k : Fin 105) : PolyCost (fun t => l t k) (g k) := by
  have unpack : ∀ i : Fin 105, g i = keyRegisterDegree i.val := by decide +kernel
  rw [unpack]
  let b := address S
  let K t := (scales b t).K
  let N t := (scales b t).N
  have hk : PolyCost K 2 := ((PolyCost.const 1024).mul ((show PolyCost (unitSize b) 1 from
    ⟨b+16,fun n => by simp [unitSize]⟩).pow 2)).succIndex
  have hn : PolyCost N 2 := (show PolyCost (fun t => (dimensions b t).N) 2 from ⟨_,ring_size_upper b⟩).succIndex
  have reg (r : Fin 64) (hr : r ∈ [rT2K,rTK1,rTK,rZ,rKc,rT4K,rBit1,rTW,rTb,rTe,rTtab]) (w : ℕ → ℕ)
      (lit : ∀ t, (r,.zeros (w t)) ∈ matrixTemplates (scales b t) b (b*2^b) t) :
      ∀ t, l t (tR r) ≤ w t := by
    intro t
    have props : tR r ≠ tR rCst ∧ r ≠ rCst ∧ roS r = true ∧
        r ∈ [rBit1,rTe,rTW,rTb,rTK,rT4K,rTKNK,rT2K,rTK1,rZ,rKc,rTtab] := by
      simp only [List.mem_cons,List.not_mem_nil,or_false] at hr
      rcases hr with rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl <;> decide
    rw [keep t _ props.1
      (preserves_compile _ _ (stepK_writes cfA coefW_cfA _ props.2.2.1))
      (preserves_compile _ _ (by simp [Code.writes,Ne.symm props.2.1])),
      key_eval_template _ _ _ _ props.2.2.2]
    exact key_field_unary_bound _ _ _ _ _ (lit t)
  have dim (i : Fin 105) (lo : 35 ≤ i.val) (hi : i.val ≤ 38) (t : ℕ) :
      l t i = (MVM.enc (N t) (K t) (fun _ => []) i).length := by
    rw [keep t _ (by intro e; have := congrArg Fin.val e; change i.val = 41+rCst.val at this; omega)
      (compile_preserves_template lo hi _) (compile_preserves_template lo hi _)]
    exact key_eval_dimension S hS t i lo hi
  unfold keyRegisterDegree
  split
  all_goals first
    | exact space.mono fun t => le_supB _ _
    | have e : k = (35 : Fin 105) := Fin.ext (by assumption)
      subst k; exact hk.mono fun t => by rw [dim 35 (by decide) (by decide)]; simp [MVM.enc,MVM.encX]
    | have e : k = (36 : Fin 105) := Fin.ext (by assumption)
      subst k; exact hn.mono fun t => by rw [dim 36 (by decide) (by decide)]; simp [MVM.enc,MVM.encX]
    | have e : k = (37 : Fin 105) := Fin.ext (by assumption)
      subst k; exact (hn.mul hk).mono fun t => by rw [dim 37 (by decide) (by decide)]; simp [MVM.enc,MVM.encX]
    | have e : k = (38 : Fin 105) := Fin.ext (by assumption)
      subst k; exact (hn.mul hk).mono fun t => by rw [dim 38 (by decide) (by decide)]; simp [MVM.enc,MVM.encX]
    | have e : k = tR rT2K := Fin.ext (by assumption)
      subst k; exact ((PolyCost.const 2).mul hk).mono (reg _ (by decide) _ (fun t => by simp [matrixTemplates,K]))
    | have e : k = tR rTK1 := Fin.ext (by assumption)
      subst k; exact hk.mono fun t => (reg _ (by decide) (fun t => K t-1)
        (fun t => by simp [matrixTemplates,K]) t).trans (Nat.sub_le ..)
    | have e : k = tR rTK := Fin.ext (by assumption)
      subst k; exact hk.mono (reg _ (by decide) _ (fun t => by simp [matrixTemplates,K]))
    | have e : k = tR rZ := Fin.ext (by assumption)
      subst k; exact (hn.mul hk).mono (reg _ (by decide) _ (fun t => by simp [matrixTemplates,N,K]))

    | have e : k = tR rKc := Fin.ext (by assumption)
      subst k
      exact ((PolyCost.const 1).add ((PolyCost.const 2).mul hn)).mono fun t =>
        (reg rKc (by decide) (fun t => gD (scales b t)) (fun t => by simp [matrixTemplates]) t).trans
          (Nat.add_le_add_left (Nat.div_le_self ..) _)
    | have e : k = tR rT4K := Fin.ext (by assumption)
      subst k; exact ((PolyCost.const 4).mul hk).mono (reg _ (by decide) _ (fun t => by simp [matrixTemplates,K]))
    | have e : k = tR rBit1 := Fin.ext (by assumption)
      subst k; exact (PolyCost.const (1)).mono (reg _ (by decide) _ (fun t => by simp [matrixTemplates,dimensions,b]))
    | have e : k = tR rTW := Fin.ext (by assumption)
      subst k; exact (PolyCost.const (2^b)).mono (reg _ (by decide) _ (fun t => by simp [matrixTemplates,dimensions,b]))
    | have e : k = tR rTb := Fin.ext (by assumption)
      subst k; exact (PolyCost.const (b)).mono (reg _ (by decide) _ (fun t => by simp [matrixTemplates,dimensions,b]))
    | have e : k = tR rTe := Fin.ext (by assumption)
      subst k; exact (PolyCost.const (b)).mono (reg _ (by decide) _ (fun t => by simp [matrixTemplates,dimensions,b]))
    | have e : k = tR rTtab := Fin.ext (by assumption)
      subst k; exact (PolyCost.const (b*2^b)).mono (reg _ (by decide) _ (fun t => by simp [matrixTemplates,dimensions,b]))

theorem key_evaluation_input_degrees (S : ℕ) (hS : 0 < S) :
    ∀ k, PolyCost (fun t => keyEvalInput S hS t k) (g k) :=
  key_layer_grades S hS _ (key_eval_prefix S hS).2 (fun _ _ _ _ _ => rfl)

theorem key_final_layer_degrees (S : ℕ) (hS : 0 < S) :
    ∀ k, PolyCost (fun t => keyFinalLayerInput S hS t k) (g k) :=
  key_layer_grades S hS _ (key_evaluator_stage_bounds S hS).2.2 (final_keeps S hS)

/-- Matrix evaluation preceding the LUT costs O(n^25) uniformly at every update position. -/
theorem key_update_matrix_degree (S : ℕ) (hS : 0 < S) (idx : ℕ → ℕ) (hi : ∀ t, idx t ≤ t) :
    PolyCost (fun t => (compile stepPre).timeBoundT (keyLayerInput S hS t (idx t))) 25 :=
  step_clock (key_layer_grades S hS _ (key_layer_space S hS idx hi) (fun t => index_keeps S hS t (idx t)))

theorem key_final_matrix_degree (S : ℕ) (hS : 0 < S) :
    PolyCost (fun t => (compile stepPre).timeBoundT (keyFinalLayerInput S hS t)) 25 :=
  step_clock (key_layer_grades S hS _ (key_evaluator_stage_bounds S hS).2.2 (final_keeps S hS))

end AdvancedEncryption.ExpLUT.LayerFamily
