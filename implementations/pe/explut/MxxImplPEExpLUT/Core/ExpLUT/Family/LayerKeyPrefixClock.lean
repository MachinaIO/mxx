import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerKeyTemplateSpace
import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerCoefficientSpace

namespace AdvancedEncryption.ExpLUT.LayerFamily
open SigabaNeo SigabaNeo.Tape SigabaNeo.Tape.MVM AdvancedEncryption.ExpLUT.Prog

set_option maxRecDepth 8000
set_option maxHeartbeats 1000000

private abbrev T (p : Code) := (compile p).timeBoundT
private abbrev Out (p : Code) := (compile p).lenBoundT
private noncomputable abbrev dim (S t : ℕ) := dimensions (address S) (t+1)
private noncomputable abbrev entered (S : ℕ) (hS : 0 < S) (t : ℕ) :=
  (KeyMachine.enterP (dim S t)).lenBoundT (keyParserOutput S hS t)
private noncomputable abbrev master (S : ℕ) (hS : 0 < S) (t : ℕ) :=
  Out (keyInputAt (dim S t) (t+1)) (entered S hS t)
private noncomputable abbrev fields (S : ℕ) (hS : 0 < S) (t : ℕ) :=
  Out (evalFieldsC (dim S t) (t+1)) (keyFieldEntry S hS t)

/-- Physical length bounds supplied to the matrix evaluator by the honest machine. -/
noncomputable def keyEvalInput (S : ℕ) (hS : 0 < S) (t : ℕ) := Out evalScratchC (fields S hS t)

/-- The parser and the actual compiled KeyGen instructions up to the first EvalPK step. -/
noncomputable def keyEvalPrefixClock (S : ℕ) (hS : 0 < S) (t : ℕ) :=
  keyParserClock S hS t + (KeyMachine.enterP (dim S t)).timeBoundT (keyParserOutput S hS t) +
  T (keyInputAt (dim S t) (t+1)) (entered S hS t) +
  T (evalInitC (dim S t) (address S) t) (master S hS t) + keyFieldClock S hS t +
  T evalScratchC (fields S hS t)

private theorem add_time (p q : Code) (l) : T (.seq p q) l = T p l + T q (Out p l) := rfl

private theorem split_clock (a b : ℕ) (p q r s v : Code) (l : Fin 105 → ℕ) :
    a+b+T (.seq p (.seq q (.seq r (.seq s v)))) l =
      a+b+T p l+T q (Out p l)+T r (Out q (Out p l))+
      T s (Out r (Out q (Out p l)))+T v (Out s (Out r (Out q (Out p l)))) := by
  simp only [add_time,Nat.add_assoc]

private theorem scratch_free : (compile evalScratchC).flat.LoopFree := by repeat constructor

private theorem update_counter (l : Fin 105 → ℕ) :
    Out (.cp rCst rTransitions) l (tR rCst) = l (tR rTransitions) := by
  let e := mkE (fCp rCst rTransitions) (fCp_inj (by decide : rCst ≠ rTransitions))
  change embedF e l _ (e 0) = _
  rw [embedF_apply_self]
  rfl

private theorem keep_register (p : Code) (r : Fin 64) (h : p.writes r = false) (l) :
    Out p l (tR r) = l (tR r) := XProg.lenBoundT_of_preserves _ _ (preserves_compile _ _ h) _

private theorem load_after (p q : Code) (a b : Fin 64) (keep : p.writes b = false)
    (hq : ∀ l, Out q l (tR a) = l (tR b)) (l) : Out (.seq p q) l (tR a) = l (tR b) :=
  (hq (Out p l)).trans (keep_register p b keep l)

private theorem step_table_counter (l : Fin 105 → ℕ) : Out stepPre l (tR rCj2) = l (tR rTW) := by
  revert l
  unfold stepPre
  repeat' first | apply load_after <;> [decide; skip]
  intro l
  let e := mkE (fCp rCj2 rTW) (fCp_inj (by decide : rCj2 ≠ rTW))
  change embedF e l _ (e 0) = _
  rw [embedF_apply_self]
  rfl

theorem key_iterate_keeps (p : XProg k) (i r : Fin k) (ne : r ≠ i) (keep : p.Preserves r)
    (l : Fin k → ℕ) (j : ℕ) : ((XProg.loopStepT i p)^[j] l) r = l r := by
  induction j with
  | zero => rfl
  | succ j ih =>
    rw [Function.iterate_succ_apply',XProg.loopStepT,XProg.lenBoundT_of_preserves _ _ keep,
      tailB,Function.update_of_ne ne,ih]

private theorem repeats (i : Fin k) (p : XProg k) (l : Fin k → ℕ) (t : ℕ) (h : l i = t) :
    (XProg.loop i p).timeBoundT l =
      t * ((Finset.range t).sup (fun j => Tape.Prog.roundTimeT p.timeBoundT i
        ((XProg.loopStepT i p)^[j] l)) + 1) + 2 := by
  rw [XProg.timeBoundT,h]

attribute [local irreducible] evalFieldsC evalInitC keyInputAt dimensions KeyMachine.enterP
  keyParserOutput evalC evalScratchC MVM.compile XProg.timeBoundT XProg.lenBoundT

/-- Exact split of the submitted clock at the boundary with EvalPK. -/
theorem key_public_clock_eq (S : ℕ) (hS : 0 < S) (t : ℕ) :
    keyParserClock S hS t + (KeyMachine.enterP (dim S t)).timeBoundT (keyParserOutput S hS t) +
      T (keyPublicCode (dim S t) S t) (entered S hS t) =
    keyEvalPrefixClock S hS t + T evalC (keyEvalInput S hS t) :=
  split_clock _ _ (keyInputAt (dim S t) (t+1)) (evalInitC (dim S t) (address S) t)
    (evalFieldsC (dim S t) (t+1)) evalScratchC evalC (entered S hS t)

attribute [local irreducible] keyFieldEntry PolyCost

/-- Upper clock and tape bounds when the actual matrix evaluator begins. -/
theorem key_eval_prefix_bounds (S : ℕ) (hS : 0 < S) :
    PolyCost (keyEvalPrefixClock S hS) 22 ∧ PolyCost (fun t => supB (keyEvalInput S hS t)) 11 := by
  let b := address S
  have peak := (key_field_entry S hS).1.max (public_degree b).succIndex
  let M t := max (supB (keyFieldEntry S hS t)) (publicBits (dim S t) (t+1))
  have hM : PolyCost M 11 := peak
  have cert t := key_field_range (dim S t) (t+1) (M t) (keyFieldEntry S hS t)
    (Nat.le_max_right ..) (fun i => (le_supB _ i).trans (Nat.le_max_left ..)) ((key_field_entry S hS).2 t).2
  have fs : PolyCost (fun t => supB (fields S hS t)) 11 :=
    hM.mono fun t => Finset.sup_le fun i _ => cert t i
  let q := (compile evalScratchC).flat
  have free : q.LoopFree := scratch_free
  have space := fs.add (PolyCost.const q.pcount)
  have scratch : PolyCost (fun t => T evalScratchC (fields S hS t)) 11 :=
    ((PolyCost.const q.pcount).mul (((PolyCost.const 2).mul space).add (PolyCost.const 5))).mono
      fun t => (XProg.timeBoundT_le_flat _ _).trans (Tape.Prog.timeBoundT_le_pcount q free _ (le_supB _))
  have cost : PolyCost (keyEvalPrefixClock S hS) 22 :=
    (((((key_parser_upper S hS).add (key_entry_bounds S hS).1).add (key_master_read_upper S hS).1).add
      (key_template_clock_upper S hS)).add (key_field_clock_upper S hS)).add scratch
  refine ⟨cost,space.mono fun t => ?_⟩
  unfold keyEvalInput Out
  rw [← XProg.lenBoundT_flat]
  exact Finset.sup_le fun i _ => Tape.Prog.lenBoundT_le_pcount q free _ (le_supB _) i

/-- The complete prefix has tight degree 22 and hands off degree-eleven tape bounds. -/
theorem key_eval_prefix (S : ℕ) (hS : 0 < S) :
    TightCost (keyEvalPrefixClock S hS) (.polynomial 22 (by decide)) ∧
    PolyCost (fun t => supB (keyEvalInput S hS t)) 11 := by
  obtain ⟨cost,space⟩ := key_eval_prefix_bounds S hS
  refine ⟨⟨cost.costLe (by decide),?_⟩,space⟩
  intro ε pos
  filter_upwards [(key_field_clock_tight S hS).lower ε pos] with t ht
  apply ht.trans (Nat.cast_le.mpr ?_)
  unfold keyEvalPrefixClock
  exact (Nat.le_add_left ..).trans (Nat.le_add_right ..)

/-- The update loop reads exactly the number of nonfinal layers from its counter tape. -/
theorem key_eval_transition_exact (S : ℕ) (hS : 0 < S) (t : ℕ) :
    keyEvalInput S hS t (tR rTransitions) = t := by
  have field := evalFieldsC_frame (dim S t) (t+1) rTransitions
    (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
  have scratch : evalScratchC.writes rTransitions = false := by unfold evalScratchC; rfl
  exact (XProg.lenBoundT_of_preserves _ _ (preserves_compile _ _ scratch) _).trans
    ((XProg.lenBoundT_of_preserves _ _ (preserves_compile _ _ field) _).trans
      (key_field_transition_exact S hS t))

/-- The charged update loop ranges over exactly the first t layers of a (t+1)-layer predicate. -/
theorem key_eval_update_clock (S : ℕ) (hS : 0 < S) (t : ℕ) :
    let l := Out (.cp rCst rTransitions) (keyEvalInput S hS t)
    let p := compile (stepK cfA)
    T (.rep rCst (stepK cfA)) l =
      t * ((Finset.range t).sup (fun j => Tape.Prog.roundTimeT p.timeBoundT (tR rCst)
        ((XProg.loopStepT (tR rCst) p)^[j] l)) + 1) + 2 := by
  intro l p
  unfold T MVM.compile
  exact repeats (tR rCst) p l t ((update_counter _).trans (key_eval_transition_exact S hS t))

/-- The inner table loop of every update has exactly 2^address(S) rounds, uniformly
in the layer count and the update position. -/
theorem key_update_table_count (S : ℕ) (hS : 0 < S) (t j : ℕ) :
    let l := Out (.cp rCst rTransitions) (keyEvalInput S hS t)
    let p := compile (stepK cfA)
    Out stepPre (tailB (tR rCst) ((XProg.loopStepT (tR rCst) p)^[j] l)) (tR rCj2)
      = 2^address S := by
  intro l p
  have keep := stepK_writes_roC cfA coefW_cfA rTW (by decide) (by decide)
  have field := evalFieldsC_frame (dim S t) (t+1) rTW
    (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
  have scratch : evalScratchC.writes rTW = false := by unfold evalScratchC; rfl
  have width := key_field_width_exact S hS t
  rw [step_table_counter,tailB,Function.update_of_ne (by decide : tR rTW ≠ tR rCst),
    key_iterate_keeps _ _ _ (by decide) (preserves_compile _ _ keep)]
  exact (keep_register (.cp rCst rTransitions) rTW (by decide) _).trans
    ((keep_register evalScratchC _ scratch _).trans ((keep_register _ _ field _).trans width))

/-- Physical input to the coefficient routine at layer j and table address k. -/
noncomputable def keyUpdateCoefficientInput (S : ℕ) (hS : 0 < S) (t j k : ℕ) :=
  let l := Out (.cp rCst rTransitions) (keyEvalInput S hS t)
  let layer := tailB (tR rCst) ((XProg.loopStepT (tR rCst) (compile (stepK cfA)))^[j] l)
  let table := Out stepPre layer
  tailB (tR rCj2) ((XProg.loopStepT (tR rCj2) (compile (jBodyK cfA)))^[k] table)

theorem key_eval_dimension (S : ℕ) (hS : 0 < S) (t : ℕ) (j : Fin 105)
    (lo : 35 ≤ j.val) (hi : j.val ≤ 38) :
    let D := dimensions (address S) (t+1)
    keyEvalInput S hS t j = (MVM.enc D.N D.K (fun _ => []) j).length := by
  have keep (p : Code) (l : Fin 105 → ℕ) : Out p l j = l j :=
    XProg.lenBoundT_of_preserves _ _ (compile_preserves_template lo hi _) _
  simp only [keyEvalInput,fields,keyFieldEntry,keep]
  exact key_entry_template _ _ _ lo hi

theorem key_eval_word (S : ℕ) (hS : 0 < S) (t : ℕ) :
    let D := dimensions (address S) (t+1)
    keyEvalInput S hS t 37 = D.N * D.K := by
  have keep (p : Code) (l : Fin 105 → ℕ) : Out p l 37 = l 37 :=
    XProg.lenBoundT_of_preserves _ _ (compile_preserves_word _) _
  simp only [keyEvalInput,fields,keyFieldEntry,keep]
  exact key_entry_word _ _

/-- The evaluator starts with the unary templates installed by the prefix. -/
theorem key_eval_template (S : ℕ) (hS : 0 < S) (t : ℕ) (r : Fin 64)
    (reg : r ∈ [rBit1,rTe,rTW,rTb,rTK,rT4K,rTKNK,rT2K,rTK1,rZ,rKc,rTtab]) :
    keyEvalInput S hS t (tR r) = keyFieldEntry S hS t (tR r) := by
  have small : r ≠ 0 ∧ r ≠ 1 ∧ r ≠ 2 ∧ r ≠ 4 ∧ r ≠ 29 ∧ r ≠ 30 ∧ evalScratchC.writes r = false := by
    simp only [List.mem_cons,List.not_mem_nil,or_false] at reg
    rcases reg with rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl <;> unfold evalScratchC <;> decide
  obtain ⟨h0,h1,h2,h4,h29,h30,sc⟩ := small
  exact (keep_register evalScratchC r sc _).trans (keep_register _ r
    (evalFieldsC_frame _ _ _ h0 h1 h2 h4 h29 h30) _)

private theorem update_template (S : ℕ) (hS : 0 < S) (t j k : ℕ) (r : Fin 64)
    (reg : r = rBit1 ∨ r = rTe ∨ r = rTW ∨ r = rTb) :
    keyUpdateCoefficientInput S hS t j k (tR r) = keyFieldEntry S hS t (tR r) := by
  have layer := stepK_writes_roC cfA coefW_cfA r (by rcases reg with h|h|h|h <;> subst r <;> decide)
    (by rcases reg with h|h|h|h <;> subst r <;> decide)
  have body := jBodyK_writes cfA coefW_cfA r (by rcases reg with h|h|h|h <;> subst r <;> decide)
  have pre : stepPre.writes r = false := by rcases reg with h|h|h|h <;> subst r <;> decide
  have n1 : tR r ≠ tR rCj2 := by rcases reg with h|h|h|h <;> subst r <;> decide
  have n2 : tR r ≠ tR rCst := by rcases reg with h|h|h|h <;> subst r <;> decide
  unfold keyUpdateCoefficientInput
  rw [tailB,Function.update_of_ne n1,key_iterate_keeps _ _ _ n1 (preserves_compile _ _ body),
    keep_register _ _ pre,tailB,Function.update_of_ne n2,key_iterate_keeps _ _ _ n2 (preserves_compile _ _ layer),
    keep_register _ _ (by rcases reg with h|h|h|h <;> subst r <;> decide)]
  exact key_eval_template S hS t r (by rcases reg with h|h|h|h <;> subst r <;> decide)

/-- A uniform clock bound at every coefficient call of the actual update evaluator.
The capacity includes all 105 tapes at that call and the fixed-size address table. -/
theorem key_update_coefficient_clock (S : ℕ) (hS : 0 < S) :
    ∃ w, ∀ t j k, let l := keyUpdateCoefficientInput S hS t j k
      let M := max (supB l) (2^address S)
      T cfA l ≤ w*(M+1)^6 ∧ ∀ i, Out cfA l i ≤ M := by
  obtain ⟨w,cert⟩ := Address.key_coefficient_bounds (address S) (2^address S)
  refine ⟨w,fun t j k => ?_⟩
  intro l M
  apply cert true M l (fun i => (le_supB l i).trans (Nat.le_max_left ..)) _ _ _ (Nat.le_max_right ..)
  · exact (update_template S hS t j k _ (Or.inl rfl)).le.trans
      (key_field_unary_bound S hS t _ _ (by simp [matrixTemplates]))
  · exact (update_template S hS t j k _ (Or.inr (Or.inl rfl))).le.trans
      (key_field_unary_bound S hS t _ _ (by simp [matrixTemplates]))
  · exact (update_template S hS t j k _ (Or.inr (Or.inr (Or.inl rfl)))).le.trans (key_field_width_exact S hS t).le

/-- Input to the first matrix product in a nonfinal KeyGen update. -/
noncomputable def keyFirstLayerInput (S : ℕ) (hS : 0 < S) (t : ℕ) :=
  tailB (tR rCst) (Out (.cp rCst rTransitions) (keyEvalInput S hS t))

theorem key_first_matrix_clock (S : ℕ) (hS : 0 < S) :
    PolyCost (fun t => T stepPre (keyFirstLayerInput S hS t)) 88 ∧
    PolyCost (fun t => supB (keyUpdateCoefficientInput S hS t 0 0)) 11 := by
  let M t := supB (keyEvalInput S hS t)
  have peak : PolyCost M 11 := (key_eval_prefix S hS).2
  have input t i : keyFirstLayerInput S hS t i ≤ M t := by
    apply (tailB_le _ _ i).trans
    rw [show Out (.cp rCst rTransitions) _ = (compile (.cp rCst rTransitions)).flat.lenBoundT _ from
      (XProg.lenBoundT_flat ..).symm]
    exact Tape.Sym.lenBoundT_le_const _ (by decide +kernel) (le_supB _) i
  obtain ⟨w,cert⟩ := Address.key_matrix_bounds stepPre (by simp)
  have step t := cert (M t) (keyFirstLayerInput S hS t) (input t)
  refine ⟨((PolyCost.const w).mul ((peak.add (PolyCost.const 1)).pow 8)).mono (fun t => (step t).1),
    peak.mono fun t => Finset.sup_le fun i _ => ?_⟩
  change tailB (tR rCj2) (Out stepPre (keyFirstLayerInput S hS t)) i ≤ M t
  exact (tailB_le _ _ i).trans ((step t).2 i)

theorem key_first_coefficient_clock (S : ℕ) (hS : 0 < S) :
    PolyCost (fun t => T cfA (keyUpdateCoefficientInput S hS t 0 0)) 66 := by
  obtain ⟨w,cert⟩ := key_update_coefficient_clock S hS
  have peak := (key_first_matrix_clock S hS).2.max (PolyCost.const (2^address S))
  exact ((PolyCost.const w).mul ((peak.add (PolyCost.const 1)).pow 6)).mono fun t => (cert t 0 0).1

/-- Actual tape state when the KeyGen table round enters its automorphism chain. -/
noncomputable def keyUpdateChainInput (S : ℕ) (hS : 0 < S) (t j k : ℕ) :=
  Out (.cp rMA rB) (Out cfA (keyUpdateCoefficientInput S hS t j k))

/-- At any table position the coefficient call and the matrix copy preserve the
physical tape budget for the subsequent automorphism chain. -/
theorem key_update_chain_clock (S : ℕ) (hS : 0 < S) :
    ∃ w, ∀ t j k, let l := keyUpdateCoefficientInput S hS t j k
      let M := max (supB l) (2^address S)
      let v := keyUpdateChainInput S hS t j k
      T chainC v ≤ w*(M+1)^8 ∧ ∀ i, Out chainC v i ≤ M := by
  obtain ⟨w,cert⟩ := Address.key_chain_bounds (address S)
  obtain ⟨_,coefficient⟩ := key_update_coefficient_clock S hS
  refine ⟨w,fun t j k => ?_⟩
  intro l M v
  have fit i : v i ≤ M := by
    unfold v keyUpdateChainInput Out
    rw [← XProg.lenBoundT_flat (compile (.cp rMA rB))]
    exact Tape.Sym.lenBoundT_le_const _ (by decide +kernel) (coefficient t j k).2 i
  apply cert M v fit _ _ (Nat.le_max_right ..)
  · unfold v keyUpdateChainInput
    rw [keep_register _ _ (by decide),keep_register _ _ (by decide),
      update_template S hS t j k _ (Or.inl rfl)]
    exact key_field_unary_bound S hS t _ _ (by simp [matrixTemplates])
  · unfold v keyUpdateChainInput
    rw [keep_register _ _ (by decide),keep_register _ _ (by decide),
      update_template S hS t j k _ (Or.inr (Or.inr (Or.inr rfl)))]
    exact key_field_unary_bound S hS t _ _ (by simp [matrixTemplates,dimensions])

theorem key_first_chain_clock (S : ℕ) (hS : 0 < S) :
    PolyCost (fun t => T chainC (keyUpdateChainInput S hS t 0 0)) 88 := by
  obtain ⟨w,cert⟩ := key_update_chain_clock S hS
  have peak := (key_first_matrix_clock S hS).2.max (PolyCost.const (2^address S))
  exact ((PolyCost.const w).mul ((peak.add (PolyCost.const 1)).pow 8)).mono fun t => (cert t 0 0).1

end AdvancedEncryption.ExpLUT.LayerFamily
