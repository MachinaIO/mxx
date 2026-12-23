import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerKeyDecoderClock
import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerKeyEvaluatorClock
import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerReductionKeyEval

namespace AdvancedEncryption.ExpLUT.LayerFamily.ReductionSetup
open SigabaNeo SigabaNeo.Tape SigabaNeo.Tape.MVM AdvancedEncryption.ExpLUT.Prog
attribute [local irreducible] PolyCost

private theorem eval_input_time (D : Dims) (S t : ℕ) (l : Fin 105 → ℕ) :
    let p := evalInitC D (address S) t
    let q := evalFieldsC D (t+1)
    let u := (compile p).lenBoundT l
    let v := (compile q).lenBoundT u
    let x := (compile evalScratchC).lenBoundT v
    let y := (compile evalC).lenBoundT x
    (compile (evalKeyInput D S t)).timeBoundT l =
      (compile p).timeBoundT l + ((compile q).timeBoundT u +
      ((compile evalScratchC).timeBoundT v + ((compile evalC).timeBoundT x +
      (compile (.seq (.cp 8 rA) (.cp 14 17))).timeBoundT y))) := by
  dsimp only
  have seqTime (p q : Code) (v) : (compile (.seq p q)).timeBoundT v =
      (compile p).timeBoundT v + (compile q).timeBoundT ((compile p).lenBoundT v) := rfl
  have seqOut (p q : Code) (v) : (compile (.seq p q)).lenBoundT v =
      (compile q).lenBoundT ((compile p).lenBoundT v) := rfl
  simp only [evalKeyInput,keyMatrixCode,evalPublicC,seqTime,seqOut,Nat.add_assoc]

private theorem eval_input_output (D : Dims) (S t : ℕ) (l : Fin 105 → ℕ) :
    let p := evalInitC D (address S) t
    let q := evalFieldsC D (t+1)
    let u := (compile p).lenBoundT l
    let x := (compile evalScratchC).lenBoundT ((compile q).lenBoundT u)
    (compile (evalKeyInput D S t)).lenBoundT l = (compile (.seq (.cp 8 rA) (.cp 14 17))).lenBoundT
      ((compile evalC).lenBoundT x) := by
  dsimp only
  have seqOut (p q : Code) (v) : (compile (.seq p q)).lenBoundT v =
      (compile q).lenBoundT ((compile p).lenBoundT v) := rfl
  simp only [evalKeyInput,keyMatrixCode,evalPublicC,seqOut]

attribute [local irreducible] evalKeyInput evalInitC evalC evalScratchC evalFieldsC dimensions

/-- Re-evaluation of the public predicate inside the adaptive key handler,
including field reads and the copies into the sampler input. -/
theorem evaluatedInput_resources (S : ℕ) (l : ℕ → Fin 105 → ℕ) {a : ℕ}
    (input : PolyCost (fun t => supB (l t)) a) :
    let p t := compile (evalKeyInput (dimensions (address S) (t+1)) S t)
    ∃ c d, PolyCost (fun t => (p t).timeBoundT (l t)) c ∧
      PolyCost (fun t => supB ((p t).lenBoundT (l t))) d := by
  let b := address S
  let D t := dimensions b (t+1)
  let p t := evalInitC (D t) b t
  let q t := evalFieldsC (D t) (t+1)
  let u t := (compile (p t)).lenBoundT (l t)
  let v t := (compile (q t)).lenBoundT (u t)
  let x t := (compile evalScratchC).lenBoundT (v t)
  obtain ⟨init,initial,units⟩ := eval_init_resources b l input
  let cap t := max (supB (u t)) (publicBits (D t) (t+1))
  let capacity := initial.max (public_degree b).succIndex
  obtain ⟨c,read⟩ := key_field_clock_uniform
  have fits t i : u t i ≤ cap t := (le_supB _ _).trans (Nat.le_max_left ..)
  have timeQ := ((PolyCost.const c).mul ((capacity.add (PolyCost.const 1)).pow 2)).mono
    (fun t => read (D t) (t+1) (cap t) (u t) (Nat.le_max_right ..) (fits t) (units t).2)
  have spaceQ : PolyCost (fun t => supB (v t)) _ := capacity.mono fun t => Finset.sup_le fun i _ =>
    key_field_range (D t) (t+1) (cap t) (u t) (Nat.le_max_right ..) (fits t) (units t).2 i
  let z := (compile evalScratchC).flat.pcount
  have free : (compile evalScratchC).flat.LoopFree := by unfold evalScratchC; repeat constructor
  let room := spaceQ.add (PolyCost.const z)
  have timeSc := ((PolyCost.const z).mul (((PolyCost.const 2).mul room).add (PolyCost.const 5))).mono
    (fun t => (XProg.timeBoundT_le_flat (compile evalScratchC) _).trans (Tape.Prog.timeBoundT_le_pcount _ free (v t) (le_supB _)))
  have spaceSc : PolyCost (fun t => supB (x t)) _ := room.mono fun t => Finset.sup_le fun i _ => by
    change (compile evalScratchC).lenBoundT (v t) i ≤ _
    rw [← XProg.lenBoundT_flat]
    exact Tape.Prog.lenBoundT_le_pcount _ free _ (le_supB _) i
  have port (t) (r : Fin 64) (n : ℕ) (reg : r ∈ [rBit1,rTb,rTe,rTW])
      (mem : (r,.zeros n) ∈ matrixTemplates (D t) b (b*2^b) t) : x t (tR r) ≤ n := by
    have keep : r ≠ 0 ∧ r ≠ 1 ∧ r ≠ 2 ∧ r ≠ 4 ∧ r ≠ 29 ∧ r ≠ 30 ∧ evalScratchC.writes r = false := by
      simp only [List.mem_cons,List.not_mem_nil,or_false] at reg
      rcases reg with rfl|rfl|rfl|rfl <;> unfold evalScratchC <;> decide +kernel
    obtain ⟨h0,h1,h2,h4,h29,h30,hsc⟩ := keep
    exact (XProg.lenBoundT_of_preserves _ _ (preserves_compile _ _ hsc) (v t)).le.trans
      ((XProg.lenBoundT_of_preserves _ _ (preserves_compile _ _
          (evalFieldsC_frame _ _ _ h0 h1 h2 h4 h29 h30)) (u t)).le.trans (eval_init_unary_bound _ _ _ _ _ _ mem))
  obtain ⟨_,_,te,se⟩ := eval_resources b x spaceSc (fun t => by
    refine ⟨?_,?_,?_,?_⟩ <;> apply port <;> first | decide | simp [matrixTemplates,D,dimensions])
  let copies := Code.seq (.cp 8 rA) (.cp 14 17)
  let y t := (compile evalC).lenBoundT (x t)
  let weight := (compile copies).flat.tbC
  have last t := nongrowing_clock copies 1 (by decide +kernel) (by decide +kernel) (y t) (le_supB _)
  have tc := ((PolyCost.const weight).mul ((se.add (PolyCost.const 1)).pow 1)).mono (fun t => (last t).1)
  have sc : PolyCost (fun t => supB ((compile copies).lenBoundT (y t))) _ := se.mono (fun t => Finset.sup_le fun i _ => (last t).2 i)
  have clocks := (init.add (timeQ.add (timeSc.add (te.add tc))))
  exact ⟨_,_,clocks.mono (fun t => (eval_input_time (D t) S t (l t)).le),
    sc.mono (fun t => (congrArg supB (eval_input_output (D t) S t (l t))).le)⟩

end AdvancedEncryption.ExpLUT.LayerFamily.ReductionSetup
