import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerAccumulatorLower
import SigabaNeoStd.Machines.Prog.PackedDegree

namespace AdvancedEncryption.ExpLUT.LayerFamily.Address
open SigabaNeo SigabaNeo.Tape Tape.Prog Tape.RingVM AdvancedEncryption.PE.TapeBanks
open AdvancedEncryption.ExpLUT.Prog
open StableDegree PackedDegree

private def registerGrade : ℕ → ℕ
  | 40 | 41 | 51 | 52 | 55 | 65 | 123 => 2
  | 42 | 43 | 49 | 64 => 4
  | 53 | 103 => 6
  | 47 | 48 | 56 | 59 | 121 => 0
  | _ => 11

def matrixLayout := (List.range 352).foldr
  (fun j rest => (2^(registerGrade j+1)-1) + (rest <<< 16)) 0

private abbrev physical (p : Code) := first 105 (compile p).flat
abbrev matrixGrade (i : Fin 352) := grade 11 matrixLayout i.val
private abbrev g := matrixGrade

/-- The coefficient C is common to all register bounds. Every phase restores
the bounds at that same C, including phases repeated a size-dependent number of times. -/
private def Phase (p : ℕ → Code) (d : ℕ) :=
  ∀ C : ℕ, 1 ≤ C → ∃ f : ℕ → ℕ, PolyCost f d ∧ ∀ t,
    XProg.Ph (.prog (physical (p t))) (fun i => eval C t (g i)) (f t) (fun i => eval C t (g i))

private theorem block (p : Code) (d : ℕ) (ok : closed 11 5 matrixLayout d (physical p) = true) :
    Phase (fun _ => p) d := closed_bound ok

private theorem joinPhase {p q : ℕ → Code} {d} (a : Phase p d) (b : Phase q d) :
    Phase (fun t => .seq (p t) (q t)) d := by
  intro C pos
  obtain ⟨f,hf,hp⟩ := a C pos
  obtain ⟨u,hu,hq⟩ := b C pos
  exact ⟨_,by simpa using hf.add hu, fun t => (hp t).seq (hq t)⟩

private theorem segmentPhase (a b c r : Fin 200) (idx : ℕ → ℕ) (hi : ∀ t, idx t ≤ t)
    (pre : Phase (fun _ => .cp r a) 25)
    (drop : Phase (fun _ => .drop r b) 22)
    (post : Phase (fun _ => ofList [.cp c b,.mv c r b]) 25) :
    Phase (fun t => segC a b c r (idx t)) 25 := by
  apply joinPhase pre
  apply joinPhase _ post
  intro C pos
  obtain ⟨f,hf,h⟩ := drop C pos
  obtain ⟨u,hu,e⟩ := block .nop 22 (by decide +kernel) C pos
  have time := hu.add (PolyCost.index.mul hf)
  refine ⟨_,time.weaken (by decide),fun t => ?_⟩
  let cap i := eval C t (g i)
  have all (i : ℕ) : XProg.Ph (.prog (physical (dropsC r b i))) cap (u t+i*f t) cap := by
    induction i with
    | zero => simpa only [Nat.zero_mul,Nat.add_zero,dropsC] using e t
    | succ i ih =>
      rw [Nat.succ_mul,← Nat.add_assoc]
      exact ih.seq (h t)
  intro l fits
  obtain ⟨clk,out⟩ := all (idx t) l fits
  exact ⟨clk.trans (Nat.add_le_add_left (Nat.mul_le_mul_right _ (hi t)) _),out⟩

set_option maxRecDepth 500000
set_option maxHeartbeats 16000000

private theorem multiplyPhase (idx : ℕ → ℕ) (hi : ∀ t, idx t ≤ t) :
    Phase (fun t => mulC (idx t)) 25 := by
  unfold mulC
  repeat' first
    | exact block _ _ (by decide +kernel)
    | apply joinPhase (segmentPhase _ _ _ _ idx hi (block _ _ (by decide +kernel))
        (block _ _ (by decide +kernel)) (block _ _ (by decide +kernel)))
    | apply joinPhase (block _ _ (by decide +kernel))

private noncomputable abbrev entry (S : ℕ) (hS : 0 < S) (idx : ℕ → ℕ) (t : ℕ) :=
  (traverse (dimensions (address S) (t+1)) (address S) t (idx t)).lenBoundT
    ((front S t).lenBoundT (frontInput S hS t))

private theorem input_grades (S : ℕ) (hS : 0 < S) (idx : ℕ → ℕ) (hi : ∀ t, idx t ≤ t+1)
    (j : Fin 352) : PolyCost (fun t => entry S hS idx t j) (g j) := by
  have unpack : ∀ j : Fin 352, g j = registerGrade j.val := by decide +kernel
  rw [unpack]
  let D t := dimensions (address S) (t+1)
  have N : PolyCost (fun t => (D t).N) 2 := (show PolyCost (fun n => (dimensions (address S) n).N) 2 from
    ⟨_,ring_size_upper _⟩).succIndex
  have u : PolyCost (unitSize (address S)) 1 := ⟨address S+16,fun n => by simp [unitSize]⟩
  have K : PolyCost (fun t => (D t).K) 2 := ((PolyCost.const 1024).mul (u.pow 2)).succIndex
  have R := N.mul K
  have row := K.mul R
  have mb : PolyCost (fun t => (D t).mb) 4 :=
    ((PolyCost.const 3).mul R).add ((PolyCost.const 408).mul u.succIndex)
  have bcols : PolyCost (fun t => dmBC (D t)) 4 := by
    simp only [dmBC,BCol,Wb,len_sum,len_fin]
    exact mb.add K
  have jcols : PolyCost (fun t => dmJC (D t)) 2 := by
    simp only [Jh,SigabaNeo.Encode.Enum.length_prod,len_fin]
    exact (PolyCost.const (address S * 2)).mul ((PolyCost.const 2).mul K)
  have all := traversal_space_upper S hS idx hi
  have bound (r : Fin 247) (mem : r ∈ accumulatorTemplates) (eq : j = Fin.castAdd 105 r) :
      (fun t => entry S hS idx t j) = (fun t => (encO (D t).N (D t).K (fun _ => [])
        (templates (D t) (t+1)) r).length) := by
    subst j; funext t; exact multiply_input_template S hS t (idx t) _ mem
  unfold registerGrade
  split
  all_goals try exact all.mono (fun t => le_supB _ j)
  all_goals try first
    | rw [bound tK (by decide) (Fin.ext (by assumption))]; simpa only [encO_tK,List.length_replicate] using K
    | rw [bound tN (by decide) (Fin.ext (by assumption))]; simpa only [encO_tN,List.length_replicate] using N
    | rw [bound tNK (by decide) (Fin.ext (by assumption))]; simpa only [encO_tNK,List.length_replicate] using R
    | rw [bound tOn (by decide) (Fin.ext (by assumption))]; simpa only [encO_tOn,List.length_cons,List.length_replicate] using R
  all_goals first
    | have eq : j = Fin.castAdd 105 (tWd 76) := Fin.ext (by assumption)
      subst j
      exact ((PolyCost.const 4).mul K).mono fun t => (multiply_row_counter S hS t (idx t)).le
    | rw [bound (tWd 5) (by decide) (Fin.ext (by assumption))]
      change PolyCost (fun t => (List.replicate ((D t).K-1) false).length) 2
      simp only [List.length_replicate]
      exact K.mono fun t => Nat.sub_le (D t).K 1
    | rw [bound (tWd 12) (by decide) (Fin.ext (by assumption))]
      change PolyCost (fun _ => (List.replicate (2^address S) false).length) 0
      simpa using PolyCost.const (2^address S)
    | rw [bound (tWd 17) (by decide) (Fin.ext (by assumption))]; simpa [encO_tWd,templates] using bcols
    | rw [bound (tWd 18) (by decide) (Fin.ext (by assumption))]; simpa [encO_tWd,templates] using jcols
    | rw [bound (tWd 74) (by decide) (Fin.ext (by assumption))]
      change PolyCost (fun t => (List.replicate (dmJ (D t)) false).length) 0
      simp only [List.length_replicate,dmJ,Jh,SigabaNeo.Encode.Enum.length_prod,len_fin]
      exact PolyCost.const (address S * 2)
    | rw [bound (tWd 0) (by decide) (Fin.ext (by assumption))]; exact PolyCost.const 0
    | rw [bound (tWd 1) (by decide) (Fin.ext (by assumption))]; exact PolyCost.const 1
    | rw [bound (tWd 9) (by decide) (Fin.ext (by assumption))]; simpa [encO_tWd,templates] using PolyCost.const 2
    | rw [bound (tWd 2) (by decide) (Fin.ext (by assumption))]; simpa [encO_tWd,templates] using R
    | rw [bound (tWd 4) (by decide) (Fin.ext (by assumption))]; simpa [encO_tWd,templates] using K
    | rw [bound (tWd 8) (by decide) (Fin.ext (by assumption))]; simpa [encO_tWd,templates] using (PolyCost.const 2).mul K
    | rw [bound (tWd 56) (by decide) (Fin.ext (by assumption))]; simpa [encO_tWd,templates] using row
    | rw [bound (tWd 6) (by decide) (Fin.ext (by assumption))]; simpa [encO_tWd,templates] using ((PolyCost.const 2).mul K).mul R

/-- Cost of a complete compiled matrix multiplication layer at its actual entry.
The index can vary with the security parameter. -/
theorem multiply_layer_upper (S : ℕ) (hS : 0 < S) (idx : ℕ → ℕ) (hi : ∀ t, idx t ≤ t) :
    PolyCost (fun t => multiplyClocks S hS t (idx t)) 25 := by
  obtain ⟨C,pos,fit⟩ := common_input (input_grades S hS idx (fun t => (hi t).trans (Nat.le_succ t)))
  obtain ⟨f,hf,bound⟩ := multiplyPhase idx hi C pos
  exact hf.mono fun t => (bound t _ (fit t)).1

/-- Tape degrees immediately after a variable-index multiplication in the actual traversal. -/
theorem after_multiply_degrees (S : ℕ) (hS : 0 < S) (idx : ℕ → ℕ) (hi : ∀ t, idx t ≤ t)
    (j : Fin 352) : PolyCost (fun t => (physical (mulC (idx t))).lenBoundT (entry S hS idx t) j) (matrixGrade j) := by
  obtain ⟨C,pos,fit⟩ := common_input (input_grades S hS idx (fun t => (hi t).trans (Nat.le_succ t)))
  obtain ⟨_,_,bound⟩ := multiplyPhase idx hi C pos
  exact ⟨C,fun t => (bound t _ (fit t)).2 j⟩

/-- Total clock of the matrix multiplication blocks in a single decryption. -/
theorem multiply_layers_bounds (S : ℕ) (hS : 0 < S) :
    ∃ C : ℕ, ∀ t : ℕ, let n := t+1
      let cost := ∑ i ∈ Finset.range n, multiplyClocks S hS t i
      n^26 ≤ cost ∧ cost ≤ C*n^26 := by
  let cost := multiplyClocks S hS
  have peakExists (t : ℕ) := Finset.exists_mem_eq_sup (Finset.range (t+1))
    (show (Finset.range (t+1)).Nonempty from ⟨0,Finset.mem_range.mpr (Nat.zero_lt_succ _)⟩) (cost t)
  choose idx mem peak using peakExists
  obtain ⟨C,hi⟩ := multiply_layer_upper S hS idx fun t => Nat.le_of_lt_succ (Finset.mem_range.mp (mem t))
  refine ⟨C,fun t => ⟨?_,?_⟩⟩
  · calc (t+1)^26 = (t+1)*(t+1)^25 := pow_succ' ..
         _ = ∑ _i ∈ Finset.range (t+1), (t+1)^25 := by simp
         _ ≤ _ := Finset.sum_le_sum fun i _ => multiply_clock_lower S hS t i
  · calc ∑ i ∈ Finset.range (t+1), cost t i ≤ ∑ _i ∈ Finset.range (t+1), cost t (idx t) :=
           Finset.sum_le_sum fun i m => (Finset.le_sup (f := cost t) m).trans_eq (peak t)
         _ = (t+1)*cost t (idx t) := by simp
         _ ≤ (t+1)*(C*(t+1)^25) := Nat.mul_le_mul_left _ (hi t)
         _ = C*(t+1)^26 := by ring

/-- Clock of final decryption after restoring the generator word at the end of the traversal. -/
theorem finish_clock_refined (S : ℕ) (hS : 0 < S) :
    PolyCost (fun t => (first 105 (finish (dimensions (address S) (t+1)))).timeBoundT
      (entry S hS (fun u => u+1) t)) 23 := by
  let D t := dimensions (address S) (t+1)
  let l := entry S hS (fun u => u+1)
  let reg : Fin 352 := Fin.castAdd 105 (tWd 20)
  let w t := List.replicate (EncW.gD (D t)) false
  let put t := Tape.Prog.putW reg (w t)
  have width : PolyCost (fun t => (w t).length) 2 := by
    apply ((PolyCost.const 1).add ((PolyCost.const 2).mul (order_upper (address S)))).mono
    intro t
    simp only [w,List.length_replicate]
    exact Nat.add_le_add_left (Nat.div_le_self ..) _
  have all := traversal_space_upper S hS (fun u => u+1) (fun _ => le_rfl)
  have cnt : PolyCost (fun t => (w t).length+1) 2 := width.add (PolyCost.const 1)
  have overhead : PolyCost (fun t => (put t).timeBoundT (l t)) 13 := by
    apply (cnt.mul (((PolyCost.const 2).mul (all.add cnt)).add (PolyCost.const 5))).mono
    intro t
    simpa only [put,pcount_putW] using timeBoundT_le_pcount (put t) (loopFree_putW ..) (l t) (le_supB _)
  let layout := write matrixLayout reg.val 7
  have layout_eq : ∀ j : Fin 352, grade 11 layout j.val = if j = reg then 2 else g j := by decide +kernel
  have after (j : Fin 352) : PolyCost (fun t => (put t).lenBoundT (l t) j) (grade 11 layout j.val) := by
    rw [layout_eq]
    simp only [put,lenBoundT_putW,Function.update_apply]
    by_cases e : j = reg
    · subst j
      simp only [ite_true]
      exact width
    · simp only [ite_eq_right e]
      exact input_grades S hS (fun u => u+1) (fun _ => le_rfl) j
  obtain ⟨C,pos,fit⟩ := common_input after
  have ok : closed 11 5 layout 23 (physical finC) = true := by decide +kernel
  obtain ⟨f,hf,bound⟩ := closed_bound ok C pos
  apply (overhead.add hf).mono
  intro t
  change ((first 105 (Tape.Prog.putW (tWd 20) (w t))).seq (physical finC)).timeBoundT (l t) ≤ _
  rw [first,EncW.map_putW_enc,timeBoundT_seq]
  exact Nat.add_le_add_left ((bound t _ (fit t)).1) _

end AdvancedEncryption.ExpLUT.LayerFamily.Address
