import MxxStd.Examples.RegevPKE.Simulator
import MxxStd.Machines.ClockDegree

/-!
# Asymptotic cost of the simulator

Reindex by `n = 2^κ`. Polynomial functions of `κ = log₂ n` have leading
degree zero in this index. The table needs at most `n` slots of width
`n + 1 + matrixBits κ`. Thus the unrolled scan and workspace have degree
two. The degree-eight clock for an encryption handler then gives degree
18, including its program size. Projecting the output costs degree four.
-/

namespace SigabaNeo.Examples.RegevPKE
open SigabaNeo.Lattices Cslib Cslib.Probability Matrix
open SigabaNeo.DSL SigabaNeo.Foundations
open Tape Tape.Prog Inline CPA Handler Loader
open scoped LeadingDegree
open Filter

namespace Overhead

theorem index : LeadingDegree Nat.log2 0 := by
  apply LeadingDegree.size.mono
  intro n
  by_cases h : n = 0
  · simp [h]
  · exact ((Nat.log2_lt h).mpr (Nat.lt_size_self n)).le

theorem capacity : LeadingDegree (fun n ↦ budget n.log2) 1 := by
  have h : LeadingDegree (fun n ↦ n+1) 1 := by
    apply LeadingDegree.weaken
    · leading_degree
    · decide
  apply h.mono
  intro n
  by_cases hn : n = 0
  · simp [hn,budget]
  · exact le_trans (Nat.log2_self_le hn) (Nat.le_succ _)

theorem bits : LeadingDegree (fun n ↦ width n.log2) 0 := by
  have hi := index
  unfold width
  apply LeadingDegree.weaken
  · leading_degree
  · decide

theorem columns : LeadingDegree (fun n ↦ dim n.log2) 0 := by
  have hi := index
  unfold dim
  apply LeadingDegree.weaken
  · leading_degree
  · decide

theorem samples : LeadingDegree (fun n ↦ rows n.log2) 0 := by
  have hd := columns
  have hw := bits
  have hi := index
  unfold rows
  apply LeadingDegree.weaken
  · leading_degree
  · decide

theorem matrix : LeadingDegree (fun n ↦ matrixBits n.log2) 0 := by
  have hr := samples
  have hd := columns
  have hw := bits
  unfold matrixBits
  apply LeadingDegree.weaken
  · leading_degree
  · decide

theorem slots : LeadingDegree (fun n ↦ slotSize n.log2) 1 := by
  have hc := capacity
  have hm := matrix
  unfold slotSize
  apply LeadingDegree.weaken
  · leading_degree
  · decide

theorem header : LeadingDegree (fun n ↦ headerSize n.log2) 0 := by
  have hi := index
  have hr := samples
  have hw := bits
  have hm := matrix
  unfold headerSize keySize
  apply LeadingDegree.weaken
  · leading_degree
  · decide

theorem storage : LeadingDegree (fun n ↦ stateBound n.log2) 2 := by
  have hh := header
  have hc := capacity
  have hs := slots
  unfold stateBound
  apply LeadingDegree.weaken
  · leading_degree
  · decide

theorem reply : LeadingDegree (fun n ↦ answerBound n.log2) 0 := by
  have hi := index
  have hm := matrix
  have hr := samples
  have hw := bits
  have hd := columns
  unfold answerBound
  apply LeadingDegree.weaken
  · leading_degree
  · decide

theorem scan : LeadingDegree (fun n ↦ (Handler.scan n.log2 (budget n.log2)).size) 2 := by
  have hc := capacity
  have hm := matrix
  simp only [size_scan]
  apply LeadingDegree.weaken
  · leading_degree
  · decide

set_option maxHeartbeats 450000 in
theorem hash : LeadingDegree (fun n ↦ (hashP n.log2).size) 2 := by
  have hi := index
  have hc := capacity
  have hw := bits
  have hr := samples
  have hm := matrix
  have hh := header
  have hs := slots
  have hp := scan
  have ht : LeadingDegree (fun n ↦ budget n.log2 - 1) 1 := hc.mono fun _ ↦ Nat.sub_le ..
  simp only [hashP,checkSeed,prepareScan,miss,Handler.insert,drawMany,drawWord,size_seq,size_ifBit,
    size_ifBlank,size_prim,Prim.pad,size_iter,size_coin,size_appendP,size_dropN,size_writeTail,
    List.length_replicate,List.length_cons,List.length_nil]
  apply LeadingDegree.weaken
  · leading_degree
  · decide

theorem read : LeadingDegree (fun n ↦ (readP n.log2).size) 0 := by
  have hi := index
  have hr := samples
  have hw := bits
  simp only [readP,size_seq,size_prim,Prim.pad,size_appendP,keySize]
  apply LeadingDegree.weaken
  · leading_degree
  · decide

theorem challenge (b : Bool) : LeadingDegree (fun n ↦ (challengeP n.log2 b).size) 0 := by
  have hi := index
  have hr := samples
  have hw := bits
  have hm := matrix
  have hd := columns
  simp only [challengeP,replyP,loadP,size_seq,size_ifBit,size_ifBlank,Code.size_encryptP,size_prim,
    Prim.pad,size_appendP,size_dropN]
  apply LeadingDegree.weaken
  · leading_degree
  · decide

theorem routine (b : Bool) (o : Fin 5) :
    LeadingDegree (fun n ↦ (routineP n.log2 b o).size) 2 := by
  fin_cases o
  · exact (LeadingDegree.const 36).weaken (by decide)
  · exact hash
  · exact (LeadingDegree.const 36).weaken (by decide)
  · exact read.weaken (by decide)
  · exact (challenge b).weaken (by decide)

private theorem sum_bound {α : Type} (f : α → ℕ → ℕ) (d : ℕ)
    (hf : ∀ i, LeadingDegree (f i) d) (s : Finset α) :
    LeadingDegree (fun n ↦ ∑ i ∈ s, f i n) d := by
  classical
  induction s using Finset.induction_on with
  | empty => simpa using (LeadingDegree.const 0).weaken (Nat.zero_le d)
  | @insert i s hi ih =>
    simp only [Finset.sum_insert hi]
    simpa only [max_self] using (hf i).add ih

theorem table (b : Bool) : LeadingDegree (fun n ↦ tableSize n.log2 b) 2 := by
  unfold tableSize
  have h := sum_bound (fun o n ↦ 9 + (routineP n.log2 b o).size) 2
    (fun o ↦ by
      have h' := routine b o
      apply LeadingDegree.weaken
      · leading_degree
      · decide) Finset.univ
  apply LeadingDegree.weaken
  · leading_degree
  · decide

theorem time (b : Bool) : LeadingDegree (fun n ↦ stepTime n.log2 b) 18 := by
  have hs := table b
  have hw : LeadingDegree (fun n ↦ workspace n.log2) 2 := by
    have hc := capacity
    have he := storage
    unfold workspace
    apply LeadingDegree.weaken
    · leading_degree
    · decide
  unfold stepTime
  apply LeadingDegree.weaken
  · leading_degree
  · decide

theorem inline (b : Bool) :
    LeadingDegree (fun n ↦ initFactor (routines n.log2 b) (stepTime n.log2 b)
      (answerBound n.log2) (input n.log2).length (stateBound n.log2)) 18 := by
  have hs := table b
  have ht := time b
  have hw := storage
  have hr := reply
  have hi := index
  simp only [initFactor,linDescFactor,routine_states,fixFactor,input,bits_unary,List.length_replicate]
  unfold tableSize at hs
  apply LeadingDegree.weaken
  · leading_degree
  · decide

private theorem machine {k d e : ℕ} (P : ℕ → Tape.Prog k) (L : ℕ → ℕ) (i o : Fin k)
    (hp : ∀ n, (P n).Checked d)
    (hs : LeadingDegree (fun n ↦ (P n).size) e) (hl : LeadingDegree L e) :
    LeadingDegree (fun n ↦ ((XProg.prog (P n)).toMachineT i o (L n)).cost) (e*(d+2)) := by
  simp only [XProg.cost_toMachineT,XProg.card_state,XProg.size_prog,Machine.entryBits]
  have clock : LeadingDegree (fun n ↦ (XProg.prog (P n)).totalTimeT i o (L n)) (e*(d+2)) := by
    apply LeadingDegree.mono (g := fun n ↦ (2 * L n + 2) +
      (P n).size * (2*(L n + (P n).size)+5)^(d+1) + (2*(L n+(P n).size)+2))
    · apply LeadingDegree.weaken
      · leading_degree
      · simp [Nat.mul_add]; omega
    · intro n
      exact FramedKit.totalTimeT_le (FramedKit.xubp_prog ((hp n).loops.resources _ _)) i o
  apply LeadingDegree.weaken
  · leading_degree
  · simp [Nat.mul_add]; omega

theorem prepare : LeadingDegree (fun n ↦ (Loader.prepare n.log2).cost) 0 := by
  have hi := index
  have hr := samples
  have hd := columns
  have hw := bits
  have hm := matrix
  apply machine (fun n ↦ prepareP n.log2) (fun n ↦ Loader.inputBound n.log2) 0 0
    (e := 0) (fun _ ↦ checked_prepare _)
  · simp only [prepareP,parseP,packP,drawMany,drawWord,setupP,size_seq,size_setConst,
      size_coreP,size_iter,size_ifBit,size_coin,size_writeTail,size_appendP,size_prim,Prim.pad,
      size_putW,List.length_replicate,List.length_cons,List.length_nil]
    apply LeadingDegree.weaken
    · leading_degree
    · decide
  · unfold Loader.inputBound maxInput
    apply LeadingDegree.weaken
    · leading_degree
    · decide

theorem extract : LeadingDegree (fun n ↦ (outputMachine (pairBound n.log2)).cost) 4 := by
  have hp : LeadingDegree (fun n ↦ pairBound n.log2) 2 := by
    have hc := capacity
    have he := storage
    unfold pairBound
    apply LeadingDegree.weaken
    · leading_degree
    · decide
  apply machine (fun n ↦ outputP (pairBound n.log2)) (fun n ↦ pairBound n.log2) 0 0
    (e := 2) (fun _ ↦ checked_output _) _ hp
  simp only [outputP,size_seq,size_moveRev,size_dropN,size_iter,size_prim,Prim.pad]
  apply LeadingDegree.weaken
  · leading_degree
  · decide

theorem total (b : Bool) : LeadingDegree (fun n ↦ factor n.log2 b) 22 := by
  have hp := prepare
  have hi := inline b
  have he := extract
  unfold factor Machine.andThenLinFactor
  apply LeadingDegree.weaken
  · leading_degree
  · decide

theorem eventually_small (b : Bool) :
    ∀ᶠ κ in atTop, factor κ b ≤ (budget κ)^29 := by
  have h := (total b) 7 (by norm_num)
  filter_upwards [(tendsto_pow_atTop_atTop_of_one_lt (by decide : (1:ℕ) < 2)).eventually h]
    with κ hκ
  simp only [Nat.log2_two_pow] at hκ
  rw [show ((22:ℕ):ℝ) + 7 = ((29:ℕ):ℝ) by norm_num,Real.rpow_natCast] at hκ
  unfold budget
  exact_mod_cast hκ

theorem efficient : Efficient := by
  filter_upwards [eventually_small true,eventually_small false] with κ ht hf M hm b
  refine ⟨simulator κ M b, realizes κ M hm b, (cost_simulator κ M b).trans ?_⟩
  exact Nat.mul_le_mul_right _ (by cases b <;> assumption)

end Overhead

end SigabaNeo.Examples.RegevPKE
