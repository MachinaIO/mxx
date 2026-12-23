import MxxImplPEExpLUT.Core.ExpLUT.Prog.SetupConf
import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerKeySize
import SigabaNeoStd.Machines.Prog.FamilyCost

/-! A degree certificate for the clock and transition table of the compiled Setup. -/

namespace AdvancedEncryption.ExpLUT.LayerFamily

open Cslib SigabaNeo SigabaNeo.Tape SigabaNeo.Tape.XProg SigabaNeo.Tape.Sym
open Prog AdvancedEncryption.RingBTVW.Prog

set_option maxHeartbeats 600000
set_option maxRecDepth 10000

/-- Infer a degree from the displayed arithmetic without unfolding machine definitions. -/
local macro "setup_poly_cost" : tactic =>
  `(tactic| repeat' first
    | with_reducible assumption
    | with_reducible exact PolyCost.const _
    | with_reducible apply PolyCost.add
    | with_reducible apply PolyCost.mul
    | with_reducible apply PolyCost.pow
    | with_reducible apply PolyCost.sub)

private theorem uc_degree {N K m S : ℕ → ℕ} (hN : PolyCost N 2) (hK : PolyCost K 2)
    (hm : PolyCost m 7) (hs : PolyCost S 11) :
    PolyCost (fun n => ucT (N n) (K n) (m n) (S n)) 22 := by
  unfold ucT XProg.countT tCoin appT'
  simp only [Nat.mul_zero, Nat.add_zero, Nat.zero_add, Nat.mul_one]
  apply PolyCost.weaken
  · setup_poly_cost
  · decide

private theorem setup_bound_degree (b : ℕ) {N K mb S M I : ℕ → ℕ} (hi : PolyCost I 1)
    (hN : PolyCost N 2) (hK : PolyCost K 2) (hm : PolyCost mb 4)
    (hs : PolyCost S 11) (hM : PolyCost M 11) :
    PolyCost (fun n => setupTFn (N n) (K n) b (mb n) (bEntB (N n) (K n))
      (I n) (S n) (M n) n) 25 := by
  have det : PolyCost (fun n => detTn (N n) (K n) (mb n) (M n)) 25 := by
    unfold detTn
    simp only [wMatM,wGr,pEval,mEval,SigabaNeo.Tape.Prog.SpecT.vars,List.headD_cons,
      List.tail_cons,pow_zero,pow_one,one_mul,mul_one,add_zero]
    apply PolyCost.weaken
    · setup_poly_cost
    · decide
  have tmpl : PolyCost (fun n => tmplTn (N n) (K n) (mb n) (M n)) 17 := by
    unfold tmplTn
    apply PolyCost.weaken
    · setup_poly_cost
    · decide
  have out : PolyCost (fun n => outT (M n)) 22 := by
    unfold outT mAll appT' frT'
    apply PolyCost.weaken
    · setup_poly_cost
    · decide
  have hn : PolyCost (fun n : ℕ => n) 1 := PolyCost.index
  have sample : PolyCost (fun n => smpTn (N n) (K n) b (mb n) (bEntB (N n) (K n)) (S n) n) 25 := by
    unfold smpTn
    simp only [bEntB,bCoin,bZeros,Bnd.prim,Bnd.count,Bnd.seq,Nat.mul_zero,Nat.mul_one,
      Nat.add_zero,zero_add]
    unfold XProg.countT tCoin tBit
    apply PolyCost.weaken
    · repeat' first
        | with_reducible assumption
        | with_reducible exact PolyCost.const _
        | with_reducible apply PolyCost.add
        | with_reducible apply PolyCost.mul
        | with_reducible apply PolyCost.sub
        | (apply uc_degree <;> apply PolyCost.weaken <;> first | decide | solve | setup_poly_cost)
    · decide
  unfold setupTFn
  apply PolyCost.weaken
  · setup_poly_cost
  · decide

private def scratch (D : Dims) (layers : ℕ) : ℕ :=
  (D.mb + nB2 D + nH D + nAAt D layers + nA0 D + nAinAt D layers + nAaut D + 2 + D.K + 1) * (D.N*D.K)

private noncomputable def top (D : Dims) (layers input : ℕ) : ℕ :=
  sT D (binSampler D).B (scratch D layers) + 7*D.K + input + D.K*(D.N*D.K) + D.mb*D.K*(D.N*D.K)

private theorem members (D : Dims) (layers : ℕ) {x : ℕ}
    (hx : x ∈ [D.mb, nB2 D, nH D, nAAt D layers, nA0 D, nAinAt D layers, nAaut D, 2, D.K]) :
    x*(D.N*D.K) ≤ scratch D layers := by
  apply Nat.mul_le_mul_right
  simp only [List.mem_cons, List.not_mem_nil, or_false] at hx
  omega

private theorem scratch_ge (D : Dims) (layers : ℕ) : D.N*D.K ≤ scratch D layers := by
  unfold scratch
  exact Nat.le_mul_of_pos_left _ (by omega)

private theorem bounds (D : Dims) (layers input : ℕ) : SetupBounds D (binSampler D).B input (scratch D layers) (top D layers input) layers := by
  have h := scratch_ge D layers
  have hp := NK_pos D
  have hb : (binSampler D).B = bEntB D.N D.K := rfl
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro x hx
    exact members D layers (by simp only [List.mem_cons, List.not_mem_nil, or_false] at hx ⊢; tauto)
  · rw [hb]; simp [bEntB, bCoin, bZeros, Bnd.count, Bnd.prim, Bnd.seq]; omega
  · rw [hb]; simp [bEntB, bCoin, bZeros, Bnd.count, Bnd.prim, Bnd.seq]; omega
  all_goals unfold top; omega

private def tableFactor (m : ℕ) := 195*m+2072+34*(195*m+36)+2000004

private theorem table_bound (D : Dims) (layers input : ℕ) :
    let m := scratch D layers
    ((setupLayers layers (binSampler D)).toMachineT 126 124 input).descLen ≤
      6 * tableFactor m * 3^128 * (4+4*128+tableFactor m) := by
  let m := scratch D layers
  have counts : SetupCounts D m layers :=
    fun _ hx => (members D layers hx).trans_lt Nat.lt_two_pow_self
  have sam : (binSampler D).P.size ≤ 195*m+2072 :=
    size_entB_le (N := D.N) (K := D.K) (m := m)
      ((Nat.sub_le _ _).trans_lt ((scratch_ge D layers).trans_lt Nat.lt_two_pow_self))
  apply (descLen_setupLayers_le (binSampler D) input counts).trans
  change 6 * _ * 3^128 * (4+4*128+_) ≤ 6 * tableFactor m * 3^128 * (4+4*128+tableFactor m)
  unfold tableFactor
  gcongr

private theorem table_degree {m : ℕ → ℕ} (h : PolyCost m 11) :
    PolyCost (fun n => 6 * tableFactor (m n) * 3^128 * (4+4*128+tableFactor (m n))) 22 := by
  unfold tableFactor
  apply PolyCost.weaken
  · setup_poly_cost
  · decide

private theorem scratch_degree (dims : ℕ → Dims) (b : ℕ) (fixed : ∀ n, (dims n).b = b)
    (hN : PolyCost (fun n => (dims n).N) 2) (hK : PolyCost (fun n => (dims n).K) 2)
    (hm : PolyCost (fun n => (dims n).mb) 4) :
    PolyCost (fun n => scratch (dims n) n) 11 := by
  have hn : PolyCost (fun n : ℕ => n) 1 := PolyCost.index
  simp only [scratch,nB2_eq,nH_eq,nAAt_eq,nAinAt_eq,
    fixed]
  apply PolyCost.weaken
  · setup_poly_cost
  · decide

private theorem top_degree (dims : ℕ → Dims) (input : ℕ → ℕ) (hI : PolyCost input 1)
    (hN : PolyCost (fun n => (dims n).N) 2) (hK : PolyCost (fun n => (dims n).K) 2)
    (hm : PolyCost (fun n => (dims n).mb) 4) (hs : PolyCost (fun n => scratch (dims n) n) 11) :
    PolyCost (fun n => top (dims n) n (input n)) 11 := by
  unfold top sT
  have es (n) : (binSampler (dims n)).B.s = 0 := by
    change (bEntB _ _).s = 0
    simp [bEntB,bZeros,bCoin,Bnd.seq,Bnd.prim,Bnd.count]
  simp only [es,Nat.mul_zero,Nat.add_zero]
  apply PolyCost.weaken
  · setup_poly_cost
  · decide

private theorem combined (machines : ℕ → Machine)
    (h : PolyCost (fun n => (machines n).time) 25)
    (d : PolyCost (fun n => (machines n).descLen) 22) :
    PolyCost (fun n => (machines n).cost) 25 := by
  unfold Machine.cost
  exact @PolyCost.add (fun n => (machines n).time) (fun n => (machines n).descLen) 25 22 h d

set_option maxHeartbeats 250000 in
private theorem compiled_degree (dims : ℕ → Dims) (input : ℕ → ℕ) (b : ℕ)
    (fixed : ∀ n, (dims n).b = b) (hI : PolyCost input 1)
    (hN : PolyCost (fun n => (dims n).N) 2) (hK : PolyCost (fun n => (dims n).K) 2)
    (hm : PolyCost (fun n => (dims n).mb) 4) :
    PolyCost (fun n => ((setupLayers n (binSampler (dims n))).toMachineT 126 124 (input n)).cost) 25 := by
  have hs := scratch_degree dims b fixed hN hK hm
  have ht := top_degree dims input hI hN hK hm hs
  have tm := setup_bound_degree b hI hN hK hm hs ht
  have clock : PolyCost (fun n => ((setupLayers n (binSampler (dims n))).toMachineT 126 124 (input n)).time) 25 := by
    apply tm.mono
    intro n
    rw [← fixed n]
    exact (time_setupLayers_le (binSampler (dims n)) (bounds (dims n) n (input n)) le_rfl).trans_eq
      (setupTF_eq (dims n) (binSampler (dims n)).B (input n) (scratch (dims n) n)
        (top (dims n) n (input n)) n)
  have desc : PolyCost (fun n => ((setupLayers n (binSampler (dims n))).toMachineT 126 124 (input n)).descLen) 22 := by
    apply PolyCost.mono (g := fun n => 6 * tableFactor (scratch (dims n) n) * 3^128 *
      (4+4*128+tableFactor (scratch (dims n) n)))
    · exact table_degree hs
    · exact fun n => table_bound (dims n) n (input n)
  exact combined (fun n => (setupLayers n (binSampler (dims n))).toMachineT 126 124 (input n)) clock desc

/-- An all-size upper bound for the actual clock plus the transition table. -/
theorem setup_cost_degree (S : ℕ) (hS : 0 < S) : PolyCost (fun n => (setupMachine S hS n).cost) 25 := by
  let b := address S
  let dims := dimensions b
  let input (n : ℕ) := (setupInput S hS n).length
  have hI : PolyCost input 1 := ⟨8, fun n => by
    change (encodeTuple [PE.paramsWord _ _]).length ≤ _
    simp only [PE.paramsWord, Tape.Prog.encodeTuple_cons, Tape.Prog.encodeTuple_nil, List.length_append,
      Tape.Prog.length_frame, List.length_nil, List.length_replicate]
    change 2*(2*n+1+(2*n+1+(2*0+1+0)))+1+0 ≤ _
    rw [pow_one]; omega⟩
  have hN : PolyCost (fun n => (dims n).N) 2 := ⟨_,ring_size_upper b⟩
  have hK : PolyCost (fun n => (dims n).K) 2 :=
    ⟨1024*(b+16)^2, fun n => by change 1024*((b+16)*(n+1))^2 ≤ _; rw [mul_pow, ← mul_assoc]⟩
  have hu : PolyCost (unitSize b) 1 := ⟨b+16,fun n => by simp [unitSize]⟩
  have hm : PolyCost (fun n => (dims n).mb) 4 :=
    ((PolyCost.const 3).mul (hN.mul hK)).add ((PolyCost.const 408).mul hu)
  exact compiled_degree dims input b (fun _ => rfl) hI hN hK hm

end AdvancedEncryption.ExpLUT.LayerFamily
