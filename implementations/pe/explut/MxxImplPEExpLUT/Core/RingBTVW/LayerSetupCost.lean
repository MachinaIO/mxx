import MxxImplPEExpLUT.Core.RingBTVW.LayerSetupBounds
import SigabaNeoStd.Machines.Prog.WeightedPolynomial
import SigabaNeoStd.Machines.Prog.TableCost

namespace AdvancedEncryption.RingBTVW.LayerProgram

open SigabaNeo SigabaNeo.Tape SigabaNeo.Tape.XProg SigabaNeo.Tape.Sym
open Cslib Family AdvancedEncryption.RingBTVW.Prog AdvancedEncryption.RingBTVW.Prog.TightS

private theorem modulus_ge_six (n : ℕ) : 6 ≤ modulusBits n :=
  (by decide : 6 ≤ 2^27).trans (Nat.pow_le_pow_right (by decide) (by omega))

section
variable (n L : ℕ)
theorem sampler_width : (sampler n L).B.a = modulusBits n := by
  change (bCbd 16 6 _).a = _
  simp [bCbd, Bnd.seq, Bnd.rep_a, bChain_a _ _ (modulus_ge_six n), bCoin2, bStep, Bnd.ite, Bnd.prim]

theorem sampler_scratch : (sampler n L).B.s = 64 := by
  change (bCbd 16 6 _).s = _
  simp [bCbd, Bnd.seq, Bnd.rep_s, bChain_s, bCoin2, bStep, Bnd.ite, Bnd.prim]

theorem sampler_threshold : (sampler n L).B.S₀ ≤ modulusBits n := by
  have h₁ := Bnd.rep_S₀_le bCoin2 (16+16)
  have h₂ := Bnd.rep_S₀_le (Bnd.prim 0 1) 16
  have h₃ := Bnd.rep_S₀_le bStep 16
  have h₄ := Bnd.rep_S₀_le (((Bnd.prim 0 0).ite (Bnd.prim 0 0)).seq (Bnd.prim 0 0)) 16
  have h₅ := bChain_S₀_le (modulusBits n) 6 (16+16)
  change (bCbd 16 6 _).S₀ ≤ _
  simp only [bCbd, Bnd.seq, bCoin2, bStep, Bnd.prim, Bnd.ite] at *
  have := modulus_ge_six n
  omega

def samplerFactor (n : ℕ) := 1000000*(modulusBits n+1)

theorem sampler_linear : Lin (sampler n L).B.T (samplerFactor n) (samplerFactor n) := by
  have hC := lin_bChain (modulusBits n) 6 (lin_bLeaf _ 6) (16+16)
  have hD := lin_Bseq (lin_Bite (lin_Bprim 0 0) (lin_Bprim 0 0)) (lin_Bprim 0 0)
  have h := lin_Bseq (lin_Brep lin_bCoin2 (16+16)) (lin_Bseq (lin_Brep (lin_Bprim 0 1) 16)
    (lin_Bseq (lin_Brep lin_bStep 16) (lin_Bseq (lin_Brep hD 16) hC)))
  apply h.mono <;>
    simp only [Bnd.rep_a, Bnd.rep_s, bCoin2, bStep, Bnd.ite, Bnd.seq, Bnd.prim, samplerFactor] <;>
    omega

end

private def weights : List ℕ := [0,4,2,2,6,1,2,2,0,1]

set_option maxRecDepth 12000
set_option maxHeartbeats 4000000

private theorem detBound {ρ : ℕ → List ℕ} (h : Degrees ρ weights) :
    PolyCost (fun n => detCostT (ρ n)) 34 := by
  unfold detCostT appT' frT' bnd
  apply PolyCost.weaken
  · with_reducible
      repeat' first | exact h.polyCost _ | exact PolyCost.const _
                    | apply PolyCost.add | apply PolyCost.mul
  · decide +kernel

private theorem clock_degree {N K k d input : ℕ → ℕ}
    (hN : PolyCost N 4) (hK : PolyCost K 2) (hk : PolyCost k 2) (hd : PolyCost d 6)
    (hi : PolyCost input 1) :
    PolyCost (fun n => setupF (N n) (K n) (k n) (d n) (input n) (K n) (K n) 64
      (1000000*(K n+1)) (1000000*(K n+1)) (8*n)) 34 := by
  let params n := [0,N n,K n,k n,d n,input n,K n,K n,64,8*n]
  have idx : PolyCost (fun n : ℕ => n) 1 := PolyCost.index
  have attr := (PolyCost.const 8).mul PolyCost.index
  have env : Degrees params weights := .cons (PolyCost.const _) <| .cons hN <| .cons hK <|
    .cons hk <| .cons hd <| .cons hi <| .cons hK <| .cons hK <| .cons (PolyCost.const _) <| .cons attr .nil
  have det := detBound env
  unfold setupF lxB countT tCoin
  dsimp only
  apply PolyCost.weaken
  · with_reducible
      repeat' first | exact det | exact env.polyCost _ | exact PolyCost.index | assumption | exact PolyCost.const _
                    | apply PolyCost.add | apply PolyCost.mul | apply PolyCost.pow
  · decide +kernel

theorem scale_upper (S : ℕ) : PolyCost (fun n => scale (parameterIndex S n)) 1 := by
  have hi : PolyCost (parameterIndex S) 1 := ⟨128*(3+S*1020),fun n => by unfold parameterIndex; ring_nf; omega⟩
  exact ((PolyCost.const 2).mul (hi.add (PolyCost.const 1))).mono fun n => scale_le _

theorem ring_upper (S : ℕ) : PolyCost (fun n => degree (parameterIndex S n)) 4 := by
  simp only [degree_eq]
  exact (PolyCost.const _).mul ((scale_upper S).pow 4)

theorem width_upper (S : ℕ) : PolyCost (fun n => modulusBits (parameterIndex S n)) 2 := by
  simp only [modulusBits_eq]
  exact (PolyCost.const _).mul ((scale_upper S).pow 2)

theorem columns_upper (S : ℕ) : PolyCost (fun n => columns (parameterIndex S n)) 6 := by
  simp only [columns_eq]
  exact (PolyCost.const _).mul ((scale_upper S).pow 6)

theorem digits_upper (S : ℕ) : PolyCost (fun n => digits (parameterIndex S n)) 2 :=
  (width_upper S).add (PolyCost.const 1)

open PE.BranchingProgram

theorem setup_clock_degree (S : ℕ) (hS : 0 < S) : PolyCost (fun n => (setupMachine S hS n).time) 34 := by
  let input n := (encodeTuple [PE.paramsWord (Growing.univ S hS n) (linearUseParams n)]).length
  have inp : PolyCost input 1 := ⟨8,fun n => by
    change (encodeTuple [PE.paramsWord _ _]).length ≤ _
    simp only [PE.paramsWord, Tape.Prog.encodeTuple_cons, Tape.Prog.encodeTuple_nil, List.length_append,
      Tape.Prog.length_frame, List.length_nil, List.length_replicate]
    change 2*(2*n+1+(2*n+1+(2*0+1+0)))+1+0 ≤ _
    rw [pow_one]; omega⟩
  apply (clock_degree (ring_upper S) (width_upper S) (digits_upper S) (columns_upper S) inp).mono
  intro n
  let m := parameterIndex S n
  let L := predicateBound S n
  have h := SetupBounds.machine_clock n (digit_capacity m) (config m L) (sampler m L) (input n)
    (modulusBits m) (Nat.one_le_two_pow) (sampler_threshold m L) (sampler_linear m L)
  rw [sampler_width, sampler_scratch] at h
  exact h

theorem literal_program_degree {k d} (i j : Fin k) {f : ℕ → ℕ} (h : PolyCost f d) :
    PolyCost (fun n => (natP i j (f n)).size) d := by
  have g := ((PolyCost.const 195).mul h).add (PolyCost.const 36)
  simpa only [Nat.zero_add,Nat.max_zero] using
    g.mono (f := fun n => (natP i j (f n)).size) (fun n => size_natP_le i j _ _ Nat.lt_two_pow_self)

local macro "states_degree" : tactic => `(tactic| repeat' first
  | with_reducible assumption
  | with_reducible exact PolyCost.const _
  | with_reducible exact ring_upper _
  | with_reducible exact width_upper _
  | with_reducible exact digits_upper _
  | with_reducible exact columns_upper _
  | with_reducible apply literal_program_degree
  | with_reducible apply PolyCost.add
  | with_reducible apply PolyCost.mul
  | with_reducible apply PolyCost.sub
  | with_reducible apply PolyCost.pow)

private theorem chainDegree (S m j : ℕ) :
    PolyCost (fun n => (chainP (modulusBits (parameterIndex S n)) 6 16 m j).size) 2 := by
  have leaf (v : ℤ) : PolyCost (fun n => (leafP (modulusBits (parameterIndex S n)) 6 v).size) 2 := by
    simp only [leafP,withCount,size_seq]
    apply PolyCost.weaken
    · states_degree
    · decide
  induction m generalizing j with
  | zero => exact leaf _
  | succ m ih =>
    simp only [chainP,size_ifBlank,size_seq]
    have a := leaf ((j : ℤ)-(↑(16 : ℕ) : ℤ))
    have b := ih (j+1)
    apply PolyCost.weaken
    · states_degree
    · decide

theorem sampler_program_degree (S : ℕ) : PolyCost (fun n => (sampler (parameterIndex S n) (predicateBound S n)).P.size) 2 := by
  change PolyCost (fun n => (cbdP 16 6 (modulusBits (parameterIndex S n))).size) 2
  simp only [cbdP,size_seq]
  have chain := chainDegree S 32 0
  apply PolyCost.weaken
  · states_degree
  · decide

private theorem detDegree (S : ℕ) :
    PolyCost (fun n => (setupDet (N := degree (parameterIndex S n)) (K := modulusBits (parameterIndex S n)) (k := digits (parameterIndex S n))).size) 16 := by
  simp only [setupDet,c0P,b1P,size_seq,size_frame]
  apply PolyCost.weaken
  · states_degree
  · decide

theorem setup_states_degree (S : ℕ) (hS : 0 < S) :
    PolyCost (fun n => (setupMachine S hS n).states) 17 := by
  have cols (n : ℕ) : (Encode.Enum.list (α := Fin (config (parameterIndex S n) (predicateBound S n)).d)).length =
      columns (parameterIndex S n) := Algo.len_fin _
  simp only [setupMachine,states_toMachineT,card_state,setupProgram,coinsF,repF,withCount,forN,
    size_seq,size_frame,size_loop,public_array_length,nRowC,nRowD,Encode.Enum.length_prod,cols,Algo.len_fin]
  have hs := sampler_program_degree S
  have hd := detDegree S
  have idx : PolyCost (fun n : ℕ => n) 1 := PolyCost.index
  apply PolyCost.weaken
  · states_degree
  · decide

/-- The clock and transition table together have tight degree 34. -/
theorem setup_cost_tight (S : ℕ) (hS : 0 < S) :
    TightCost (fun n => (setupMachine S hS n).cost) (.polynomial 34 (by decide)) := by
  have upper := Machine.polyCost_bitLength (M := setupMachine S hS) (k := 96) (fun _ => rfl)
    (setup_clock_degree S hS) (setup_states_degree S hS)
  apply TightCost.of_polynomial _ (upper.costLe (by decide)) 1
  apply Filter.Eventually.of_forall
  intro n
  have lower : n^34 ≤ (setupMachine S hS n).cost :=
    (setup_clock_lower S hS n).trans (Nat.le_add_right ..)
  rw [one_mul]
  convert (show (n : ℝ)^34 ≤ ((setupMachine S hS n).cost : ℝ) by exact_mod_cast lower) using 1
  norm_num

end AdvancedEncryption.RingBTVW.LayerProgram
