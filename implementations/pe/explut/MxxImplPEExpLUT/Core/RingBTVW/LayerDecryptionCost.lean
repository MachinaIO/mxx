import MxxImplPEExpLUT.Core.RingBTVW.LayerDecryption
import SigabaNeoStd.Machines.Prog.StraightSize
import MxxImplPEExpLUT.Core.RingBTVW.LayerSetupCost
import MxxImplPEExpLUT.Core.RingBTVW.LayerSetupLower

namespace AdvancedEncryption.RingBTVW.LayerProgram.Decryption

open SigabaNeo SigabaNeo.Encode SigabaNeo.Tape Fresh Family PE.BranchingProgram

private theorem widths {N K k : ℕ} (n : ℕ) (hk : 2^K < 2^k) (c : Conf N K k) :
    let v := N*K
    let a := arrayBits (N := N) n hk
    let pub := c.d*v + ((1+(2*k+2*k))*v + (a+v))
    RingBTVW.Prog.fixLen (publicCodec n hk c) = pub ∧
      RingBTVW.Prog.fixLen (keyEnc c) = c.d*v + ((1+(2*k+2*k))*v + (2*k)*v) ∧
      RingBTVW.Prog.fixLen (Encryption.ciphertextCodec hk c n) = (n*8)*(2*((2*k)*v)) + pub := by
  intro v a pub
  let row (i j : ℕ) := i*(j*v)
  let len (α : Type) [Enum α] := (Enum.list (α := α)).length
  change row (len (Fin 1)) (len (Fin c.d)) + (row (len (Fin 1)) (len (TrapCol k)) + (a+v)) = pub ∧
    row (len (Fin c.d)) (len (Fin 1)) + (row (len (TrapCol k)) (len (Fin 1)) +
      row (len (Fresh.Col k)) (len (Fin 1))) = _ ∧
    len (Fin (n*8))*row (len (Fin 2)) (len (Fresh.Col k)) +
      (row (len (Fin 1)) (len (Fin c.d)) + (row (len (Fin 1)) (len (TrapCol k)) + (a+v))) = _
  simp only [row,len,RingBTVW.Prog.len_trap,Enum.length_prod,Algo.len_fin,one_mul,pub,and_self]

private theorem header_length (S n : ℕ) (hS : 0 < S) :
    (PE.paramsWord (Growing.univ S hS n) (linearUseParams n)).length = 4*n+3 := by
  simp only [PE.paramsWord,Tape.Prog.encodeTuple_cons,Tape.Prog.encodeTuple_nil,
    List.length_append,Tape.Prog.length_frame,List.length_nil,List.length_replicate]
  change 2*n+1+(2*n+1+(2*0+1+0)) = _
  omega

private theorem input_size (S n : ℕ) (hS : 0 < S) :
    let m := parameterIndex S n
    let d := columns m
    let k := digits m
    let v := degree m * modulusBits m
    let a := arrayBits (N := degree m) n (digit_capacity m)
    let pub := d*v + ((1+(2*k+2*k))*v + (a+v))
    let sk := d*v + ((1+(2*k+2*k))*v + (2*k)*v)
    let ct := (n*8)*(2*((2*k)*v)) + pub
    inputBound S n hS = (2*(4*n+3)+1) + ((2*(pub+sk)+1) + ((2*predicateBound S n+1) + (2*ct+1))) := by
  let m := parameterIndex S n
  obtain ⟨hp,hs,hc⟩ := widths n (digit_capacity m) (config m (predicateBound S n))
  dsimp only [inputBound]
  rw [header_length]
  change _ + ((2*(RingBTVW.Prog.fixLen _ + RingBTVW.Prog.fixLen _)+1) +
    ((2*predicateBound S n+1) + (2*RingBTVW.Prog.fixLen _+1))) = _
  rw [hp,hs,hc]
  rfl

set_option maxRecDepth 8000 in
theorem input_degree (S : ℕ) (hS : 0 < S) : PolyCost (fun n => inputBound S n hS) 17 := by
  have idx : PolyCost (fun n : ℕ => n) 1 := PolyCost.index
  simp only [input_size,public_array_length,predicateBound,gateBound]
  apply PolyCost.weaken
  · with_reducible
      repeat' first | exact idx | exact PolyCost.const _ | exact columns_upper _
                    | exact digits_upper _ | exact ring_upper _ | exact width_upper _
                    | apply PolyCost.mul | apply PolyCost.add | apply PolyCost.pow
  · decide

/-- The parser's input includes the public array even when the predicate has the shortest encoding. -/
theorem input_lower (S n : ℕ) (hS : 0 < S) : n^17 ≤ inputBound S n hS := by
  have h := public_array_lower S n hS
  rw [input_size]
  dsimp only at *
  omega

private noncomputable abbrev prefixWidth (S n : ℕ) :=
  let m := parameterIndex S n
  publicWidth n (digit_capacity m) (config m (predicateBound S n))

/-- Clock of the first subprogram of Dec on its actual 796-tape input layout. -/
noncomputable def frontClock (S : ℕ) (hS : 0 < S) (n : ℕ) :=
  (Tape.Prog.map frontPorts (DecFront.program S n (prefixWidth S n))).timeBoundT
    (Tape.Prog.inputBound (7 : Fin 796) (inputBound S n hS))

theorem instruction_degree (S : ℕ) : PolyCost (KeyFront.instructionCount S) 2 := by
  have idx : PolyCost (fun n : ℕ => n) 1 := PolyCost.index
  unfold KeyFront.instructionCount operandWidth
  apply PolyCost.weaken
  · with_reducible repeat' first | exact idx | exact PolyCost.const _ | apply PolyCost.add | apply PolyCost.mul
  · decide

private noncomputable abbrev frontSpace (S : ℕ) (hS : 0 < S) (n : ℕ) :=
  inputBound S n hS + KeyFront.instructionCount S n + prefixWidth S n + 1

set_option maxHeartbeats 1500000 in
private theorem front_space_degree (S : ℕ) (hS : 0 < S) : PolyCost (frontSpace S hS) 17 := by
  let M := fun n => inputBound S n hS
  have hM := input_degree S hS
  have hW : PolyCost (prefixWidth S) 17 := hM.mono fun n => by
    dsimp only [inputBound,prefixWidth]
    omega
  have bound := ((hM.add (instruction_degree S)).add hW).add (PolyCost.const 1)
  exact bound

private noncomputable abbrev afterFront (S : ℕ) (hS : 0 < S) (n : ℕ) :=
  (Tape.Prog.map frontPorts (DecFront.program S n (prefixWidth S n))).lenBoundT
    (Tape.Prog.inputBound (7 : Fin 796) (inputBound S n hS))

theorem front_upper (S : ℕ) (hS : 0 < S) : PolyCost (frontClock S hS) 34 := by
  let M := fun n => inputBound S n hS
  have hL := front_space_degree S hS
  apply ((PolyCost.const 100000).mul (hL.pow 2)).mono
  intro n
  let l := Tape.Prog.inputBound (7 : Fin 796) (M n)
  have fits (i) : l i ≤ M n := by simp [l,Tape.Prog.inputBound,Function.update_apply]; split <;> omega
  exact ((DecFront.program_bounds frontPorts S n (prefixWidth S n) (M n)) l fits).1

private theorem afterFront_fits (S : ℕ) (hS : 0 < S) (n : ℕ) (i : Fin 796) :
    afterFront S hS n i ≤ 100*frontSpace S hS n := by
  let M := inputBound S n hS
  let l := Tape.Prog.inputBound (7 : Fin 796) M
  have fits (i) : l i ≤ M := by simp [l,Tape.Prog.inputBound,Function.update_apply]; split <;> omega
  exact ((DecFront.program_bounds frontPorts S n (prefixWidth S n) M) l fits).2 i

private noncomputable abbrev distribution (S n : ℕ) :=
  distribute (degree (parameterIndex S n)) (modulusBits (parameterIndex S n))

private theorem distribution_count_degree (S : ℕ) :
    PolyCost (fun n => (distribution S n).pcount) 6 := by
  apply PolyCost.mono _ (fun n => (distribute_count ..).2)
  have k := width_upper S
  have r := ring_upper S
  exact ((PolyCost.const 796).mul ((k.add (((PolyCost.const 2).mul (k.add (PolyCost.const 1))).mul r)).add
    (PolyCost.const 1))).add (PolyCost.const 6)

set_option maxHeartbeats 1500000 in
attribute [local irreducible] PolyCost in
open Tape.Prog in
/-- States of Dec's two front-end programs, including the unrolled predicate conversion. -/
theorem prefix_states (S : ℕ) (hS : 0 < S) : PolyCost (fun n =>
    (Tape.Prog.map frontPorts (DecFront.program S n (prefixWidth S n))).size +
    (distribution S n).size) 17 := by
  have conv := polySize_of_pcount (fun n => (KeyFront.fromPredicate S n).flat)
    (fun n => (KeyFront.fromPredicate_count S n).1)
    (by simpa only [(KeyFront.fromPredicate_count ..).2] using instruction_degree S)
  have width : PolyCost (prefixWidth S) 17 := (input_degree S hS).mono (fun n => by
    dsimp only [inputBound,prefixWidth]; omega)
  have copy := polySize_of_pcount (fun n => appendP (2 : Fin 8) 5 (prefixWidth S n))
    (fun _ => loopFree_appendP ..)
    (by simpa only [pcount_appendP] using ((PolyCost.const 2).mul width).add (PolyCost.const 1))
  have dist := polySize_of_pcount (distribution S) (fun n => (distribute_count ..).1) (distribution_count_degree S)
  simp only [size_map,DecFront.program,Tape.Prog.size_seq]
  exact ((PolyCost.const _).add (conv.add ((PolyCost.const _).add
    (copy.add ((PolyCost.const _).add (PolyCost.const _)))))).add dist

noncomputable def distributionClock (S : ℕ) (hS : 0 < S) (n : ℕ) :=
  (distribution S n).timeBoundT (afterFront S hS n)

theorem distribution_clock_upper (S : ℕ) (hS : 0 < S) :
    PolyCost (distributionClock S hS) 23 := by
  have p := distribution_count_degree S
  have m := (PolyCost.const 100).mul (front_space_degree S hS)
  exact (p.mul (((PolyCost.const 2).mul (m.add p)).add (PolyCost.const 5))).mono
    fun n => Tape.Prog.timeBoundT_le_pcount _ (distribute_count ..).1 _ (afterFront_fits S hS n)

noncomputable abbrev circuitEntry (S : ℕ) (hS : 0 < S) (n : ℕ) :=
  (distribution S n).lenBoundT (afterFront S hS n)

/-- The data tape retained for the final dot products holds at least a whole public key. -/
theorem circuit_entry_data (S n : ℕ) (hS : 0 < S) : n^17 ≤ circuitEntry S hS n 0 := by
  let m := parameterIndex S n
  let c := config m (predicateBound S n)
  let hk := digit_capacity m
  let width := publicWidth n hk c
  let pub := List.replicate width false
  let input := encodeTuple [[],pub,[],[]]
  have len : input.length ≤ inputBound S n hS := by
    simp only [input,pub,Tape.Prog.encodeTuple_cons,Tape.Prog.encodeTuple_nil,Tape.Prog.length_frame,
      List.length_append,List.length_nil,List.length_replicate,inputBound]
    dsimp only [width,hk,c,m]; omega
  let p := DecFront.program S n width
  have run : p.run (inputStore 7 input) 0 = pub := by
    have h := DecFront.program_run_word S n [] [] pub [] []
    rw [show pub.length = width from List.length_replicate ..] at h
    have out := congrFun h (0 : Fin 8)
    change _ = pub ++ [] ++ [] at out
    simpa only [List.append_nil] using out
  have bound := Tape.Prog.lenBoundT_spec p _ _ (Tape.Prog.fits_inputStore 7 len) _ (by
    rw [Tape.Prog.law_eq_run_of_coinFree p (DecFront.program_cert ..).2]; exact (PMF.mem_support_pure_iff _ _).mpr rfl)
  have lower := bound 0
  rw [run, List.length_replicate] at lower
  have hp := (widths n hk c).1
  have array := public_array_lower S n hS
  change width = _ at hp
  have raw : n^17 ≤ width := by dsimp only [hk,m] at hp; dsimp only at array; omega
  have front : n^17 ≤ afterFront S hS n 0 := by
    change _ ≤ (Tape.Prog.map frontPorts p).lenBoundT _ (frontPorts 0)
    rw [Tape.Prog.lenBoundT_map_apply]
    have eq : Tape.Prog.inputBound (7 : Fin 796) (inputBound S n hS) ∘ frontPorts =
        Tape.Prog.inputBound (7 : Fin 8) (inputBound S n hS) := by
      funext i; fin_cases i <;> rfl
    change _ ≤ p.lenBoundT (Tape.Prog.inputBound (7 : Fin 796) (inputBound S n hS) ∘ frontPorts) 0
    rw [eq]
    exact raw.trans lower
  have keeps (N K : ℕ) (l : Fin 796 → ℕ) : (distribute N K).lenBoundT l 0 = l 0 := by
    simp only [distribute,Tape.Prog.lenBoundT,Tape.Prog.cp,Prim.lenT,setTapes_lengths]
    split
    · rename_i h
      have bad := (List.mem_filter.mp h).2
      exact Bool.noConfusion (show false = true from bad)
    · rfl
  exact front.trans_eq (keeps ..).symm

theorem circuit_entry_space (S : ℕ) (hS : 0 < S) :
    PolyCost (fun n => supB (circuitEntry S hS n)) 17 := by
  have space := ((PolyCost.const 100).mul (front_space_degree S hS)).add (distribution_count_degree S)
  apply space.mono
  intro n
  exact Finset.sup_le fun i _ => Tape.Prog.lenBoundT_le_pcount _ (distribute_count ..).1 _
    (afterFront_fits S hS n) i

theorem front_clock_lower (S n : ℕ) (hS : 0 < S) : n^34 ≤ frontClock S hS n := by
  let l := Tape.Prog.inputBound (7 : Fin 796) (inputBound S n hS)
  have atInput : l (frontPorts 7) = inputBound S n hS := Function.update_self ..
  rw [show 34 = 17*2 by decide,pow_mul]
  exact (Nat.pow_le_pow_left ((input_lower S n hS).trans_eq atInput.symm) 2).trans
    (DecFront.program_clock_lower frontPorts S n (prefixWidth S n) l)

theorem front_clock_tight (S : ℕ) (hS : 0 < S) :
    TightCost (frontClock S hS) (.polynomial 34 (by decide)) := by
  apply TightCost.of_polynomial _ ((front_upper S hS).costLe (by decide)) 1
  apply Filter.Eventually.of_forall
  intro n
  rw [one_mul]
  convert (show (n : ℝ)^34 ≤ (frontClock S hS n : ℝ) from by exact_mod_cast front_clock_lower S n hS) using 1
  norm_num

theorem front_clock_le_machine (S n : ℕ) (hS : 0 < S) :
    frontClock S hS n ≤ (machine S n hS).time := by
  change _ ≤ (_ + ((frontClock S hS n) + _)) + _
  exact ((Nat.le_add_right ..).trans (Nat.le_add_left ..)).trans (Nat.le_add_right ..)

theorem clock_lower (S n : ℕ) (hS : 0 < S) : n^34 ≤ (machine S n hS).time := by
  rw [show 34 = 17*2 by decide,pow_mul]
  exact (Nat.pow_le_pow_left (input_lower S n hS) 2).trans (input_clock_lower S n hS)

end AdvancedEncryption.RingBTVW.LayerProgram.Decryption
