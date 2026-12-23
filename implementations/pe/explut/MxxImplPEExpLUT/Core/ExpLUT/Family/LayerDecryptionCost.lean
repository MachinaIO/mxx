import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerDecryptionMachine
import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerKeySize
import MxxImplPEExpLUT.Core.ExpLUT.Prog.SetupConf
import MxxImplPEExpLUT.Core.ExpLUT.Prog.EncParserCost
import SigabaNeoStd.Machines.Prog.FirstRoundLower

namespace AdvancedEncryption.ExpLUT.LayerFamily.Address

open SigabaNeo SigabaNeo.Encode SigabaNeo.Tape SigabaNeo.Lattices
  AdvancedEncryption.ExpLUT.Prog PE.BranchingProgram

private theorem word_sizes (D : Dims) (n : ℕ) :
    codecSize (ctEncAt D n) ≤ publicBits D n ∧
    codecSize (keyEnc D) ≤ (2^D.b+1)*publicBits D n := by
  simp only [codecSize,publicBits,KColt,KCol,BCol,Wb,Jh,Col,Dig,Prog.len_sum,Enum.length_prod,len_fin]
  constructor <;> ring_nf <;> omega

noncomputable def decInputSize (S : ℕ) (hS : 0 < S) (t : ℕ) :=
  inputLength (dimensions (address S) (t+1)) S t
    (PE.paramsWord (Growing.univ S hS (t+1)) (linearUseParams (t+1)))

attribute [local irreducible] PolyCost

set_option maxHeartbeats 1600000 in
theorem dec_input_upper (S : ℕ) (hS : 0 < S) : PolyCost (decInputSize S hS) 11 := by
  let b := address S
  let pub := (public_degree b).succIndex
  have header := ((PolyCost.const 4).mul (PolyCost.index.add (PolyCost.const 1))).add (PolyCost.const 3)
  have tab := ((PolyCost.index.mul (PolyCost.const (2^b))).mul (PolyCost.const b)).add (PolyCost.const (2^b))
  apply (((PolyCost.const 2).mul ((((header.add pub).add ((PolyCost.const (2^b+1)).mul pub)).add tab).add pub)).add
    (PolyCost.const 4)).mono
  intro t
  let D := dimensions b (t+1)
  have hs := word_sizes D (t+1)
  have pk : codecSize (mpkEncAt D (t+1)) = publicBits D (t+1) := public_size ..
  change 2*((PE.paramsWord _ _).length+codecSize (mpkEncAt D (t+1))+codecSize (keyEnc D)+
    t*2^b*b+2^b+codecSize (ctEncAt D (t+1)))+4 ≤ _
  rw [pk]
  have headLen : (PE.paramsWord (Growing.univ S hS (t+1)) (linearUseParams (t+1))).length = 4*(t+1)+3 := by
    simp only [PE.paramsWord,Tape.Prog.encodeTuple_cons,Tape.Prog.encodeTuple_nil,List.length_append,
      Tape.Prog.length_frame,List.length_nil,List.length_replicate]
    change 2*(t+1)+1+(2*(t+1)+1+(2*0+1+0)) = _
    omega
  rw [headLen]
  change codecSize (ctEncAt D (t+1)) ≤ publicBits D (t+1) ∧
    codecSize (keyEnc D) ≤ (2^b+1)*publicBits D (t+1) at hs
  change 2*(4*(t+1)+3+publicBits D (t+1)+codecSize (keyEnc D)+t*2^b*b+2^b+codecSize (ctEncAt D (t+1)))+4 ≤
    2*(4*(t+1)+3+publicBits D (t+1)+(2^b+1)*publicBits D (t+1)+(t*2^b*b+2^b)+publicBits D (t+1))+4
  omega

noncomputable def parserClock (S : ℕ) (hS : 0 < S) (t : ℕ) : ℕ :=
  parseD.timeBoundT (Tape.Prog.inputBound 351 (decInputSize S hS t))

private theorem parser_bound (M : ℕ) : Tape.Prog.UBP parseD M (4096*(M+1)^2) (16*M) := by
  have a := EncW.ubp_unfr_mapped (uI 349) M
  have b := EncW.ubp_unfr_mapped (uI 123) (2*M)
  have c := EncW.ubp_unfr_mapped (uI 120) (2*(2*M))
  have d := EncW.ubp_unfr_mapped (uI 124) (2*(2*(2*M)))
  have e := Tape.Prog.ubp_prim0 (.clear (349 : Fin 352)) rfl (2*(2*(2*(2*M))))
  apply (a.seq (b.seq (c.seq (d.seq e)))).mono
  · unfold Tape.Prog.unfrT; nlinarith
  · omega

theorem parser_clock_upper (S : ℕ) (hS : 0 < S) : PolyCost (parserClock S hS) 22 := by
  apply ((PolyCost.const 4096).mul (((dec_input_upper S hS).add (PolyCost.const 1)).pow 2)).mono
  intro t
  exact (parser_bound (decInputSize S hS t) _ (fun i => by
    simp [Tape.Prog.inputBound,Function.update_apply]; split_ifs <;> omega)).1

/-- Maximum tape length carried from the framed harness input into the decryptor. -/
theorem parser_space_upper (S : ℕ) (hS : 0 < S) : PolyCost (fun t => supB
    (parseD.lenBoundT (Tape.Prog.inputBound 351 (decInputSize S hS t)))) 11 := by
  apply ((PolyCost.const 16).mul (dec_input_upper S hS)).mono
  intro t
  apply Finset.sup_le
  intro i _
  exact (parser_bound (decInputSize S hS t) _ (fun j => by
    simp [Tape.Prog.inputBound,Function.update_apply]; split_ifs <;> omega)).2 i

private def inputDegrees (i : Fin 352) := if i = 351 then 12 else 0

private theorem parserFirstRound :
    (Tape.Prog.FirstRound.analyzeAt 351 parseD inputDegrees).1 = 23 := by decide +kernel

theorem parser_clock_lower (S : ℕ) (hS : 0 < S) (t : ℕ) :
    (t+1)^22 ≤ parserClock S hS t := by
  let d := dimensions (address S) (t+1)
  have pk : (t+1)^11 ≤ codecSize (mpkEncAt d (t+1)) :=
    (public_lower (address S) (t+1)).trans_eq (public_size ..).symm
  have size : (t+1)^11 ≤ decInputSize S hS t := by
    unfold decInputSize inputLength
    dsimp only [d] at pk
    have := Nat.zero_le (2^address S)
    omega
  have fit (i : Fin 352) : Tape.Prog.FirstRound.value (t+1) (inputDegrees i) ≤
      Tape.Prog.inputBound 351 (decInputSize S hS t) i := by
    by_cases h : i = 351
    · subst i; exact size
    · simp [inputDegrees,h,Tape.Prog.FirstRound.value]
  have bound := (Tape.Prog.FirstRound.soundAt 351 (Nat.succ_pos t) parseD inputDegrees _ fit).1
  rw [parserFirstRound] at bound
  exact bound

theorem parser_cost_tight (S : ℕ) (hS : 0 < S) :
    TightCost (parserClock S hS) (.polynomial 22 (by decide)) := by
  apply TightCost.of_polynomial _ ((parser_clock_upper S hS).costLe (by decide)) 1
  apply Filter.Eventually.of_forall
  intro t
  have h := (Nat.pow_le_pow_left (Nat.le_succ t) 22).trans (parser_clock_lower S hS t)
  rw [one_mul]
  convert (show (t:ℝ)^22 ≤ ((parserClock S hS t : ℕ):ℝ) from by exact_mod_cast h) using 1
  norm_num

private theorem output_length (l : Fin 352 → ℕ) : outputBit.lenBoundT l 0 = 3 := by
  change max ((Tape.Prog.putW 0 (encodeTuple [[true]])).lenBoundT l 0)
    ((Tape.Prog.putW 0 (encodeTuple [[false]])).lenBoundT l 0) = 3
  rw [Tape.Prog.lenBoundT_putW,Tape.Prog.lenBoundT_putW,Function.update_self,Function.update_self]
  rfl

private theorem phases_clock {k} (p q r : Tape.Prog k) (i o : Fin k) (n : ℕ) :
    let l := Tape.Prog.inputBound i n
    let mid := p.lenBoundT l
    let out := q.lenBoundT mid
    ((p.seq (q.seq r)).toMachineT i o n).time = (2*n+2) +
      (p.timeBoundT l + (q.timeBoundT mid + r.timeBoundT out)) + (2*r.lenBoundT out o+2) := rfl

/-- Exact clock of the assembled deterministic decryption machine, including both transfers. -/
theorem machine_clock (S : ℕ) (hS : 0 < S) (t : ℕ) :
    let bound := decInputSize S hS t
    let l := parseD.lenBoundT (Tape.Prog.inputBound 351 bound)
    let body := decryptWords (dimensions (address S) (t+1)) (address S) t
    (machine S hS t).time = (2*bound+2) +
      (parserClock S hS t + (body.timeBoundT l + outputBit.timeBoundT (body.lenBoundT l))) + 8 := by
  intro bound l body
  unfold machine framedDec
  rw [phases_clock,output_length]
  rfl

theorem machine_clock_lower (S : ℕ) (hS : 0 < S) (t : ℕ) :
    (t+1)^22 ≤ (machine S hS t).time := by
  rw [machine_clock]
  have h := parser_clock_lower S hS t
  omega

end AdvancedEncryption.ExpLUT.LayerFamily.Address
