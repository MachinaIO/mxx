import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerEnc
import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerKeySize
import MxxImplPEExpLUT.Core.ExpLUT.Prog.EncParserCost
import SigabaNeoStd.Machines.Prog.FirstRoundLower

namespace AdvancedEncryption.ExpLUT.LayerFamily
open SigabaNeo SigabaNeo.Tape PE.BranchingProgram Prog

def encryptionInputBits (S : ℕ) (hS : 0 < S) (t : ℕ) :=
  EncW.Layer.inputLength (dimensions (address S) (t+1)) t
    (PE.paramsWord (Growing.univ S hS (t+1)) (linearUseParams (t+1)))

theorem encryptionInputBits_eq (S : ℕ) (hS : 0 < S) (t : ℕ) :
    encryptionInputBits S hS t =
      2*publicBits (dimensions (address S) (t+1)) (t+1) + 24*(t+1) + 12 := by
  unfold encryptionInputBits EncW.Layer.inputLength
  rw [public_size]
  simp only [PE.paramsWord,Tape.Prog.encodeTuple_cons,Tape.Prog.encodeTuple_nil,
    List.length_append,Tape.Prog.length_frame,List.length_nil,List.length_replicate]
  change (2*(2*(t+1)+1+(2*(t+1)+1+(2*0+1+0)))+1) + _ + _ + _ = _
  omega

theorem encryptionInput_degree (S : ℕ) (hS : 0 < S) : PolyCost (encryptionInputBits S hS) 11 := by
  have shifted := (public_degree (address S)).succIndex
  have layers : PolyCost (fun t : ℕ => t+1) 1 := ⟨1, fun _ => by simp⟩
  exact ((((PolyCost.const 2).mul shifted).add ((PolyCost.const 24).mul layers)).add
    (PolyCost.const 12)).mono fun t => (encryptionInputBits_eq S hS t).le

def parserClock (S : ℕ) (hS : 0 < S) (t : ℕ) :=
  Tape.Prog.timeBoundT EncIO.parse (Tape.Prog.inputBound 0 (encryptionInputBits S hS t))

theorem parser_degree (S : ℕ) (hS : 0 < S) : PolyCost (parserClock S hS) 22 := by
  apply ((PolyCost.const 4096).mul (((encryptionInput_degree S hS).add (PolyCost.const 1)).pow 2)).mono
  intro t
  apply (EncW.parser_bounds _ _ ?_).1
  intro i
  simp only [Tape.Prog.inputBound, Function.update_apply]
  split_ifs <;> omega

private def inputCode (i : Fin 105) := if i = 0 then 12 else 0

private theorem parserCode :
    (Tape.Prog.FirstRound.analyzeAt 0 EncIO.parse inputCode).1 = 23 := by decide +kernel

theorem parser_clock_lower (S : ℕ) (hS : 0 < S) (t : ℕ) : (t+1)^22 ≤ parserClock S hS t := by
  have fit : ∀ i, Tape.Prog.FirstRound.value (t+1) (inputCode i) ≤
      Tape.Prog.inputBound (0 : Fin 105) (encryptionInputBits S hS t) i := by
    intro i
    by_cases e : i = 0
    · subst i
      simp only [inputCode, ite_true, Tape.Prog.inputBound, Function.update_self]
      change (t+1)^11 ≤ _
      rw [encryptionInputBits_eq]
      have := public_lower (address S) (t+1)
      omega
    · simp [inputCode, e, Tape.Prog.FirstRound.value]
  have h := (Tape.Prog.FirstRound.soundAt 0 (Nat.succ_pos t) EncIO.parse inputCode _ fit).1
  rw [parserCode] at h
  exact h

end AdvancedEncryption.ExpLUT.LayerFamily
