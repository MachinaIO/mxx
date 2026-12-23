import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerKeyGen
import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerKeySize
import MxxImplPEExpLUT.Core.ExpLUT.Prog.EncParserCost
import SigabaNeoStd.Machines.Prog.FirstRoundLower

namespace AdvancedEncryption.ExpLUT.LayerFamily

open SigabaNeo SigabaNeo.Encode SigabaNeo.Tape Prog PE.BranchingProgram

private noncomputable def inputSize (S : ℕ) (hS : 0 < S) (t : ℕ) :=
  keyInputLength (dimensions (address S) (t+1)) S t
    (PE.paramsWord (Growing.univ S hS (t+1)) (linearUseParams (t+1)))

noncomputable abbrev keyInputSize := inputSize

private theorem master_size (D : Dims) (n : ℕ) :
    codecSize (mskEncAt D n) = publicBits D n + D.mb*(D.K*(D.N*D.K)) := by
  rw [← public_size]
  change EncW.fixedSize (mpkEncAt D n) + (Enum.list (α := Fin D.mb)).length * ((Enum.list (α := Fin D.K)).length * _) = _
  simp only [len_fin]

theorem key_input_degree (S : ℕ) (hS : 0 < S) : PolyCost (inputSize S hS) 11 := by
  let b := address S
  have hu : PolyCost (unitSize b) 1 := ⟨b+16,fun n => by simp [unitSize]⟩
  have hN : PolyCost (fun n => (dimensions b n).N) 2 := ⟨_,ring_size_upper b⟩
  have hK : PolyCost (fun n => (dimensions b n).K) 2 := (PolyCost.const 1024).mul (hu.pow 2)
  have hm : PolyCost (fun n => (dimensions b n).mb) 4 :=
    ((PolyCost.const 3).mul (hN.mul hK)).add ((PolyCost.const 408).mul hu)
  have master := ((public_degree b).add (hm.mul (hK.mul (hN.mul hK)))).succIndex
  have tab := ((PolyCost.index.mul (PolyCost.const (2^b))).mul (PolyCost.const b)).add (PolyCost.const (2^b))
  have header := ((PolyCost.const 4).mul (PolyCost.index.add (PolyCost.const 1))).add (PolyCost.const 3)
  apply (((PolyCost.const 2).mul ((header.add master).add tab)).add (PolyCost.const 3)).mono
  intro t
  simp only [inputSize,keyInputLength,master_size,PE.paramsWord,Tape.Prog.encodeTuple_cons,Tape.Prog.encodeTuple_nil,
    List.length_append,Tape.Prog.length_frame,List.length_nil,List.length_replicate]
  change 2*((2*(t+1)+1+(2*(t+1)+1+(2*0+1+0)))+_+_) + 3 ≤ _
  dsimp only [b,id]
  omega

/-- The sampler and its original three-field parser on the exact tape capacity that
the bounded loader supplies to the successful validation branch. -/
noncomputable def keyBodyClock (S : ℕ) (hS : 0 < S) (t : ℕ) :=
  let b := address S
  let n := t+1
  ((KeyMachine.framed (dimensions b n) S t (boxBits b n) (acceptRadius b n)).toMachineT
    0 0 (inputSize S hS t+1)).time

/-- Predicate validation contributes at most degree 22 to each KeyGen clock. -/
theorem validation_clock_upper (S : ℕ) (hS : 0 < S) :
    PolyCost (fun t => (keyMachine S hS t).time - keyBodyClock S hS t) 22 := by
  let count t := (TableFormat.checkTables hS t).pcount
  have table : PolyCost count 1 := by
    apply ((PolyCost.index.add (PolyCost.const 1)).mul (PolyCost.const (count 1))).mono
    intro t
    simp only [count,TableFormat.check_count hS t,TableFormat.check_count hS 1,one_mul]
    change t*_+_ ≤ (t+1)*(_+_)
    nlinarith
  have hL := key_input_degree S hS
  have size := (((hL.add (PolyCost.const 1)).add hL).add table).add (PolyCost.const 10)
  apply ((PolyCost.const 9000).mul (size.pow 2)).mono
  intro t
  have h := TableFormat.checked_clock_upper hS t (inputSize S hS t)
    (KeyMachine.framed (dimensions (address S) (t+1)) S t (boxBits (address S) (t+1))
      (acceptRadius (address S) (t+1)))
  exact Nat.sub_le_of_le_add (by simpa only [Nat.add_comm (keyBodyClock S hS t) _] using
    (show (keyMachine S hS t).time ≤ keyBodyClock S hS t + _ from h))

/-- Startup cost of the three-field parser on the actual KeyGen input bound. -/
noncomputable def keyParserClock (S : ℕ) (hS : 0 < S) (t : ℕ) :=
  KeyMachine.parse.timeBoundT (Tape.Prog.inputBound 0 (inputSize S hS t+1))

private theorem parser_bound (M : ℕ) : Tape.Prog.UBP KeyMachine.parse M (4096*(M+1)^2) (8*M) := by
  let L := 2*(2*(2*M))
  have copies := (Tape.Prog.ubp_prim0 (.copy (0 : Fin 105) 1) rfl L).seq
    ((Tape.Prog.ubp_prim0 (.copy (1 : Fin 105) 5) rfl L).seq
      ((Tape.Prog.ubp_prim0 (.clear (4 : Fin 105)) rfl L).seq (Tape.Prog.ubp_prim0 (.clear (5 : Fin 105)) rfl L)))
  have parses := (EncW.ubp_unfr_mapped (EncIO.parseMap 4) M).seq
    ((EncW.ubp_unfr_mapped (EncIO.parseMap 1) (2*M)).seq
      ((EncW.ubp_unfr_mapped (EncIO.parseMap 5) (2*(2*M))).seq copies))
  apply parses.mono
  · unfold Tape.Prog.unfrT; dsimp only [L]; nlinarith
  · dsimp only [L]; omega

theorem key_parser_upper (S : ℕ) (hS : 0 < S) : PolyCost (keyParserClock S hS) 22 := by
  apply ((PolyCost.const 4096).mul ((((key_input_degree S hS).add (PolyCost.const 1)).add (PolyCost.const 1)).pow 2)).mono
  intro t
  exact (parser_bound (inputSize S hS t+1) _ (fun i => by
    simp [Tape.Prog.inputBound,Function.update_apply]; split_ifs <;> omega)).1

noncomputable def keyParserOutput (S : ℕ) (hS : 0 < S) (t : ℕ) :=
  KeyMachine.parse.lenBoundT (Tape.Prog.inputBound 0 (inputSize S hS t+1))

theorem key_parser_space (S : ℕ) (hS : 0 < S) :
    PolyCost (fun t => supB (keyParserOutput S hS t)) 11 := by
  apply ((PolyCost.const 8).mul ((key_input_degree S hS).add (PolyCost.const 1))).mono
  intro t
  exact Finset.sup_le fun i _ => (parser_bound (inputSize S hS t+1) _ (fun j => by
    simp [Tape.Prog.inputBound,Function.update_apply]; split_ifs <;> omega)).2 i

private def keyInputDegree (i : Fin 105) := if i = 0 then 12 else 0

private theorem input_analysis :
    (Tape.Prog.FirstRound.analyzeAt 0 KeyMachine.parse keyInputDegree).1 = 23 := by decide +kernel

private theorem input_size_lower (S : ℕ) (hS : 0 < S) (t : ℕ) :
    (t+1)^11 ≤ inputSize S hS t := by
  let n := t+1
  let D := dimensions (address S) n
  let pw := PE.paramsWord (PE.BranchingProgram.Growing.univ S hS n) (PE.BranchingProgram.linearUseParams n)
  let L := keyInputLength D S t pw
  have hm : publicBits D n ≤ codecSize (mskEncAt D n) := by
    rw [← public_size]
    exact Nat.le_add_right ..
  change n^11 ≤ L
  have hl : n^11 ≤ L := by
    have := (public_lower (address S) n).trans hm
    dsimp only [L,keyInputLength,n] at *
    have hz := Nat.zero_le (2^address S)
    omega
  exact hl

/-- States added to the compiled KeyGen body by validation and its bounded input loader. -/
noncomputable def validationStates (S : ℕ) (hS : 0 < S) (t : ℕ) :=
  let b := address S
  let n := t+1
  (keyMachine S hS t).states -
    (KeyMachine.framed (dimensions b n) S t (boxBits b n) (acceptRadius b n)).size

theorem validation_states_tight (S : ℕ) (hS : 0 < S) :
    TightCost (validationStates S hS) (.polynomial 11 (by decide)) := by
  obtain ⟨a,b,states⟩ := TableFormat.checked_states hS
  have formula (t : ℕ) : validationStates S hS t = 36*inputSize S hS t + a*t + b := by
    unfold validationStates keyMachine
    rw [states]
    dsimp only [inputSize]; omega
  have upper : PolyCost (validationStates S hS) 11 := by
    apply ((((PolyCost.const 36).mul (key_input_degree S hS)).add
      ((PolyCost.const a).mul PolyCost.index)).add (PolyCost.const b)).mono
    exact fun t => (formula t).le
  apply TightCost.of_polynomial _ (upper.costLe (by decide)) 1
  apply Filter.Eventually.of_forall
  intro t
  have small := (Nat.pow_le_pow_left (Nat.le_succ t) 11).trans (input_size_lower S hS t)
  have h : t^11 ≤ validationStates S hS t := by rw [formula]; omega
  rw [one_mul]
  convert (show (t:ℝ)^11 ≤ ((validationStates S hS t : ℕ):ℝ) from by exact_mod_cast h) using 1
  norm_num

/-- The parser scans the complete framed master input. The indexed public matrices alone
provide a degree-11 input length and a degree-22 lower bound on the actual KeyGen clock. -/
private theorem parser_word_lower (S : ℕ) (hS : 0 < S) (t : ℕ) :
    (t+1)^22 ≤ KeyMachine.parse.timeBoundT (Tape.Prog.inputBound 0 (inputSize S hS t)) := by
  let n := t+1
  let L := inputSize S hS t
  have hl : n^11 ≤ L := input_size_lower S hS t
  have fit (i : Fin 105) : Tape.Prog.FirstRound.value n (keyInputDegree i) ≤ Tape.Prog.inputBound 0 L i := by
    by_cases h : i = 0
    · subst i; exact hl
    · simp [keyInputDegree,h,Tape.Prog.FirstRound.value]
  have clock := (Tape.Prog.FirstRound.soundAt 0 (Nat.succ_pos t) KeyMachine.parse keyInputDegree _ fit).1
  rw [input_analysis] at clock
  exact clock

private theorem parser_lower (S : ℕ) (hS : 0 < S) (t : ℕ) :
    (t+1)^22 ≤ keyParserClock S hS t := by
  apply (parser_word_lower S hS t).trans
  apply KeyMachine.parse.timeBoundT_mono
  intro i
  by_cases h : i = 0 <;> simp [Tape.Prog.inputBound,h]

theorem key_parser_tight (S : ℕ) (hS : 0 < S) :
    TightCost (keyParserClock S hS) (.polynomial 22 (by decide)) := by
  apply TightCost.of_polynomial _ ((key_parser_upper S hS).costLe (by decide)) 1
  apply Filter.Eventually.of_forall
  intro t
  have h := (Nat.pow_le_pow_left (Nat.le_succ t) 22).trans (parser_lower S hS t)
  rw [one_mul]
  convert (show (t:ℝ)^22 ≤ ((keyParserClock S hS t : ℕ):ℝ) from by exact_mod_cast h) using 1
  norm_num

theorem key_clock_lower (S : ℕ) (hS : 0 < S) (t : ℕ) :
    (t+1)^22 ≤ (keyMachine S hS t).time := by
  apply (parser_word_lower S hS t).trans
  apply le_trans _ (key_clock_contains S hS t)
  exact Nat.le_add_right ..

end AdvancedEncryption.ExpLUT.LayerFamily
