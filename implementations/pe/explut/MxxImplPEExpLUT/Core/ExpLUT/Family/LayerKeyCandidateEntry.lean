import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerKeyTableArithmetic
import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerKeyCoinCost
import MxxImplPEExpLUT.Core.RingBTVW.Prog.SetupTime

namespace AdvancedEncryption.ExpLUT.LayerFamily
open SigabaNeo SigabaNeo.Tape SigabaNeo.Tape.MVM AdvancedEncryption.ExpLUT.Prog
open AdvancedEncryption.RingBTVW.Prog

set_option maxHeartbeats 2000000
set_option maxRecDepth 10000

private noncomputable abbrev dim (S t : ℕ) := dimensions (address S) (t+1)
private abbrev Out (p : Code) := (compile p).lenBoundT
private abbrev T (p : Code) := (compile p).timeBoundT
private noncomputable abbrev entered (S : ℕ) (hS : 0 < S) (t : ℕ) :=
  (KeyMachine.enterP (dim S t)).lenBoundT (keyParserOutput S hS t)
private noncomputable abbrev prepared (S : ℕ) (hS : 0 < S) (t : ℕ) :=
  Out (KeyMachine.prepare (dim S t) S t) (entered S hS t)
private abbrev copies := Code.seq (.cp 8 rA) (.cp 14 17)
private abbrev coinCount (S t : ℕ) := keyCoinCount (address S) (t+1)

theorem key_sample_bounds (n M : ℕ) (l : Fin 105 → ℕ) (fit : ∀ i, l i ≤ M) :
    (KeyMachine.sampleP n).timeBoundT l ≤ 100*(n+1)*(M+n+2) ∧
    (∀ i, (KeyMachine.sampleP n).lenBoundT l i ≤ M+n+1) := by
  let e := KeyMachine.coinFrame
  let v := (Tape.Prog.clr (tR rCoin)).lenBoundT l
  let S := M+n+1
  let prog := coinsF n
  have hv i : v i ≤ M := Tape.Sym.lenBoundT_le_const _ (show (Tape.Prog.clr (tR rCoin)).NoGrow from rfl) fit i
  have hs : max 1 n ≤ S := by dsimp [S]; omega
  have localFit : v ∘ e ≤ XProg.shp 0 M S := by
    intro j
    change v (e j) ≤ if j = 0 then M else S
    split <;> first | exact hv _ | exact (hv _).trans (by dsimp [S]; omega)
  have cert := atb_coinsF n M S hs
  have clock : prog.timeBoundT (v ∘ e) ≤ tCoins n M S :=
    (XProg.timeBoundT_mono _ localFit).trans cert.1
  have out := (XProg.lenBoundT_mono prog localFit).trans cert.2
  have first : (Tape.Prog.clr (tR rCoin)).timeBoundT l ≤ 2*M+3 := by
    change 2*(supB l+0)+3 ≤ _
    have := Tape.Prog.supB_le_of fit; omega
  refine ⟨(Nat.add_le_add first clock).trans ?_,?_⟩
  · simp only [tCoins,XProg.countT,tCoin,S]
    nlinarith only [Nat.zero_le (M*n),Nat.zero_le (n^2)]
  · intro j
    change embedF e v (prog.lenBoundT (v ∘ e)) j ≤ S
    rcases embedF_cases e v _ j with ⟨_,h⟩ | ⟨i,_,h⟩
    · exact h.le.trans ((hv _).trans (by dsimp [S]; omega))
    · apply h.le.trans ((out i).trans ?_)
      unfold XProg.shp
      split <;> dsimp [S] <;> omega

private theorem copy_bounds (l : Fin 105 → ℕ) (M : ℕ) (fit : ∀ i, l i ≤ M) :
    T copies l ≤ (compile copies).flat.tbC*(M+1) ∧ ∀ i, Out copies l i ≤ M := by
  let q := (compile copies).flat
  have ng : q.NoGrow := by decide +kernel
  have h := (XProg.timeBoundT_le_flat _ _).trans ((Tape.Prog.timeBoundT_le_timeBound q l).trans (Tape.Prog.timeBound_le q ng _))
  have deg : q.tbD = 1 := by decide +kernel
  rw [deg,pow_one] at h
  refine ⟨h.trans (Nat.mul_le_mul_left _ (Nat.succ_le_succ (Tape.Prog.supB_le_of fit))),?_⟩
  rw [show Out copies l = q.lenBoundT l from (XProg.lenBoundT_flat ..).symm]
  exact Tape.Sym.lenBoundT_le_const q ng fit

/-- Tape bounds at the submitted candidate decoder, after sampling all proposal bits. -/
noncomputable def keyCandidateInput (S : ℕ) (hS : 0 < S) (t : ℕ) :=
  (KeyMachine.sampleP (coinCount S t)).lenBoundT (prepared S hS t)

/-- Clock actually charged up to candidate decoding, including parser, matrix
evaluation, register copies and the complete fair-coin sampler. -/
noncomputable def keyCandidatePrefixClock (S : ℕ) (hS : 0 < S) (t : ℕ) :=
  keyParserClock S hS t + (KeyMachine.enterP (dim S t)).timeBoundT (keyParserOutput S hS t) +
    T (KeyMachine.prepare (dim S t) S t) (entered S hS t) +
    (KeyMachine.sampleP (coinCount S t)).timeBoundT (prepared S hS t)

private theorem seq_out (p q : Code) (l) : Out (.seq p q) l = Out q (Out p l) := rfl
private theorem seq_time (p q : Code) (l) : T (.seq p q) l = T p l + T q (Out p l) := rfl

private theorem output_chain (a b c d e : Code) (l : Fin 105 → ℕ) :
    Out (.seq a (.seq b (.seq c (.seq d e)))) l = Out e (Out d (Out c (Out b (Out a l)))) := rfl

private theorem public_output (S : ℕ) (hS : 0 < S) (t : ℕ) :
    Out (keyPublicCode (dim S t) S t) (entered S hS t) = Out evalC (keyEvalInput S hS t) :=
  output_chain (keyInputAt (dim S t) (t+1)) (evalInitC (dim S t) (address S) t)
    (evalFieldsC (dim S t) (t+1)) evalScratchC evalC (entered S hS t)

private theorem prepared_output (S : ℕ) (hS : 0 < S) (t : ℕ) :
    prepared S hS t = Out copies (Out evalC (keyEvalInput S hS t)) := by
  exact (seq_out (keyPublicCode (dim S t) S t) copies (entered S hS t)).trans
    (congrArg (Out copies) (public_output S hS t))

theorem key_candidate_dimension (S : ℕ) (hS : 0 < S) (t : ℕ) (i : Fin 105)
    (lo : 35 ≤ i.val) (hi : i.val ≤ 38) :
    keyCandidateInput S hS t i = (MVM.enc (dim S t).N (dim S t).K (fun _ => []) i).length := by
  have other : ∀ (a : Fin 105), 35 ≤ a.val → a.val ≤ 38 →
      a ≠ tR rCoin ∧ ∀ j, KeyMachine.coinFrame j ≠ a := by decide +kernel
  have h := other i lo hi
  have keeps (n : ℕ) : (KeyMachine.sampleP n).Preserves i :=
    ⟨by change i ∉ [tR rCoin]; exact fun e => h.1 (List.mem_singleton.mp e),fun j e => False.elim (h.2 j e)⟩
  have fixed (p : Code) (l : Fin 105 → ℕ) : Out p l i = l i :=
    XProg.lenBoundT_of_preserves _ _ (compile_preserves_template lo hi p) l
  unfold keyCandidateInput
  rw [XProg.lenBoundT_of_preserves _ _ (keeps _),prepared_output,fixed,fixed]
  exact key_eval_dimension S hS t i lo hi

theorem key_candidate_workspace (S : ℕ) (hS : 0 < S) (t : ℕ) :
    keyCandidateInput S hS t tX0 ≤ 0 := by
  have outside : ∀ j, KeyMachine.coinFrame j ≠ tX0 := by decide +kernel
  have keeps (n : ℕ) : (KeyMachine.sampleP n).Preserves tX0 :=
    ⟨by change tX0 ∉ [tR rCoin]; decide, fun j e => False.elim (outside j e)⟩
  unfold keyCandidateInput
  rw [XProg.lenBoundT_of_preserves _ _ (keeps _)]
  exact (compile_workspace_le (KeyMachine.prepare (dim S t) S t) _).trans (key_entry_workspace _ _)

/-- The proposal sampler leaves the physical ring-word template at its original width. -/
theorem key_candidate_word (S : ℕ) (hS : 0 < S) (t : ℕ) :
    keyCandidateInput S hS t 37 = (dim S t).N * (dim S t).K := by
  have outside : ∀ j, KeyMachine.coinFrame j ≠ 37 := by decide +kernel
  have keeps (n : ℕ) : (KeyMachine.sampleP n).Preserves 37 :=
    ⟨by change (37 : Fin 105) ∉ _; decide, fun j h => False.elim (outside j h)⟩
  have word (p : Code) (l : Fin 105 → ℕ) : Out p l 37 = l 37 :=
    XProg.lenBoundT_of_preserves _ _ (compile_preserves_word p) l
  unfold keyCandidateInput
  rw [XProg.lenBoundT_of_preserves _ _ (keeps _), prepared_output, word copies, word evalC]
  exact key_eval_word S hS t

private theorem prefix_sum (S : ℕ) (hS : 0 < S) (t : ℕ) :
    keyCandidatePrefixClock S hS t =
      keyEvalPrefixClock S hS t + T evalC (keyEvalInput S hS t) +
        T copies (Out evalC (keyEvalInput S hS t)) +
        (KeyMachine.sampleP (coinCount S t)).timeBoundT (prepared S hS t) := by
  apply congrArg (· + (KeyMachine.sampleP (coinCount S t)).timeBoundT (prepared S hS t))
  let l := entered S hS t
  let q := keyPublicCode (dim S t) S t
  let k := keyParserClock S hS t + (KeyMachine.enterP (dim S t)).timeBoundT (keyParserOutput S hS t)
  calc k + T (KeyMachine.prepare (dim S t) S t) l =
      k + (T q l + T copies (Out q l)) := congrArg (k+·) (seq_time q copies l)
    _ = k + T q l + T copies (Out q l) := (Nat.add_assoc ..).symm
    _ = _ := congrArg₂ Nat.add (key_public_clock_eq S hS t)
      (congrArg (T copies) (public_output S hS t))

attribute [local irreducible] keyEvalInput keyPublicCode evalC KeyMachine.enterP keyParserOutput
  MVM.compile XProg.lenBoundT XProg.timeBoundT

/-- Matrix evaluation on the actual parsed key-generation input. -/
noncomputable def keyMatrixClock (S : ℕ) (hS : 0 < S) (t : ℕ) := T evalC (keyEvalInput S hS t)

theorem key_candidate_entry_without_matrix (S : ℕ) (hS : 0 < S) :
    PolyCost (fun t => keyCandidatePrefixClock S hS t - keyMatrixClock S hS t) 22 ∧ PolyCost (fun t => supB (keyCandidateInput S hS t)) 11 := by
  let y t := Out evalC (keyEvalInput S hS t)
  let M t := supB (y t)
  obtain ⟨_,space⟩ := key_evaluator_bounds S hS
  have fit t i : prepared S hS t i ≤ M t := by
    rw [prepared_output]
    exact (copy_bounds _ _ (le_supB (y t))).2 i
  have coin := (keyCoinCount_upper (address S)).succIndex
  have tx := (PolyCost.const (compile copies).flat.tbC).mul (space.add (PolyCost.const 1))
  have copyTime : PolyCost (fun t => T copies (y t)) 11 := tx.mono fun t => (copy_bounds _ _ (le_supB (y t))).1
  have sampleTime : PolyCost (fun t => (KeyMachine.sampleP (coinCount S t)).timeBoundT (prepared S hS t)) 19 :=
    (((PolyCost.const 100).mul (coin.add (PolyCost.const 1))).mul ((space.add coin).add (PolyCost.const 2))).mono
      fun t => (key_sample_bounds _ _ _ (fit t)).1
  have parse := (key_eval_prefix_bounds S hS).1
  refine ⟨((parse.add copyTime).add sampleTime).mono (fun t => ?_),
    ((space.add coin).add (PolyCost.const 1)).mono fun t => Tape.Prog.supB_le_of (key_sample_bounds _ _ _ (fit t)).2⟩
  rw [prefix_sum, keyMatrixClock]
  dsimp only [y]
  omega

theorem key_candidate_entry (S : ℕ) (hS : 0 < S) :
    PolyCost (keyCandidatePrefixClock S hS) 26 ∧ PolyCost (fun t => supB (keyCandidateInput S hS t)) 11 := by
  obtain ⟨rest, space⟩ := key_candidate_entry_without_matrix S hS
  have matrix : PolyCost (keyMatrixClock S hS) 26 := key_matrix_evaluation_degree S hS
  refine ⟨(matrix.add rest).mono fun t => ?_, space⟩
  omega

/-- Clock, tape capacity and initialized loop counters at entry to the two candidate
decoding loops. The counters use the proposal geometry of the submitted machine. -/
theorem key_decoder_init_bounds (S : ℕ) (hS : 0 < S) :
    let d t := dimensions (address S) (t+1)
    let bits t := boxBits (address S) (t+1)
    let p t := candidateInitC (d t) (bits t)
    let l := keyCandidateInput S hS
    PolyCost (fun t => T (p t) (l t)) 15 ∧
      PolyCost (fun t => supB (Out (p t) (l t))) 11 ∧
      ∀ t, let v := Out (p t) (l t)
        v (tR rDqn) ≤ nPI (d t) ∧ v (tR rTN) ≤ (d t).N ∧
        v (tR rTBk) ≤ bits t ∧ v (tR rTKmB) ≤ (d t).K - bits t ∧
        v 37 = (d t).N * (d t).K := by
  intro d bits p l
  let b := address S
  let z := (compile keyInitBits).flat.pcount
  let L t := candidateTemplateLimit (d t) (bits t)
  let M t := supB (l t)+z+L t
  have hu : PolyCost (unitSize b) 1 := ⟨b+16,fun n => by simp [unitSize]⟩
  have hK : PolyCost (fun t => (d t).K) 2 := ((PolyCost.const 1024).mul (hu.pow 2)).succIndex
  have hN0 : PolyCost (fun n => (dimensions b n).N) 2 := ⟨_,ring_size_upper b⟩
  have hN : PolyCost (fun t => (d t).N) 2 := hN0.succIndex
  have hB : PolyCost bits 2 := ((PolyCost.const 256).mul (hu.pow 2)).succIndex
  have hL : PolyCost L 4 := ((((hB.add hK).add hN).add (hN.mul hK)).add (key_coordinate_upper b).succIndex)
  have hM : PolyCost M 11 := (((key_candidate_entry S hS).2.add (PolyCost.const z)).add hL)
  have clock := ((PolyCost.const z).add (((PolyCost.const 6).mul (((PolyCost.const 24).mul hL).add
    (PolyCost.const 2))).add (PolyCost.const 1))).mul (((PolyCost.const 2).mul hM).add (PolyCost.const 5))
  have cert t := key_candidate_templates (d t) (bits t) (l t)
  refine ⟨clock.mono (fun t => (cert t).1),hM.mono (fun t => Tape.Prog.supB_le_of (cert t).2.1),?_⟩
  intro t
  have counter := (cert t).2.2
  exact ⟨counter _ _ (by simp [candidateInitOps]),counter _ _ (by simp [candidateInitOps]),
    counter _ _ (by simp [candidateInitOps]),counter _ _ (by simp [candidateInitOps]),
    (XProg.lenBoundT_of_preserves _ _ (compile_preserves_word (p t)) (l t)).trans (key_candidate_word S hS t)⟩

/-- Exact remaining clock inside the submitted core. -/
theorem key_candidate_clock_split (S : ℕ) (hS : 0 < S) (t : ℕ) :
    let D := dim S t
    let B := boxBits (address S) (t+1)
    let r := acceptRadius (address S) (t+1)
    keyParserClock S hS t + (KeyMachine.enterP D).timeBoundT (keyParserOutput S hS t) +
        (KeyMachine.program D S t B r).timeBoundT (entered S hS t) =
      keyCandidatePrefixClock S hS t + T (candidateTryC D (t+1) B r) (keyCandidateInput S hS t) := by
  intros
  simp only [keyCandidatePrefixClock,KeyMachine.program,XProg.timeBoundT,Nat.add_assoc]
  rfl

end AdvancedEncryption.ExpLUT.LayerFamily
