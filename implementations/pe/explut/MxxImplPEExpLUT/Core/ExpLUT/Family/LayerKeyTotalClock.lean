import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerKeyBoxClock
import MxxImplPEExpLUT.Core.RingBTVW.Prog.UBLoop

namespace AdvancedEncryption.ExpLUT.LayerFamily
open SigabaNeo SigabaNeo.Encode SigabaNeo.Tape SigabaNeo.Tape.MVM AdvancedEncryption.ExpLUT.Prog
open KeyMachine
private abbrev B := Fin 105 → ℕ
private abbrev out (p : Code) := (compile p).lenBoundT
private abbrev time (p : Code) := (compile p).timeBoundT
private abbrev fits (v : B) (m : ℕ) := ∀ i, v i ≤ m
private abbrev tailP : XProg 105 := .seq (.seq (compile packKeyC) (.prog MVM.IO.post)) frameKeyP

set_option maxRecDepth 15000
set_option maxHeartbeats 1000000

private theorem tail_bound (v : B) (M : ℕ) (fit : fits v M) :
    tailP.timeBoundT v ≤ (MVM.IO.post.tbC+4000)*(2*M+1)^2 ∧
    fits (tailP.lenBoundT v) (8*M+1) := by
  let m := 2*M
  let x := out (.cp 0 14) v
  let y := out packKeyC v
  let z := MVM.IO.post.lenBoundT y
  have cp := nongrowing_clock (.cp 0 14) 1 (by decide +kernel) (by decide +kernel) v fit
  have fx : fits x m := fun i => (cp.2 i).trans (by dsimp [m]; omega)
  have app := append_register_clock 0 19 x fx (by exact (Nat.add_le_add (cp.2 _) (cp.2 _)).trans_eq (two_mul M).symm)
  have post := (Tape.Prog.timeBoundT_le_timeBound MVM.IO.post y).trans
    (Tape.Prog.timeBound_le _ (by decide +kernel) _)
  have pd : MVM.IO.post.tbD = 1 := by decide +kernel
  have pCap : fits z m := Tape.Sym.lenBoundT_le_const _ (by decide +kernel) app.2.1
  have postTime : MVM.IO.post.timeBoundT y ≤ MVM.IO.post.tbC*(m+1) := by
    rw [pd,pow_one] at post
    exact post.trans (Nat.mul_le_mul_left _ (Nat.succ_le_succ (Tape.Prog.supB_le_of app.2.1)))
  let pre : Tape.Prog 105 := .seq (Tape.Prog.cp 1 0) (Tape.Prog.clr 0)
  have preB := ((Tape.Prog.ubp_prim0 (.copy (1 : Fin 105) 0) rfl m).seq
    (Tape.Prog.ubp_prim0 (.clear (0 : Fin 105)) rfl m)) z pCap
  have fr := AdvancedEncryption.RingBTVW.Prog.ub_frameApP (0 : Fin 105) 1 2 3 m (pre.lenBoundT z) preB.2
  have last := Tape.Prog.ubp_prim0 (.clear (1 : Fin 105)) rfl (4*m+1) _ fr.2
  have t := Nat.add_le_add (Nat.add_le_add (Nat.add_le_add cp.1 app.1) postTime)
    (Nat.add_le_add preB.1 (Nat.add_le_add fr.1 last.1))
  refine ⟨t.trans ?_,fun i => (last.2 i).trans_eq (by dsimp [m]; ring)⟩
  have size : x (tR 19) ≤ M := cp.2 _
  have cpc : (compile (.cp 0 14)).flat.tbC ≤ 100 := by decide +kernel
  simp only [pow_one,AdvancedEncryption.RingBTVW.Prog.appT,AdvancedEncryption.RingBTVW.Prog.forT,
    AdvancedEncryption.RingBTVW.Prog.loopT,AdvancedEncryption.RingBTVW.Prog.stepT,m]
  nlinarith only [Nat.mul_le_mul_right (M+1) cpc,
    Nat.mul_le_mul_right (2*(2*M)+5) (Nat.add_le_add_right (Nat.mul_le_mul_left 4 size) 6),
    Nat.zero_le (MVM.IO.post.tbC*M^2),Nat.zero_le (MVM.IO.post.tbC*M),Nat.zero_le (M^2)]

private noncomputable abbrev dims (S t : ℕ) := dimensions (address S) (t+1)
private noncomputable abbrev bits (S t : ℕ) := boxBits (address S) (t+1)
private noncomputable abbrev radius (S t : ℕ) := acceptRadius (address S) (t+1)
private noncomputable abbrev decoded (S : ℕ) (hS : 0 < S) (t : ℕ) :=
  out (candidateC (dims S t) (bits S t)) (keyCandidateInput S hS t)
private noncomputable abbrev digitOut (S : ℕ) (hS : 0 < S) (t : ℕ) :=
  out (keyDigitsC (dims S t) (t+1)) (decoded S hS t)

/-- The compiled public map, target and digit computation on the submitted candidate. -/
noncomputable def keyDigitClock (S : ℕ) (hS : 0 < S) (t : ℕ) :=
  time (keyDigitsC (dims S t) (t+1)) (decoded S hS t)

private theorem digit_out_upper (S : ℕ) (hS : 0 < S) :
    PolyCost (fun t => supB (digitOut S hS t)) 11 := by
  apply (digit_limit_upper (address S) _ (public_rows_work_upper S hS)).mono
  intro t
  let D := dims S t
  let v := decoded S hS t
  have unit := (correction_entry_templates D (t+1) (bits S t) (keyCandidateInput S hS t) []).1
  change out (.clr 18) (out (.cp 17 rDq) (out (keyDigitsC D (t+1)) v)) (tR rB1) = 1 at unit
  have keep (p : Code) (h : p.writes rB1 = false) (l : B) :
      out p l (tR rB1) = l (tR rB1) := XProg.lenBoundT_of_preserves _ _ (preserves_compile p _ h) l
  rw [keep (.clr 18) (by decide),keep (.cp 17 rDq) (by decide),
    keep _ (keyDigitsC_frame D _ _ (by tauto))] at unit
  have w : v 37 = D.N*D.K := (XProg.lenBoundT_of_preserves _ _ (compile_preserves_word _) _).trans
    (key_candidate_word S hS t)
  exact Tape.Prog.supB_le_of (key_digits_work_space D _ v _ (le_supB _) unit.le w.le)

private abbrev save := Code.seq (.cp 17 rDq) (.clr 18)
private noncomputable abbrev accepted (S : ℕ) (hS : 0 < S) (t : ℕ) :=
  out (acceptC (dims S t) (bits S t) (radius S t)) (keyAcceptanceInput S hS t)

private theorem clock_split (S : ℕ) (hS : 0 < S) (t : ℕ) :
    let D := dims S t
    let L := keyInputSize S hS t+1
    let l := keyCandidateInput S hS t
    let a := correctionEntry D (t+1) (bits S t) l
    let v := accepted S hS t
    keyBodyClock S hS t = (2*L+2) + (keyCandidatePrefixClock S hS t +
      time (candidateC D (bits S t)) l + keyDigitClock S hS t + time save (digitOut S hS t) +
      time (correctionAppendC D Enum.list) a + time (assembleC D) (out (correctionAppendC D Enum.list) a) +
      time (acceptC D (bits S t) (radius S t)) (keyAcceptanceInput S hS t) + tailP.timeBoundT v) +
      (2*tailP.lenBoundT v 0+2) := by
  intro D L l a v
  have seqX (p q : XProg 105) (x : B) : (p.seq q).lenBoundT x = q.lenBoundT (p.lenBoundT x) := rfl
  have compSeq (p q : Code) : compile (.seq p q) = XProg.seq (compile p) (compile q) := rfl
  have seqT (p q : Code) (x : B) : time (.seq p q) x = time p x + time q (out p x) := rfl
  change (2*L+2)+(framed D S t (bits S t) (radius S t)).timeBoundT (Tape.Prog.inputBound 0 L) +
    (2*(framed D S t (bits S t) (radius S t)).lenBoundT (Tape.Prog.inputBound 0 L) 0+2) = _
  simp only [framed,outputProgram,program,candidateTryC,tryKeyC,proposalKeyC,proposalC,correctionC,
    v,accepted,keyAcceptanceInput,a,correctionEntry,keyDigitClock,digitOut,decoded,save,tailP,
    compSeq,XProg.timeBoundT_seq,seqX,seqT,keyCandidatePrefixClock,Nat.add_assoc]
  rfl

attribute [local irreducible] keyBodyClock keyDigitClock MVM.compile XProg.timeBoundT XProg.lenBoundT
  PolyCost correctionAppendC assembleC correctionEntry keyAcceptanceInput acceptC keyCandidateInput

/-- Cost of the validated machine outside matrix evaluation and public digit computation. -/
theorem key_clock_outside_matrix_digits (S : ℕ) (hS : 0 < S) :
    PolyCost (fun t => (keyMachine S hS t).time - keyDigitClock S hS t - keyMatrixClock S hS t) 26 := by
  have sizes := digit_out_upper S hS
  have saveCost : PolyCost (fun t => time save (digitOut S hS t)) 11 := by
    apply ((PolyCost.const (compile save).flat.tbC).mul (sizes.add (PolyCost.const 1))).mono
    intro t
    simpa only [pow_one] using (nongrowing_clock save 1 (by decide +kernel) (by decide +kernel)
      (digitOut S hS t) (le_supB _)).1
  let k := PolyCost.const
  let M t := supB (accepted S hS t)
  have hm : PolyCost M 11 := (key_acceptance_clock_upper S hS).2
  have tail t := tail_bound (accepted S hS t) (M t) (le_supB _)
  have ht : PolyCost (fun t => tailP.timeBoundT (accepted S hS t)) 22 :=
    ((k (MVM.IO.post.tbC+4000)).mul ((((k 2).mul hm).add (k 1)).pow 2)).mono fun t => (tail t).1
  have endSize : PolyCost (fun t => tailP.lenBoundT (accepted S hS t) 0) 11 :=
    (((k 8).mul hm).add (k 1)).mono fun t => (tail t).2 0
  let hd := (((key_candidate_entry_without_matrix S hS).1.add (key_candidate_decoder_bounds S hS).1).add saveCost)
  let hc := ((hd.add (key_correction_clock_upper S hS).1).add (key_assembly_clock_upper S hS).1).add
    (key_acceptance_clock_upper S hS).1
  let load := ((k 2).mul ((key_input_degree S hS).add (k 1))).add (k 2)
  let endTime := ((k 2).mul endSize).add (k 2)
  apply ((((load.add (hc.add ht)).add endTime).add (validation_clock_upper S hS))).mono
  intro t
  have h := clock_split S hS t
  let d := dims S t
  let l := keyCandidateInput S hS t
  let a := correctionEntry d (t+1) (bits S t) l
  let v := accepted S hS t
  dsimp only at h
  change (keyMachine S hS t).time - keyDigitClock S hS t - keyMatrixClock S hS t ≤
    ((2*(keyInputSize S hS t+1)+2 + ((keyCandidatePrefixClock S hS t - keyMatrixClock S hS t) + time (candidateC d (bits S t)) l +
       time save (digitOut S hS t) + time (correctionAppendC d Enum.list) a +
       time (assembleC d) (out (correctionAppendC d Enum.list) a) +
       time (acceptC d (bits S t) (radius S t)) (keyAcceptanceInput S hS t) + tailP.timeBoundT v)) +
       (2*tailP.lenBoundT v 0+2)) + ((keyMachine S hS t).time - keyBodyClock S hS t)
  dsimp only [a,d,l,v]
  omega

theorem key_clock_remainder_upper (S : ℕ) (hS : 0 < S) :
    PolyCost (fun t => (keyMachine S hS t).time - keyDigitClock S hS t) 26 := by
  have matrix : PolyCost (keyMatrixClock S hS) 26 := key_matrix_evaluation_degree S hS
  apply (matrix.add (key_clock_outside_matrix_digits S hS)).mono
  intro t
  omega

/-- A certificate for the remaining VM subprogram now gives a bound on the
whole machine clock, including framing, the loader and input validation. -/
theorem key_clock_of_digits (S : ℕ) (hS : 0 < S) (d : ℕ) (digits : PolyCost (keyDigitClock S hS) d) :
    PolyCost (fun t => (keyMachine S hS t).time) (max d 26) :=
  (digits.add (key_clock_remainder_upper S hS)).mono fun t => by omega

end AdvancedEncryption.ExpLUT.LayerFamily
