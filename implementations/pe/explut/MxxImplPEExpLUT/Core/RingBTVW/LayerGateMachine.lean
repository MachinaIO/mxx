import MxxImplPEExpLUT.Core.RingBTVW.LayerGateRun
import SigabaNeoStd.Machines.Prog.FramedKit

namespace AdvancedEncryption.RingBTVW.LayerProgram

open SigabaNeo SigabaNeo.Lattices SigabaNeo.Lattices.Algo SigabaNeo.Tape SigabaNeo.Tape.XProg
open SigabaNeo.Tape.ValVM Matrix Fresh PE.BranchingProgram

private def ports (d : Fin 256) : Fin 4 → Fin 256 := ![255,d,251,252]

private def parseFields : Tape.Prog 256 :=
  .seq (.map (ports tX0) Tape.Prog.unfrP) (.map (ports (tWd GS)) Tape.Prog.unfrP)

private theorem parse_wf : parseFields.WF :=
  ⟨Tape.Prog.WF.map (by decide) Tape.Prog.wf_unfrP,
   Tape.Prog.WF.map (by decide) Tape.Prog.wf_unfrP⟩

private theorem parse_law (m b : List Bool) :
    (XProg.prog parseFields).law (inputStore 255 (encodeTuple [m,b])) =
      PMF.pure (evaluatorInput m b) := by
  rw [law_prog,Tape.Prog.law_eq_run_of_coinFree _ (by rfl)]
  congr 1
  simp only [parseFields,Tape.Prog.run_seq]
  rw [FramedKit.run_map_unfrP (u := ports tX0) (by decide) _ m (Turing.MultiTapeTM.frame b ++ [])
    (by simp [inputStore,ports,Tape.Prog.encodeTuple_cons,Tape.Prog.encodeTuple_nil]) (by rfl)]
  rw [FramedKit.run_map_unfrP (u := ports (tWd GS)) (by decide) _ b [] (by rfl) (by rfl)]
  funext i
  by_cases h : i = 255 <;> by_cases j : i = tX0 <;> by_cases k : i = tWd GS <;>
    by_cases l : i = 251 <;> simp_all [ports,inputStore,evaluatorInput,Function.update_apply,tX0,tWd,GS]

private abbrev width {α : Type} {l : ℕ} (_ : Encode.FixedEnc α l) := l

/-- Compile a register-stream program with a clock for the complete framed input. -/
noncomputable def framedRegisterMachine {N K : ℕ} (S n : ℕ) (hk : 2^K < 2^(K+1)) (c : Conf N K (K+1))
    (program : XProg 256) (out : Fin 256) : Machine :=
  let stream := (3*(8+S*1020)*(S*1020))*n^2 + (72+21*(S*1020))*n + 37
  let input := (2*width (masterCodec n hk c)+1) + ((2*stream+1)+0)
  (.seq (.prog parseFields) program : XProg 256).toMachineT 255 out input

theorem RegisterExecution.word_length {S t} (exec : RegisterExecution S (t+1)) :
    exec.word.length = (3*(8+S*1020)*(S*1020))*(t+1)^2 + (72+21*(S*1020))*(t+1) + 37 := by
  rw [RegisterExecution.word,List.length_cons,← spW_rpSP,length_spW (bnd_rpSP exec.fits exec.code),
    length_rpSP,exec.length_pos (by omega)]
  unfold operandWidth
  ring

theorem framedRegisterMachine_law {S t N K : ℕ} (exec : RegisterExecution S (t+1))
    (hk : 2^K < 2^(K+1)) (c : Conf N K (K+1)) (msk) (program : XProg 256) (wf : program.WF)
    (out : Fin 256) :
    (framedRegisterMachine S (t+1) hk c program out).run
      (encodeTuple [(masterCodec (t+1) hk c).enc msk,exec.word]) =
      (program.law (evaluatorInput ((masterCodec (t+1) hk c).enc msk) exec.word)).map
        (fun s => s out) := by
  have hw : (XProg.seq (.prog parseFields) program).WF := ⟨parse_wf,wf⟩
  rw [framedRegisterMachine,run_toMachineT _ hw,law_seq,parse_law,PMF.pure_bind]
  simp only [Tape.Prog.encodeTuple_cons,Tape.Prog.encodeTuple_nil,List.length_append,
    Tape.Prog.length_frame,List.length_nil,RegisterExecution.word_length,Encode.FixedEnc.length,width]
  rfl

noncomputable def rowMachine {N K : ℕ} (S n : ℕ) (hk : 2^K < 2^(K+1)) (c : Conf N K (K+1)) : Machine :=
  framedRegisterMachine S n hk c (evaluateRows S n N K hk c.d) (tWd OUTW)

theorem rowMachine_law {S t N K : ℕ} (exec : RegisterExecution S (t+1))
    (hN : 0 < N) (hk : 2^K < 2^(K+1)) (c : Conf N K (K+1))
    (pk : MPK (paramsAt (N := N) (t+1) hk) (Fin c.d) (TrapCol (K+1)))
    (e : Matrix (Fin 1) (Fresh.Col (K+1)) (Rq N K)) (r : Rq N K) :
    let P := fhatSLP (N := N) hk exec.predicate.1 exec.predicate.2
    (rowMachine S (t+1) hk c).run (encodeTuple [((masterCodec (t+1) hk c).enc (pk,e,r)),exec.word]) =
      PMF.pure (bw (fun b => rowW N K (K+1) (slpPK (topBin N K (K+1) hk.le) pk.Bj P.1 (P.2 b)))) := by
  rw [rowMachine,framedRegisterMachine_law exec hk c _ _ (evaluateRows_wf ..)]
  exact evaluateRows_law exec hN hk c pk e r

end AdvancedEncryption.RingBTVW.LayerProgram
