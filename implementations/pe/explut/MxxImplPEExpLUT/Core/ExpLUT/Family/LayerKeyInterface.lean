import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerKeyMachine
import MxxImplPEExpLUT.Core.ExpLUT.Prog.EncFront
import SigabaNeoStd.Machines.Prog.FrameOut
import SigabaNeoStd.Lattices.ProgAlgo.Mersenne.VMIO

namespace AdvancedEncryption.ExpLUT.LayerFamily.KeyMachine
open AdvancedEncryption.ExpLUT.Prog AdvancedEncryption.PE.BranchingProgram
open SigabaNeo SigabaNeo.Encode SigabaNeo.Lattices SigabaNeo.Lattices.Algo
  SigabaNeo.Tape SigabaNeo.Tape.Prog SigabaNeo.Tape.XProg SigabaNeo.Tape.MVM
  Cslib Cslib.Probability Cslib.BitString

theorem keyDigitsC_public (D : Dims) (layers : ℕ) : (keyDigitsC D layers).writes 14 = false := by
  simp only [keyDigitsC, Code.writes, publicRowsC_frame D 14 (by simp),
    targetC_frame D layers 14 (by decide) (by decide) (by decide) (by decide),
    natC_writes rQc rB1 _ 14 (by decide), natC_writes rQk rB1 _ 14 (by decide),
    decRowsC, decRowBodyC, decRowLoadC, decomposeC, digQC, digQBody]
  decide

theorem correctionCoordC_public (D : Dims)
    (q : PIdx (Wb D) (Jh D) (setting D).τ (setting D).E.W) :
    (correctionCoordC D q).writes 14 = false := by
  rcases q with ⟨i, row⟩ | q
  · simp only [correctionCoordC, correctionInlC, Code.writes,
      correctionLoadC_frame D i row 14 (by decide),
      natC_writes rQc rB1 _ 14 (by decide), natC_writes rQk rB1 _ 14 (by decide),
      autDotC, autQC, autQBody, ipC, ipBody]
    decide
  · apply loadFamilyC_frame <;> decide

theorem correctionC_public (D : Dims) : (correctionC D).writes 14 = false := by
  have h : ∀ qs, (correctionAppendC D qs).writes 14 = false := by
    intro qs
    induction qs with
    | nil => rfl
    | cons q qs ih => simp [correctionAppendC, Code.writes, correctionCoordC_public, ih]
  change (false || (correctionAppendC D Enum.list).writes 14) = false
  exact h Enum.list

theorem acceptC_public (D : Dims) (B r : ℕ) : (acceptC D B r).writes 14 = false := by
  simp only [acceptC, acceptInitC, Code.writes, radiusC_frame D.N D.K r 14 (by decide),
    natC_writes rTBk rB1 _ 14 (by decide), natC_writes rTKB rB1 _ 14 (by decide),
    natC_writes rQc rB1 _ 14 (by decide), natC_writes 19 rB1 _ 14 (by decide)]
  decide

theorem tryKeyC_public (D : Dims) (layers : ℕ) (B r : ℕ) : (tryKeyC D layers B r).writes 14 = false := by
  simp [tryKeyC, proposalKeyC, proposalC, Code.writes, keyDigitsC_public,
    correctionC_public, assembleC_frame D 14 (by decide), acceptC_public]

theorem candidateTryC_public (D : Dims) (layers : ℕ) (B r : ℕ) :
    (candidateTryC D layers B r).writes 14 = false := by
  simp [candidateTryC, Code.writes, candidateC_saved D B 14 (by simp), tryKeyC_public]

/-- Concatenate the retained public key and the final sampled key. -/
def packKeyC : Code := .seq (.cp 0 14) (.app 0 19)

theorem wf_packKeyC : packKeyC.WFc := ⟨trivial, trivial⟩

theorem exec_packKeyC {N K : ℕ} (w : St) :
    exec N K packKeyC w 0 = w 14 ++ w 19 := by simp [packKeyC, exec_seq, exec_cp, exec_app]


/-- The complete secret-key word, with all workspace erased. -/
noncomputable def outputProgram (D : Dims) (S t B r : ℕ) : XProg 105 :=
  .seq (program D S t B r) <| .seq (compile packKeyC) (.prog MVM.IO.post)

theorem wf_outputProgram (D : Dims) (S t B r : ℕ) : (outputProgram D S t B r).WF :=
  ⟨wf_program D S t B r, wf_compile _ wf_packKeyC, ⟨trivial, MVM.IO.wf_setList _ _⟩⟩

set_option backward.isDefEq.respectTransparency false in
set_option backward.isDefEq.respectTransparency.types false in
theorem law_outputProgram (D : Dims) {S t : ℕ} (hS : 0 < S) (F : Growing.Program S (t+1))
    (hb : D.b = address S) (hn : 2^D.b ≤ D.q)
    (B r : ℕ) (hB : 2^B ≤ D.q) (hBK : B ≤ D.K) (hr : 2*r < 2^B)
    (hq : 2^(B+1) ≤ D.q) (hcount : 2*(D.K-B) < D.q)
    (msk : MSK (setting D) (Wb D) (Jh D) (Fin (t+1))) (w : St)
    (hM : w 0 = (mskEncAt D (t+1)).enc msk) (hp : w rCs = matrixTableWord hS F) :
    (outputProgram D S t B r).law (enc D.N D.K w) =
      (keyGenLaw (S := setting D) (kbOf D B hB r).Big (kbOf D B hB r).Small
        (kbOf D B hB r).hBig gadDec (helperMap D) msk (GrowingBP.program hS F)).map
        (fun k => inputStore (0 : Fin 105) ((mpkEncAt D (t+1)).enc msk.mpk ++ (keyEnc D).enc k)) := by
  let v := exec D.N D.K (prepare D S t) w
  let tail := fun cs ↦ exec D.N D.K (candidateTryC D (t+1) B r) (Function.update v rCoin cs)
  have hv := (prepare_ready D hS F hb hn msk w hM hp).1
  have hpub (cs : List Bool) : tail cs 14 = (mpkEncAt D (t+1)).enc msk.mpk := by
    rw [show tail cs 14 = (Function.update v rCoin cs) 14 from
      exec_writes _ _ _ (candidateTryC_public D (t+1) B r)]
    simpa using hv
  have hout (cs : List Bool) :
      ((compile packKeyC).seq (.prog MVM.IO.post)).law (enc D.N D.K (tail cs)) =
      PMF.pure (inputStore (0 : Fin 105) ((mpkEncAt D (t+1)).enc msk.mpk ++ tail cs 19)) := by
    rw [XProg.law_seq, law_compile D.N_pos D.K_pos, PMF.pure_bind, XProg.law_prog,
      Prog.law_eq_run_of_coinFree _ MVM.IO.coinFree_post, MVM.IO.run_post, exec_packKeyC, hpub]
    congr 1
    funext t
    simp [io2, inputStore, Function.update_apply]
  rw [outputProgram, XProg.law_seq, law_program, PMF.bind_map]
  change (uniformList (nPI D * D.N * B)).bind
    (fun cs ↦ ((compile packKeyC).seq (.prog MVM.IO.post)).law (enc D.N D.K (tail cs))) = _
  simp_rw [hout]
  refine (PMF.bind_pure_comp _ _).trans ?_
  have h := congrArg (PMF.map (fun k ↦ inputStore (0 : Fin 105) ((mpkEncAt D (t+1)).enc msk.mpk ++ k)))
    (law_key D hS F hb hn B r hB hBK hr hq hcount msk w hM hp)
  rw [law_program] at h
  simpa only [PMF.map_comp, Function.comp_def, MVM.enc, encX_tR, tail, v] using h

/-- Restore the canonical VM state from arbitrary parser workspace. -/
theorem run_pre_any (N K : ℕ) (s : Store 105) :
    (MVM.IO.pre N K (fun _ ↦ 0)).run s =
      enc N K (MVM.IO.init (s 0) (s 1) (fun _ ↦ 0)) := by
  simp only [MVM.IO.pre, Prog.run_seq, run_copy, MVM.IO.run_setList]
  funext t
  fin_cases t <;> simp [MVM.IO.preTapes, MVM.enc, encX, MVM.IO.init]

/-- Move the decoded predicate into the evaluator's input register. -/
noncomputable def enterP (D : Dims) : XProg 105 :=
  .seq (.prog (MVM.IO.pre D.N D.K (fun _ ↦ 0))) (compile (.cp rCs 1))

def initialState (msk C : List Bool) : St :=
  Function.update (MVM.IO.init msk C (fun _ ↦ 0)) rCs C

theorem wf_enterP (D : Dims) : (enterP D).WF :=
  ⟨⟨trivial, trivial, MVM.IO.wf_setList _ _⟩, wf_compile _ trivial⟩

theorem law_enterP (D : Dims) (s : Store 105) :
    (enterP D).law s = PMF.pure (enc D.N D.K (initialState (s 0) (s 1))) := by
  rw [enterP, XProg.law_seq, XProg.law_prog,
    Prog.law_eq_run_of_coinFree _ (MVM.IO.coinFree_pre _ _ _), run_pre_any,
    PMF.pure_bind, law_compile D.N_pos D.K_pos]
  rfl

/-- Decode the parameter word, master secret key, and predicate; retain the last two. -/
def parse : SigabaNeo.Tape.Prog 105 :=
  Prog.map (EncIO.parseMap 4) unfrP ⨾ Prog.map (EncIO.parseMap 1) unfrP ⨾
    Prog.map (EncIO.parseMap 5) unfrP ⨾ cp 0 1 ⨾ cp 1 5 ⨾ clr 4 ⨾ clr 5

theorem wf_parse : parse.WF :=
  ⟨wf_unfrP.map (by decide), wf_unfrP.map (by decide), wf_unfrP.map (by decide),
    trivial, trivial, trivial, trivial⟩

theorem coinFree_parse : parse.CoinFree := rfl

set_option maxHeartbeats 800000 in
theorem run_parse (pw msk C : List Bool) :
    parse.run (inputStore 0 (encodeTuple [pw, msk, C])) = io2 (R := 103) msk C [] := by
  have he : encodeTuple [pw, msk, C] = Turing.MultiTapeTM.frame pw ++
      (Turing.MultiTapeTM.frame msk ++ (Turing.MultiTapeTM.frame C ++ [])) := by
    simp [encodeTuple_cons, encodeTuple_nil]
  let S0 := inputStore (0 : Fin 105) (encodeTuple [pw, msk, C])
  let S1 := Function.update (Function.update (Function.update S0 0
    (Turing.MultiTapeTM.frame msk ++ (Turing.MultiTapeTM.frame C ++ []))) 4 (S0 4 ++ pw)) 2 []
  let S2 := Function.update (Function.update (Function.update S1 0
    (Turing.MultiTapeTM.frame C ++ [])) 1 (S1 1 ++ msk)) 2 []
  have h1 : (Prog.map (EncIO.parseMap 4) unfrP).run S0 = S1 :=
    EncIO.run_unfr 4 (by decide) S0 pw _ (by simp [S0, inputStore, he])
      (by simp [S0, inputStore])
  have h2 : (Prog.map (EncIO.parseMap 1) unfrP).run S1 = S2 :=
    EncIO.run_unfr 1 (by decide) S1 msk _ (by simp [S1]) (by simp [S1, S0, inputStore])
  have h3 := EncIO.run_unfr 5 (by decide) S2 C [] (by simp [S2])
    (by simp [S2, S1, S0, inputStore])
  change parse.run S0 = _
  simp only [parse, Prog.run_seq, run_copy, run_clear]
  rw [h1, h2, h3]
  funext t
  fin_cases t <;> simp [S2, S1, S0, inputStore, io2]

/-- Frame the complete public-key/key pair as one primitive output field. -/
def frameKeyP : XProg 105 :=
  .seq (.prog (.seq (cp 1 0) (clr 0)))
    (.seq (XProg.frameApP 0 1 2 3) (.prog (clr 1)))

theorem wf_frameKeyP : frameKeyP.WF :=
  ⟨⟨trivial, trivial⟩, XProg.wf_frameApP (by decide) (by decide), trivial⟩

theorem law_frameKeyP (w : List Bool) :
    frameKeyP.law (inputStore 0 w) = PMF.pure (inputStore 0 (encodeTuple [w])) := by
  rw [frameKeyP, XProg.law_seq, XProg.law_prog,
    Prog.law_eq_run_of_coinFree _ (by rfl), Prog.run_seq, run_copy, run_clear,
    PMF.pure_bind, XProg.law_seq]
  rw [XProg.law_frameApP (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
    _ (by simp [inputStore]) (by simp [inputStore])]
  rw [PMF.pure_bind, XProg.law_prog, Prog.law_eq_run_of_coinFree _ (by rfl), run_clear]
  congr 1
  funext i
  by_cases h0 : i = 0 <;> by_cases h1 : i = 1 <;>
    simp [inputStore, h0, h1, encodeTuple_cons, encodeTuple_nil]


/-- The public interface for the positive-layer key core, on tuples of parameter word,
encoded master secret and predicate. -/
noncomputable def framed (D : Dims) (S t B r : ℕ) : XProg 105 :=
  .seq (.prog parse) <| .seq (enterP D) <| .seq (outputProgram D S t B r) frameKeyP

theorem framed_wf (D : Dims) (S t B r : ℕ) : (framed D S t B r).WF :=
  ⟨wf_parse, wf_enterP D, wf_outputProgram D S t B r, wf_frameKeyP⟩

set_option backward.isDefEq.respectTransparency false in
set_option backward.isDefEq.respectTransparency.types false in
theorem law_framed (D : Dims) {S t : ℕ} (hS : 0 < S) (F : Growing.Program S (t+1))
    (hb : D.b = address S) (hn : 2^D.b ≤ D.q)
    (B r : ℕ) (hB : 2^B ≤ D.q) (hBK : B ≤ D.K) (hr : 2*r < 2^B)
    (hq : 2^(B+1) ≤ D.q) (hcount : 2*(D.K-B) < D.q)
    (msk : MSK (setting D) (Wb D) (Jh D) (Fin (t+1))) (pw : List Bool) :
    (framed D S t B r).law (inputStore 0 (encodeTuple
      [pw, (mskEncAt D (t+1)).enc msk, matrixTableWord hS F])) =
      (keyGenLaw (S := setting D) (kbOf D B hB r).Big (kbOf D B hB r).Small
        (kbOf D B hB r).hBig gadDec (helperMap D) msk (GrowingBP.program hS F)).map
        (fun k => inputStore (0 : Fin 105) (encodeTuple
          [(mpkEncAt D (t+1)).enc msk.mpk ++ (keyEnc D).enc k])) := by
  rw [framed, XProg.law_seq, XProg.law_prog, Prog.law_eq_run_of_coinFree _ coinFree_parse,
    run_parse, PMF.pure_bind, XProg.law_seq, law_enterP, PMF.pure_bind, XProg.law_seq,
    law_outputProgram D hS F hb hn B r hB hBK hr hq hcount msk _ (by rfl) (by rfl),
    PMF.bind_map]
  have h := congrArg (PMF.bind (keyGenLaw (S := setting D) (kbOf D B hB r).Big
    (kbOf D B hB r).Small (kbOf D B hB r).hBig gadDec (helperMap D) msk (GrowingBP.program hS F)))
    (funext fun k => law_frameKeyP ((mpkEncAt D (t+1)).enc msk.mpk ++ (keyEnc D).enc k))
  exact h.trans (PMF.bind_pure_comp _ _)

end AdvancedEncryption.ExpLUT.LayerFamily.KeyMachine
