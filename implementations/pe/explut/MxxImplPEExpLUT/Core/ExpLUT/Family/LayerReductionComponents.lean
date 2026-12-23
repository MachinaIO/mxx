import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerReductionAuthorization
import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerReductionChallenge
import MxxImplPEExpLUT.Core.Utils.Game.HandlersP

namespace AdvancedEncryption.ExpLUT.LayerFamily.ReductionSetup
open SigabaNeo SigabaNeo.Tape PE.TapeBanks PE.BranchingProgram AdvancedEncryption.ExpLUT.Prog
open RingBTVW.Prog (liftP wf_liftP law_liftP_map law_liftP_pure)

private theorem material_layout (w : List Bool) : (banks ![w,[],[]] (fun _ : Fin 355 => []) : Store 358) =
    io2 (R := 356) w [] [] := by
  funext j
  induction j using Fin.addCases (m := 3) (n := 355) with
  | left j => fin_cases j <;> rfl
  | right j =>
    rw [banks,Fin.addCases_right]
    simp [io2,Fin.natAdd]

private noncomputable def challengePort (D : Dims) (n S : ℕ) : Tape.Prog 358 :=
  .ifBit 1 ((Tape.Prog.clr 1).seq (challengeProgram D n S true))
    ((Tape.Prog.clr 1).seq (challengeProgram D n S false))

private theorem challengePort_law (S t : ℕ) (hS : 0 < S) (s : Raw (dimensions (address S) (t+1)) (t+1))
    (μ : Bool) (i : CInst (dimensions (address S) (t+1))) :
    let D := dimensions (address S) (t+1)
    (challengePort D (t+1) S).law (io2 (R := 356) ((wordEnc D (t+1)).enc s) [μ] []) =
      ((rawSpec S t hS i).chal s μ).map (fun w => io2 (R := 356) w [] []) := by
  intro D
  let raw := (wordEnc D (t+1)).enc s
  have clear : Function.update (io2 (R := 356) raw [μ] []) 1 [] = io2 (R := 356) raw [] [] := by
    funext j
    by_cases h : j = 1
    · subst j; rfl
    · simp [io2,Function.update_of_ne h,show j.val ≠ 1 from fun e => h (Fin.ext e)]
  have h := challengeProgram_law S t hS s μ i
  simp_rw [material_layout] at h
  cases μ <;> simp only [challengePort,Tape.Prog.law_ifBit,Tape.Prog.law_seq,Tape.Prog.law_prim,
    Tape.Prog.clr,Prim.apply,PMF.pure_bind,io2] <;>
    exact clear ▸ h

/-- Physical handlers for the adaptive game on a decoded circular instance. Every program
depends only on the parameter family, including when the adversary chooses its next query. -/
noncomputable def components (S t : ℕ) (hS : 0 < S) (i : CInst (dimensions (address S) (t+1))) :
    let D := dimensions (address S) (t+1)
    let sp := rawSpec S t hS i
    PE.Generic.Comps 470 (PE.Generic.layerCodes (n := t+1) hS (wordEnc D (t+1))) sp
      (fun _ => sp.setup) (· = dwR D (enc D i)) (fun _ => True) := by
  intro D sp
  refine {
    setupP := setupHandler S t (by decide)
    pubP := liftP (by decide : 356 ≤ 470) (.prog (publicProgram D (t+1) (publicMiddle D (t+1) S)))
    keyP := KeyOracle.handler hS t
    authP := liftP (by decide : 3 ≤ 470) (.prog (Authorization.program hS t))
    chalP := liftP (by decide : 356 ≤ 470) (.prog (challengePort D (t+1) S))
    wf_setup := setupHandler_wf .., wf_pub := wf_liftP _ (publicKey_cert ..).1,
    wf_key := KeyOracle.handler_wf .., wf_auth := wf_liftP _ (Authorization.cert ..).1
    wf_chal := wf_liftP _ (show (challengePort D (t+1) S).WF from
      ⟨⟨trivial,(challengeProgram_cert D (t+1) S true).1⟩,trivial,(challengeProgram_cert D (t+1) S false).1⟩)
    law_setup := ?_, ok_setup := by intros; trivial
    law_pub := ?_, law_key := ?_, law_auth := ?_, law_chal := ?_ }
  · rintro _ x rfl
    exact law_liftP_map _ (cleanProgram_law S t hS i x)
  · intro s _
    have h := publicKey_law S t hS s i
    simp_rw [material_layout] at h
    exact law_liftP_pure _ h
  · intro s w _; exact KeyOracle.handler_law S t hS s i w
  · intro w x; exact law_liftP_pure _ (Authorization.law S t hS i w x)
  · intro s μ _; exact law_liftP_map _ (challengePort_law S t hS s μ i)

/-- All valid predicate encodings at this index have exactly this many bits. -/
def queryWidth (S t : ℕ) := t*2^address S*address S + 2^address S

theorem long_keys (S t : ℕ) (hS : 0 < S) (i : CInst (dimensions (address S) (t+1))) :
    PE.Generic.LongKeys (rawSpec S t hS i) (fun _ => True) (queryWidth S t) [] := by
  classical
  have invalid (w : List Bool) (hw : queryWidth S t < w.length) :
      ¬ ∃ F, predicateWord hS (t+1) F = w := by
    rintro ⟨F,rfl⟩
    change queryWidth S t < (matrixTableWord hS F).length at hw
    rw [matrixTableWord_length] at hw
    exact Nat.lt_irrefl _ hw
  constructor
  · intro s w _ hw
    change (if h : ∃ F, predicateWord hS (t+1) F = w then _ else PMF.pure []) = _
    rw [dite_eq_right (invalid w hw)]
  · intro w x hw
    change decide (PE.Authorized (U := Growing.univ S hS (t+1)) (linearUseParams (t+1))
      (implementation S hS (t+1)) w x) = false
    rw [decide_eq_false_iff_not,authorized_iff hS (implementation S hS (t+1)) rfl w x]
    rintro ⟨F,eq,_⟩
    exact invalid w hw ⟨F,eq.symm⟩

end AdvancedEncryption.ExpLUT.LayerFamily.ReductionSetup
