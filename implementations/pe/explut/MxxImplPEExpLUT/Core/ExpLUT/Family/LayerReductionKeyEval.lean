import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerReductionKey

namespace AdvancedEncryption.ExpLUT.LayerFamily.ReductionSetup

open SigabaNeo SigabaNeo.Tape SigabaNeo.Tape.MVM PE.BranchingProgram AdvancedEncryption.ExpLUT.Prog
set_option backward.isDefEq.respectTransparency false
set_option maxRecDepth 8192

private abbrev dim (S t : ℕ) := dimensions (address S) (t+1)

/-- Evaluate the query on the reconstructed MPK while retaining the simulated rows. -/
noncomputable def evalKeyInput (d : Dims) (S t : ℕ) : Code :=
  .seq (keyMatrixCode d S t) (.seq (.cp 8 rA) (.cp 14 17))

noncomputable def evaluatedKey (d : Dims) (S t B r : ℕ) : XProg 105 :=
  .seq (compile (evalKeyInput d S t)) (keySampler d (t+1) B r)

theorem evaluatedKey_wf (d : Dims) (S t B r : ℕ) : (evaluatedKey d S t B r).WF :=
  ⟨wf_compile _ ⟨keyMatrixCode_wf d S t,trivial,trivial⟩,keySampler_wf ..⟩

/-- The valid-query program needs the MPK, the encoded query and simulated rows.
It computes the evaluated public matrix and samples all candidate coins itself. -/
theorem evaluatedKey_law (S t : ℕ) (hS : 0 < S) (s : Raw (dim S t) (t+1))
    (i : CInst (dim S t)) (F : Growing.Program S (t+1)) :
    let d := dim S t
    let sec := toSecret S t s
    let x := fun j => (sec.attributeValue j).val
    let v := view2 (helperMap d) S sec.publicData x sec.programming sec.core sec.flood
    let f := GrowingBP.program hS F
    let rh := simKey (helperMap d) v.1 f v.2 x (progOf sec.programming)
    let X := simX (helperMap d) (h1Of v.1) (keyPK (helperMap d) v.1 f) rh
    let B := boxBits (address S) (t+1)
    let r := acceptRadius (address S) (t+1)
    ∀ w : St, w 17 = (mpkEncAt d (t+1)).enc v.1 →
      w rCs = matrixTableWord hS F →
      w 16 = encL d.N d.K (rowsWord (fun q k => X q k)) →
      ((evaluatedKey d S t B r).law (MVM.enc d.N d.K w)).map (fun out => w 17 ++ out (tR 19)) =
        (rawSpec S t hS i).key s (predicateWord hS (t+1) F) := by
  intro d sec x v f rh X B r w hp hw hr
  let u := exec d.N d.K (evalKeyInput d S t) w
  have hm := exec_keyMatrixCode d hS F rfl (table_fits_modulus _ _) v.1 w hp hw
  have keep (j : Fin 64) (hj : j = 16 ∨ j = 17) :=
    @exec_writes d.N d.K (keyMatrixCode d S t) w j (KeyMachine.matrix_saved d S t j hj)
  have pk : u 14 = w 17 := by simpa [u,evalKeyInput,exec_seq,exec_cp] using keep 17 (Or.inr rfl)
  have mat : u 8 = encL d.N d.K (matL (keyPK (helperMap d) v.1 f)) := by
    simpa [u,evalKeyInput,exec_seq,exec_cp] using hm
  have rows : u 16 = w 16 := by simpa [u,evalKeyInput,exec_seq,exec_cp] using keep 16 (Or.inl rfl)
  rw [evaluatedKey,XProg.law_seq,law_compile d.N_pos d.K_pos,PMF.pure_bind]
  have h := keySampler_law S t hS s i F u (pk.trans hp) mat (rows.trans hr)
  simpa only [pk] using h

end AdvancedEncryption.ExpLUT.LayerFamily.ReductionSetup
