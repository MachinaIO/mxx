import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerKeyPublic
import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerKeyBoxes
import MxxImplPEExpLUT.Core.ExpLUT.Prog.KeyCandidate
import MxxImplPEExpLUT.Core.RingBTVW.Prog.Setup5
/-! The compiled KeyGen core with actual fair-coin generation after public evaluation. -/
namespace AdvancedEncryption.ExpLUT.LayerFamily.KeyMachine
open AdvancedEncryption.ExpLUT.Prog AdvancedEncryption.PE.BranchingProgram
open SigabaNeo SigabaNeo.Encode SigabaNeo.Lattices SigabaNeo.Lattices.Algo
  SigabaNeo.Tape SigabaNeo.Tape.Prog SigabaNeo.Tape.XProg SigabaNeo.Tape.MVM
  Cslib Cslib.Probability Cslib.BitString AdvancedEncryption.RingBTVW.Prog

/-- Sample directly into the VM coin register, using only blank compiler scratch tapes. -/
def coinFrame : Fin 7 ↪ Fin 105 :=
  ⟨![tR rCoin, 0, 1, 2, 3, 4, 5], by decide⟩

noncomputable def sampleP (n : ℕ) : XProg 105 :=
  .seq (.prog (clr (tR rCoin))) (.frame coinFrame (coinsF n))

theorem wf_sampleP (n : ℕ) : (sampleP n).WF := ⟨trivial, wf_coinsF n⟩

theorem law_sampleP (N K n : ℕ) (w : St) :
    (sampleP n).law (enc N K w) =
      (uniformList n).map (fun cs ↦ enc N K (Function.update w rCoin cs)) := by
  rw [sampleP, XProg.law_seq, XProg.law_prog,
    Prog.law_eq_run_of_coinFree _ (by rfl), run_clear, PMF.pure_bind]
  have h := appendLaw_frame coinFrame (law_coinsF n)
  rw [h _ (by
    change Function.update (enc N K w) 78 [] 1 = [] ∧
      Function.update (enc N K w) 78 [] 2 = [] ∧
      Function.update (enc N K w) 78 [] 3 = []
    simp [enc, encX])]
  congr 1
  funext cs
  simp only [coinFrame, Function.Embedding.coeFn_mk, Matrix.cons_val_zero,
    Function.update_self, List.nil_append, Function.update_idem]
  exact update_tR rCoin cs


theorem matrix_saved (D : Dims) (S t : ℕ) (r : Fin 64) (hr : r = 16 ∨ r = 17) :
    (keyMatrixCode D S t).writes r = false := by
  have hf : (evalFieldsC D (t+1)).writes r = false := by
    apply evalFieldsC_frame <;> rcases hr with rfl | rfl <;> decide
  simp only [keyMatrixCode, evalPublicC, Code.writes, evalInitC_saved D _ t r (Or.inr hr),
    hf, Bool.false_or]
  rcases hr with rfl | rfl <;> decide

/-- Arrange the computed public matrix, retained public key and trapdoor for key sampling. -/
noncomputable def prepare (D : Dims) (S t : ℕ) : Code :=
  .seq (keyPublicCode D S t) (.seq (.cp 8 rA) (.cp 14 17))

theorem prepare_wf (D : Dims) (S t : ℕ) : (prepare D S t).WFc :=
  ⟨keyPublicCode_wf D S t, trivial, trivial⟩

theorem prepare_ready (D : Dims) {S t : ℕ} (hS : 0 < S) (F : Growing.Program S (t+1))
    (hb : D.b = address S) (hn : 2^D.b ≤ D.q)
    (msk : MSK (setting D) (Wb D) (Jh D) (Fin (t+1))) (w : St)
    (hM : w 0 = (mskEncAt D (t+1)).enc msk) (hp : w rCs = matrixTableWord hS F) :
    let v := exec D.N D.K (prepare D S t) w
    v 14 = (mpkEncAt D (t+1)).enc msk.mpk ∧
    v 8 = encL D.N D.K (matL (keyPK (helperMap D) msk.mpk (GrowingBP.program hS F))) ∧
    v 16 = (matE D (Wb D) (Fin D.K)).enc msk.T := by
  let u := exec D.N D.K (keyInputAt D (t+1)) w
  have eu := exec_keyInputAt D _ msk w hM
  have hv := exec_keyMatrixCode D hS F hb hn msk.mpk u eu.1
    ((exec_writes _ _ _ (keyInputAt_pred D _)).trans hp)
  have hs (r : Fin 64) (hr : r = 16 ∨ r = 17) :
      exec D.N D.K (keyMatrixCode D S t) u r = u r :=
    exec_writes _ _ _ (matrix_saved D S t r hr)
  simpa [prepare, keyPublicCode, exec_seq, exec_cp, u] using
    And.intro ((hs 17 (Or.inr rfl)).trans eu.1) (And.intro hv ((hs 16 (Or.inl rfl)).trans eu.2))

/-- Load MSK fields, evaluate the predicate, sample a candidate, and execute one key attempt. -/
noncomputable def program (D : Dims) (S t B r : ℕ) : XProg 105 :=
  .seq (compile (prepare D S t)) <|
  .seq (sampleP (nPI D * D.N * B)) (compile (candidateTryC D (t+1) B r))

theorem wf_program (D : Dims) (S t B r : ℕ) : (program D S t B r).WF :=
  ⟨wf_compile _ (prepare_wf D S t), wf_sampleP _, wf_compile _ (wf_candidateTryC D (t+1) B r)⟩

/-- Exact full-store law, retaining compiler canonical state after each phase. -/
theorem law_program (D : Dims) (S t B r : ℕ) (w : St) :
    (program D S t B r).law (enc D.N D.K w) =
    (uniformList (nPI D * D.N * B)).map (fun cs ↦ enc D.N D.K
      (exec D.N D.K (candidateTryC D (t+1) B r)
        (Function.update (exec D.N D.K (prepare D S t) w) rCoin cs))) := by
  rw [program, XProg.law_seq, law_compile D.N_pos D.K_pos, PMF.pure_bind,
    XProg.law_seq, law_sampleP, PMF.bind_map]
  have h := fun cs ↦ law_compile D.N_pos D.K_pos (candidateTryC D (t+1) B r)
    (Function.update (exec D.N D.K (prepare D S t) w) rCoin cs)
  exact (congrArg (PMF.bind (uniformList (nPI D * D.N * B))) (funext h)).trans
    (PMF.bind_pure_comp _ _)


/-- The actual fair-coin core writes the key drawn by the scheme for the encoded predicate. -/
theorem law_key (D : Dims) {S t : ℕ} (hS : 0 < S) (F : Growing.Program S (t+1))
    (hb : D.b = address S) (hn : 2^D.b ≤ D.q)
    (B r : ℕ) (hB : 2^B ≤ D.q) (hBK : B ≤ D.K) (hr : 2*r < 2^B)
    (hq : 2^(B+1) ≤ D.q) (hcount : 2*(D.K-B) < D.q)
    (msk : MSK (setting D) (Wb D) (Jh D) (Fin (t+1))) (w : St)
    (hM : w 0 = (mskEncAt D (t+1)).enc msk) (hp : w rCs = matrixTableWord hS F) :
    ((program D S t B r).law (enc D.N D.K w)).map (fun s => s (tR 19)) =
      (keyGenLaw (S := setting D) (kbOf D B hB r).Big (kbOf D B hB r).Small
        (kbOf D B hB r).hBig gadDec (helperMap D) msk (GrowingBP.program hS F)).map
        (keyEnc D).enc := by
  rw [law_program, PMF.map_comp]
  obtain ⟨hpk, hA, hT⟩ := prepare_ready D hS F hb hn msk w hM hp
  exact map_coins_candidateTryC D (t+1) B r hB hBK hr hq hcount msk _ _ hpk hA hT

end AdvancedEncryption.ExpLUT.LayerFamily.KeyMachine
