import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerKeyEval
import MxxImplPEExpLUT.Core.ExpLUT.Prog.KeyTemplates
import MxxImplPEExpLUT.Core.ExpLUT.Prog.KeyInputFields
set_option backward.isDefEq.respectTransparency false


namespace AdvancedEncryption.ExpLUT.LayerFamily
open SigabaNeo SigabaNeo.Encode SigabaNeo.Lattices SigabaNeo.Tape SigabaNeo.Tape.MVM Cslib
open SigabaNeo.Lattices.Algo SigabaNeo.Lattices.Algo.NegaG Prog PE.BranchingProgram

/-- Constant templates required before loading the public key. -/
structure EvalTemplates (D : Dims) (bits transitionsCount : ℕ) (w : St) : Prop where
  kc : w rKc = List.replicate (gD D) false
  bit1 : w rBit1 = [false]
  tb : w rTb = List.replicate D.b false
  blk : w rTBlk = List.replicate (16 * D.K ^ 3 * (D.N * D.K)) false
  tm : MulTmpl D.N D.K w
  one : w rOne = encRM D.N D.K 1
  mu0 : w rMu0 = encRM D.N D.K (xInvG (ZMod D.q) D.N)
  t4K : w rT4K = List.replicate (4 * D.K) false
  tw : w rTW = List.replicate (2 ^ D.b) false
  ttab : w rTtab = List.replicate (bits*2^bits) false
  xc : w rXc = encRM D.N D.K (monoX D.N ^ (2^bits-1))
  te : w rTe = List.replicate bits false
  transitions : w rTransitions = List.replicate transitionsCount false


theorem input_codec (D : Dims) {S t : ℕ} (hS : 0 < S) (F : Growing.Program S (t+1))
    (mpk : MPK (setting D) (Wb D) (Jh D) (Fin (t+1))) :
    (FixedEnc.fun (α := Fin (t+1)) (FixedEnc.fun (α := Dig D.K)
      (matE D (Fin 2) (Col D.K)))).enc mpk.Ain =
      encL D.N D.K (ainL (fun i d a c => mpk.Ain ((GrowingBP.program hS F).read i) d a c)
        (List.range (t+1))) := by
  have he := range_map_enum (t+1)
    (fun i => adL (fun d a c => mpk.Ain ((GrowingBP.program hS F).read i) d a c))
    (fun i => adL (mpk.Ain i)) (by
      intro i
      have e : (GrowingBP.program hS F).read i.val = i := Fin.ext (Nat.mod_eq_of_lt i.isLt)
      rw [e])
  simp only [ainL, List.flatMap_def, he]
  rw [family_codec_flatMap]
  change (Enum.list (α := Fin (t+1))).flatMap (fun i =>
    (FixedEnc.fun (α := Dig D.K) (matE D (Fin 2) (Col D.K))).enc (mpk.Ain i)) = _
  simp only [digE_enc, encL, ← List.flatMap_def, List.flatMap_assoc]

/-- Load the four public-key fields, then evaluate the predicate. -/
noncomputable def evalPublicC (D : Dims) (layers : ℕ) : Code := .seq (evalFieldsC D layers) (.seq evalScratchC evalC)

/-- This front end needs only the saved MPK, predicate, and constant templates. -/
theorem exec_evalPublicC (D : Dims) {S t : ℕ} (hS : 0 < S) (F : Growing.Program S (t+1)) (hb : D.b = address S) (hn : 2 ^ D.b ≤ D.q)
    (mpk : MPK (setting D) (Wb D) (Jh D) (Fin (t+1))) (w : St)
    (hs : w 17 = (mpkEncAt D (t+1)).enc mpk) (hbit : w rB1 = [false])
    (ht : EvalTemplates D (address S) t w) (hp : w rCs = matrixTableWord hS F) :
    exec D.N D.K (evalPublicC D (t+1)) w rA =
      encL D.N D.K (matL (keyPK (helperMap D) mpk (GrowingBP.program hS F))) := by
  let v := exec D.N D.K (evalFieldsC D (t+1)) w
  have fr (r : Fin 64) (h0 : r ≠ 0) (h1 : r ≠ 1) (h2 : r ≠ 2) (h4 : r ≠ 4)
      (h29 : r ≠ 29) (h30 : r ≠ 30) : v r = w r :=
    exec_writes _ _ _ (evalFieldsC_frame D (t+1) r h0 h1 h2 h4 h29 h30)
  have fm : MulTmpl D.N D.K v := ht.tm.of_writes (by
    intro r hr
    apply fr r <;> intro he <;> subst r <;> norm_num at hr)
  obtain ⟨hH, hA0, hAin, hAaut⟩ := exec_evalFieldsC D (t+1) mpk w hs hbit
  have hi : StepIn v (gD D) D.b (2 ^ D.b) (address S*2^address S) (HfK D mpk) (HiK D mpk)
      (AaK D mpk) (xInvG (ZMod D.q) D.N) := by
    refine ⟨⟨?_, hAaut.trans (aaut_codec_aautL D mpk),
      hH.trans (helper_codec_hL D mpk), ?_, ?_, ?_, fm⟩, ?_, ?_, ?_, ?_, ?_⟩
    all_goals rw [fr _ (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)]
    · exact ht.kc
    · exact ht.bit1
    · exact ht.tb
    · exact ht.blk
    · exact ht.one
    · exact ht.mu0
    · exact ht.t4K
    · exact ht.tw
    · exact ht.ttab
  have hc : CoefIn (K := D.K) v (address S) (2 ^ D.b) D.b (monoX D.N ^ (2^address S-1)) := by
    refine ⟨hi.one, ?_, hi.ch.bit1, ?_, hi.tw, hi.ch.tb, fm.z⟩
    all_goals rw [fr _ (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)]
    · exact ht.xc
    · exact ht.te
  let u := exec D.N D.K evalScratchC v
  have hfr (r : Fin 64) (hr : evalScratchC.writes r = false) : u r = v r :=
    exec_writes _ _ _ hr
  have hiu := hi.of_roS (fun r hr hn ↦ hfr r (evalScratchC_roS r hr hn))
  have hcu : CoefIn (K := D.K) u (address S) (2 ^ D.b) D.b (monoX D.N ^ (2^address S-1)) := by
    constructor
    all_goals rw [hfr _ (by decide)]
    all_goals first
      | exact hc.one
      | exact hc.xc
      | exact hc.bit1
      | exact hc.te
      | exact hc.tw
      | exact hc.tb
      | exact hc.z
  rw [evalPublicC, exec_seq, exec_seq]
  apply exec_evalC_keyPK D hS F hb hn mpk u hiu hcu
    ((hfr _ (by decide)).trans (hA0.trans (matE_enc D mpk.A0)))
    ((hfr _ (by decide)).trans (hAin.trans (input_codec D hS F mpk)))
  · rw [hfr _ (by decide)]
    exact (fr _ (by decide) (by decide) (by decide) (by decide)
      (by decide) (by decide)).trans hp
  · rw [hfr _ (by decide)]
    exact (fr _ (by decide) (by decide) (by decide) (by decide)
      (by decide) (by decide)).trans ht.transitions

/-- Initialize from any state, preserving the predicate and saved keys. -/
noncomputable def evalInitC (D : Dims) (bits t : ℕ) : Code :=
  .seq (.clr 6) <| .seq (bitsC 5 rB1 6) (templateOpsC (matrixTemplates D bits (bits*2^bits) t))

theorem wf_evalInitC (D : Dims) (bits t : ℕ) : (evalInitC D bits t).WFc :=
  ⟨trivial, by repeat constructor, wf_templateOpsC _⟩

theorem exec_evalInitC (D : Dims) (bits t : ℕ) (w : St) :
    exec D.N D.K (evalInitC D bits t) w = templateOpsState (matrixTemplates D bits (bits*2^bits) t)
      (Function.update (Function.update (Function.update w 6 []) 5 [true]) rB1 [false]) := by
  rw [evalInitC, exec_seq, exec_seq,
    exec_bitsC _ _ _ (by decide) (by decide) (by decide) _ (by simp)]
  apply exec_templateOpsC
  · simp [matrixTemplates]
  · simp
  · simp

theorem evalInitC_ready (D : Dims) (bits t : ℕ) (w : St) :
    EvalTemplates D bits t (exec D.N D.K (evalInitC D bits t) w) := by
  rw [exec_evalInitC]
  constructor
  all_goals constructor
  all_goals simp [templateOpsState, matrixTemplates, TemplateWord.value,
    encRM_zero, encL_replicate_zero]

theorem evalInitC_saved (D : Dims) (bits t : ℕ) (r : Fin 64) (hr : r = 3 ∨ r = 16 ∨ r = 17) :
    (evalInitC D bits t).writes r = false := by
  have hf : (templateOpsC (matrixTemplates D bits (bits*2^bits) t)).writes r = false := by
    apply templateOpsC_frame
    rcases hr with rfl | rfl | rfl <;> simp [matrixTemplates]
  rcases hr with rfl | rfl | rfl <;> simp [evalInitC, Code.writes, bitsC, hf]

theorem evalInitC_bit (D : Dims) (bits t : ℕ) (w : St) : exec D.N D.K (evalInitC D bits t) w rB1 = [false] := by
  rw [exec_evalInitC]
  simp [templateOpsState, matrixTemplates, TemplateWord.value]

/-- Compute the public matrix from the serialized key and predicate, initializing all work tapes. -/
noncomputable def keyMatrixCode (D : Dims) (S t : ℕ) : Code :=
  .seq (evalInitC D (address S) t) (evalPublicC D (t+1))

theorem keyMatrixCode_wf (D : Dims) (S t : ℕ) : (keyMatrixCode D S t).WFc :=
  ⟨wf_evalInitC D _ t, wf_evalFieldsC D _, wf_evalScratchC, by repeat constructor⟩

theorem exec_keyMatrixCode (D : Dims) {S t : ℕ} (hS : 0 < S) (F : Growing.Program S (t+1))
    (hb : D.b = address S) (hn : 2^D.b ≤ D.q)
    (mpk : MPK (setting D) (Wb D) (Jh D) (Fin (t+1))) (w : St)
    (hs : w 17 = (mpkEncAt D (t+1)).enc mpk) (hp : w rCs = matrixTableWord hS F) :
    exec D.N D.K (keyMatrixCode D S t) w rA =
      encL D.N D.K (matL (keyPK (helperMap D) mpk (GrowingBP.program hS F))) := by
  rw [keyMatrixCode, exec_seq]
  apply exec_evalPublicC D hS F hb hn mpk _ _ (evalInitC_bit D _ t w) (evalInitC_ready D _ t w)
  · exact (exec_writes _ _ _ (evalInitC_saved D _ t 3 (by simp))).trans hp
  · exact (exec_writes _ _ _ (evalInitC_saved D _ t 17 (by simp))).trans hs

/-- Decode the public-key part of the master secret and compute the public matrix. -/
noncomputable def keyPublicCode (D : Dims) (S t : ℕ) : Code :=
  .seq (keyInputAt D (t+1)) (keyMatrixCode D S t)

theorem keyPublicCode_wf (D : Dims) (S t : ℕ) : (keyPublicCode D S t).WFc :=
  ⟨wf_keyInputAt D _, keyMatrixCode_wf D S t⟩

theorem run_keyPublicCode (D : Dims) {S t : ℕ} (hS : 0 < S) (F : Growing.Program S (t+1))
    (hb : D.b = address S) (hn : 2^D.b ≤ D.q)
    (msk : MSK (setting D) (Wb D) (Jh D) (Fin (t+1))) (w : St)
    (hs : w 0 = (mskEncAt D (t+1)).enc msk) (hp : w rCs = matrixTableWord hS F) :
    SigabaNeo.Tape.Prog.run (XProg.flat (MVM.compile (keyPublicCode D S t)))
      (MVM.enc D.N D.K w) (tR rA) =
      encL D.N D.K (matL (keyPK (helperMap D) msk.mpk (GrowingBP.program hS F))) := by
  rw [MVM.run_flat_compile D.N_pos D.K_pos, MVM.enc, encX_tR, keyPublicCode, exec_seq]
  exact exec_keyMatrixCode D hS F hb hn msk.mpk _ (exec_keyInputAt D _ msk w hs).1
    ((exec_writes _ _ _ (keyInputAt_pred D _)).trans hp)

/-- At the submitted dimensions, the lookup capacity fits the modulus at every index. -/
theorem table_fits_modulus (b n : ℕ) : 2^b ≤ (dimensions b n).q := by
  have hu := base_le b n
  have hk : b < modulusBits b n := by unfold modulusBits; nlinarith
  have cap := Nat.pow_lt_pow_right (by decide : 1 < 2) hk
  change 2^b ≤ 2^modulusBits b n - 1
  omega

set_option maxRecDepth 8192 in
theorem run_keyPublicCode_family {S t : ℕ} (hS : 0 < S) (F : Growing.Program S (t+1))
    (msk : MSK (setting (dimensions (address S) (t+1))) (Wb (dimensions (address S) (t+1)))
      (Jh (dimensions (address S) (t+1))) (Fin (t+1))) (w : St)
    (hs : w 0 = (mskEncAt (dimensions (address S) (t+1)) (t+1)).enc msk)
    (hp : w rCs = matrixTableWord hS F) :
    let D := dimensions (address S) (t+1)
    SigabaNeo.Tape.Prog.run (XProg.flat (MVM.compile (keyPublicCode D S t)))
      (MVM.enc D.N D.K w) (tR rA) =
      encL D.N D.K (matL (keyPK (helperMap D) msk.mpk (GrowingBP.program hS F))) :=
  run_keyPublicCode (dimensions (address S) (t+1)) hS F rfl (table_fits_modulus (address S) (t+1)) msk w hs hp

end AdvancedEncryption.ExpLUT.LayerFamily
