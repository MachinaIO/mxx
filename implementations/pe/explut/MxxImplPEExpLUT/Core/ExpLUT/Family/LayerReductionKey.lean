import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerReductionSetup
import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerKeyGen
import MxxImplPEExpLUT.Core.ExpLUT.Prog.RedKeyU
import MxxImplPEExpLUT.Core.ExpLUT.Prog.RedKeyX

set_option maxRecDepth 8192
set_option backward.isDefEq.respectTransparency false
set_option backward.isDefEq.respectTransparency.types false

namespace AdvancedEncryption.ExpLUT.LayerFamily.ReductionSetup

open SigabaNeo.Tape
open SigabaNeo SigabaNeo.Encode SigabaNeo.Tape.MVM PE.BranchingProgram AdvancedEncryption.ExpLUT.Prog
open Cslib.Probability Cslib.BitString

private abbrev dim (S t : ℕ) := dimensions (address S) (t+1)
attribute [local irreducible] dimensions simTrap simKey view2 helperMap keyPK boxBits acceptRadius progOf
set_option maxHeartbeats 2000000

/-- Exact response law for the simulated proposal at every positive layer count,
given a store containing the public evaluation and the simulated matrix rows. -/
theorem keyAttempt_law (S t : ℕ) (hS : 0 < S) (s : Raw (dim S t) (t+1))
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
    ∀ states : (PIdxS d → Rg d) → St, (∀ p, SimTryReady v.1 f (fun q k => X q k) p (states p)) →
      (uniformList (nPI d*d.N*B)).map (fun cs =>
        (mpkEncAt d (t+1)).enc v.1 ++ exec d.N d.K (simTryKeyC d (t+1) (uC d) B r)
          (states (coinDec d B cs)) 19) = (rawSpec S t hS i).key s (predicateWord hS (t+1) F) := by
  classical
  intro d sec x v f rh X B r states ready
  have valid : ∃ G, predicateWord hS (t+1) G = predicateWord hS (t+1) F := ⟨F,rfl⟩
  have same := predicateWord_injective hS (t+1) valid.choose_spec
  obtain ⟨hBK,hr,hq,hcount⟩ := box_conditions (address S) (t+1)
  have hk : 2 ≤ d.K := d.hK
  have law := map_coins_exec_simTryKeyC hk (uOk_uC hk) B r (key_bounds _ _) hBK hr hq hcount
    v.1 f rh states ready
  have encodedLaw := congrArg (PMF.map (fun w => (mpkEncAt d (t+1)).enc v.1 ++ w)) law
  simp only [PMF.map_comp,Function.comp_def] at encodedLaw
  rw [encodedLaw]
  change _ = (if h : ∃ G, predicateWord hS (t+1) G = predicateWord hS (t+1) F then _ else _)
  rw [dite_eq_left valid,same]
  unfold redKeyLaw
  exact congrArg (fun kb : KeyBoxes d =>
    (keyLaw (S := setting d) kb.Big kb.Small kb.hBig gadDec (helperMap d) v.1 f
      (simTrap (helperMap d) v.1 f rh)).map (fun o =>
        (mpkEncAt d (t+1)).enc v.1 ++ (keyEnc d).enc (keyOfOutput o)))
    (keyBox_def (address S) (t+1)).symm

/-- The physical sampler and VM tail for a simulated key, including candidate decoding. -/
noncomputable def keySampler (d : Dims) (n B r : ℕ) : XProg 105 :=
  .seq (KeyMachine.sampleP (nPI d*d.N*B)) (compile
    (.seq (candidateC d B) (simTryKeyC d n (uC d) B r)))

theorem keySampler_wf (d : Dims) (n B r : ℕ) : (keySampler d n B r).WF :=
  ⟨KeyMachine.wf_sampleP _, wf_compile _ ⟨wf_candidateC d B,
    wf_simTryKeyC (uOk_uC d.hK) B r⟩⟩

/-- Once public evaluation and trapdoor rows are loaded, the compiled 105-tape program
samples its own coins, decodes the proposal and returns the exact game response. -/
theorem keySampler_law (S t : ℕ) (hS : 0 < S) (s : Raw (dim S t) (t+1))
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
    ∀ w : St, w 14 = (mpkEncAt d (t+1)).enc v.1 →
      w 8 = encL d.N d.K (matL (keyPK (helperMap d) v.1 f)) →
      w 16 = encL d.N d.K (rowsWord (fun q k => X q k)) →
      ((keySampler d (t+1) B r).law (MVM.enc d.N d.K w)).map (fun out => w 14 ++ out (tR 19)) =
        (rawSpec S t hS i).key s (predicateWord hS (t+1) F) := by
  intro d sec x v f rh X B r w hpub heval hrows
  let body := Code.seq (candidateC d B) (simTryKeyC d (t+1) (uC d) B r)
  have sample : (keySampler d (t+1) B r).law (MVM.enc d.N d.K w) =
      (uniformList (nPI d*d.N*B)).map (fun cs => MVM.enc d.N d.K
        (exec d.N d.K body (Function.update w rCoin cs))) := by
    rw [keySampler,XProg.law_seq,KeyMachine.law_sampleP,PMF.bind_map]
    exact (congrArg (PMF.bind _) (funext fun cs =>
      law_compile d.N_pos d.K_pos body (Function.update w rCoin cs))).trans (PMF.bind_pure_comp _ _)
  let states (p : PIdxS d → Rg d) := Function.update (Function.update (Function.update w
    9 (encL d.N d.K (Enum.list.map p))) rB1 [false]) rZ (SigabaNeo.Lattices.Algo.encRM d.N d.K 0)
  have ready (p) : SimTryReady v.1 f (fun q k => X q k) p (states p) := by
    constructor <;> simp [states,hpub,heval,hrows] <;> rfl
  rw [sample,PMF.map_comp,← keyAttempt_law S t hS s i F states ready]
  apply PMF.map_congr_support
  intro cs hcs
  let base := Function.update w rCoin cs
  let loaded := exec d.N d.K (candidateC d B) base
  let p := coinDec d B cs
  have saved (j : Fin 64) (hj : j = 14 ∨ j = 8 ∨ j = 16) : loaded j = w j := by
    rcases hj with rfl|rfl|rfl <;> exact (exec_writes _ _ _ (candidateC_saved d B _ (by simp))).trans
      (Function.update_of_ne (by decide) _ _)
  obtain ⟨hBK,hr,hq,hcount⟩ := box_conditions (address S) (t+1)
  have hready : SimTryReady v.1 f (fun q k => X q k) p loaded :=
    ⟨(saved _ (by tauto)).trans hpub,(saved _ (by tauto)).trans heval,(saved _ (by tauto)).trans hrows,
      exec_candidateC d B hBK base cs (length_of_mem_support_uniformList hcs) (Function.update_self ..),
      (candidateC_templates d B base).1,(candidateC_templates d B base).2⟩
  have eqKey (l : St) (hl : SimTryReady v.1 f (fun q k => X q k) p l) :=
    exec_simTryKeyC_output d.hK (uOk_uC d.hK) B r (key_bounds _ _) hBK hr hq hcount v.1 f _ p l hl
  have eq := (eqKey loaded hready).trans (eqKey (states p) (ready p)).symm
  change w 14 ++ exec d.N d.K (simTryKeyC d (t+1) (uC d) B r) loaded 19 = _
  rw [hpub,eq]

/-- Malformed queries have the same empty response for every sampled state and instance. -/
theorem key_invalid (S t : ℕ) (hS : 0 < S) (s : Raw (dim S t) (t+1))
    (i : CInst (dim S t)) (w : List Bool) (hw : ¬ ∃ F, predicateWord hS (t+1) F = w) :
    (rawSpec S t hS i).key s w = PMF.pure [] := by
  classical
  change (if h : ∃ F, predicateWord hS (t+1) F = w then _ else _) = _
  rw [dite_eq_right hw]

end AdvancedEncryption.ExpLUT.LayerFamily.ReductionSetup
