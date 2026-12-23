import MxxImplPEExpLUT.Core.ExpLUT.Prog.LayerReady
import MxxImplPEExpLUT.Core.ExpLUT.Prog.EncComplete

namespace AdvancedEncryption.ExpLUT.Prog.EncW.Layer

open SigabaNeo SigabaNeo.Encode SigabaNeo.Lattices SigabaNeo.Lattices.Algo
  SigabaNeo.Lattices.Algo.NegaG SigabaNeo.Tape SigabaNeo.Tape.Prog Matrix
open PE.BranchingProgram

variable (D : Dims) (states : ℕ) {t : ℕ} (mpk : MPK (setting D) (Wb D) (Jh D) (Fin (t+1))) (x : Growing.Attribute (t+1)) (μ : Bool)
  (r : EncCoins (setting D) (Wb D) (Jh D) (Fin (t+1)))


theorem tailInput_output {S : Store 104} {mpk : MPK (setting D) (Wb D) (Jh D) (Fin (t+1))} {x : Growing.Attribute (t+1)} {μ : Bool}
    {r : EncCoins (setting D) (Wb D) (Jh D) (Fin (t+1))} (h : TailInput D states S mpk x μ r) (o : List Bool) :
    TailInput D states (Function.update S 0 o) mpk x μ r := by
  constructor
  case rotation => simpa only [τT_output] using h.rotation
  all_goals simp [h.secret, h.one, h.message, h.zero, h.entries, h.positions,
    h.xBot, h.xDig, h.aBot, h.aDig, h.aCopy, h.eBot, h.eDig, h.matrices, h.errors,
    h.initialMatrix, h.initialError, h.messageVector, h.messageError]

noncomputable def bWord (ct : Ciphertext (setting D) (Wb D) (Jh D) (Fin (t+1))) : List Bool :=
  (vecE D (BCol (Wb D) D.K)).enc ct.b
noncomputable def hWord (ct : Ciphertext (setting D) (Wb D) (Jh D) (Fin (t+1))) : List Bool :=
  (FixedEnc.fun (α := Jh D) (vecE D (Col D.K))).enc ct.h
noncomputable def aWord (ct : Ciphertext (setting D) (Wb D) (Jh D) (Fin (t+1))) : List Bool :=
  (FixedEnc.fun (α := Fin D.b) (FixedEnc.fun (α := Dig D.K) (vecE D (Col D.K)))).enc ct.caut

theorem length_bWord (ct : Ciphertext (setting D) (Wb D) (Jh D) (Fin (t+1))) : (bWord D ct).length =
    (Enum.list (α := BCol (Wb D) D.K)).length * (D.N * D.K) :=
  (vecE D (BCol (Wb D) D.K)).length ct.b

theorem length_hWord (ct : Ciphertext (setting D) (Wb D) (Jh D) (Fin (t+1))) : (hWord D ct).length =
    D.b * (2 * ((D.K + D.K) * (D.N * D.K))) := by
  rw [hWord, (FixedEnc.fun (α := Jh D) (vecE D (Col D.K))).length ct.h]
  simp only [Jh, Enum.length_prod, len_fin]
  ring

theorem length_aWord (ct : Ciphertext (setting D) (Wb D) (Jh D) (Fin (t+1))) : (aWord D ct).length =
    D.b * ((D.K + D.K + (D.K + D.K)) * (D.K * ((D.K + D.K) * (D.N * D.K)))) := by
  rw [aWord, (FixedEnc.fun (α := Fin D.b)
    (FixedEnc.fun (α := Dig D.K) (vecE D (Col D.K)))).length ct.caut]
  simp only [Dig, Enum.length_prod, len_fin]
  ring

theorem run_ready_b (o : List Bool) :
    mrowP.run (Function.update (readyCore D states mpk x μ r ∘ bSlot) 0 o) 0 =
      shiftAppend o (bWord D (encrypt (helperMap D) states (half D) mpk (fun i => (x i).val) (msgR D μ) r)) := by
  obtain ⟨hs, hy, hz, hB, hE⟩ := ready_bData D states mpk x μ r
  have hr := run_bPhase_ciphertext D states _ ((ready_bOK D states mpk x μ r).output o) mpk x μ r [] []
    (by simpa using hs) (by simpa using hy) (by simpa using hz)
    (by simpa using hB) (by simpa using hE)
  rw [hr]
  simp only [Function.update_self, Function.update_of_ne (by decide : (0 : Fin 66) ≠ 4), Function.update_of_ne (by decide : (0 : Fin 66) ≠ 5), shiftAppend, length_bWord]
  rfl

theorem run_ready_helper (hb : 0 < D.b) (o : List Bool)
    (ho : (hWord D (encrypt (helperMap D) states (half D) mpk (fun i => (x i).val) (msgR D μ) r)).length ≤ o.length) :
    (helperPairsP D 0 D.b).run (Function.update (readyCore D states mpk x μ r ∘ helperSlot) 0 o) 0 =
      shiftAppend o (hWord D (encrypt (helperMap D) states (half D) mpk (fun i => (x i).val) (msgR D μ) r)) := by
  obtain ⟨hs, h1, hg, h5, h6, hH, hE⟩ := ready_helperData D states mpk x μ r
  have hr := run_helperPairsP_ciphertext D states _ ((ready_helperOK D states mpk x μ r).output o) hb mpk x μ r
    (by simpa using hs) (by simpa using h1) (by simpa using hg) (by simpa using h5)
    (by simpa using h6) (by simpa using hH) (by simpa using hE)
    (by simpa only [Function.update_self, length_hWord] using ho)
  rw [hr]
  simp only [helperState, Function.update_self, Function.update_of_ne (by decide : (0 : Fin 69) ≠ 2), Function.update_of_ne (by decide : (0 : Fin 69) ≠ 3), shiftAppend, length_hWord]
  rfl

theorem run_ready_aut (hb : 0 < D.b) (o : List Bool)
    (ho : (aWord D (encrypt (helperMap D) states (half D) mpk (fun i => (x i).val) (msgR D μ) r)).length ≤ o.length) :
    (autBlocksP D 0 D.b).run (Function.update (readyCore D states mpk x μ r ∘ autSlot) 0 o) 0 =
      shiftAppend o (aWord D (encrypt (helperMap D) states (half D) mpk (fun i => (x i).val) (msgR D μ) r)) := by
  obtain ⟨hs, h1, hg, h7, h8, hH, hEh, hA, hE⟩ := ready_autData D states mpk x μ r
  have hr := run_autBlocksP_ciphertext D states _ ((ready_autOK D states mpk x μ r).output o) hb mpk x μ r
    (by simpa using hs) (by simpa using h1) (by simpa using hg) (by simpa using h7)
    (by simpa using h8) (by simpa using hH) (by simpa using hEh)
    (by simpa using hA) (by simpa using hE)
    (by simpa only [Function.update_self, length_aWord] using ho)
  rw [hr]
  simp only [autState, Function.update_self, Function.update_of_ne (by decide : (0 : Fin 85) ≠ 2), Function.update_of_ne (by decide : (0 : Fin 85) ≠ 3), Function.update_of_ne (by decide : (0 : Fin 85) ≠ 4), Function.update_of_ne (by decide : (0 : Fin 85) ≠ 5), shiftAppend, length_aWord]
  rfl



theorem run_ready_tail (hN : 2 ≤ D.N) (hw : states * 128 ≤ 2 * D.N) (o : List Bool)
    (ho : (tailWord D (encrypt (helperMap D) states (half D) mpk (fun i => (x i).val) (msgR D μ) r)).length ≤ o.length) :
    tailP.run (Function.update (readyCore D states mpk x μ r ∘ tailSlot) 0 o) 0 =
      shiftAppend o (tailWord D (encrypt (helperMap D) states (half D) mpk (fun i => (x i).val) (msgR D μ) r)) := by
  let ct := encrypt (helperMap D) states (half D) mpk (fun i => (x i).val) (msgR D μ) r
  have hbot : ((FixedEnc.fun (α := (Fin (t+1))) (vecE D (Col D.K))).enc ct.cinBot).length =
      (t+1) * ((D.K + D.K) * (D.N * D.K)) := by
    simpa only [len_fin, length_col] using
      (FixedEnc.fun (α := (Fin (t+1))) (vecE D (Col D.K))).length ct.cinBot
  have hdig : ((FixedEnc.fun (α := (Fin (t+1)))
      (FixedEnc.fun (α := Dig D.K) (vecE D (Col D.K)))).enc ct.cin).length =
      (t+1) * ((D.K + D.K + (D.K + D.K)) * (D.K * ((D.K + D.K) * (D.N * D.K)))) := by
    rw [(FixedEnc.fun (α := (Fin (t+1)))
      (FixedEnc.fun (α := Dig D.K) (vecE D (Col D.K)))).length ct.cin]
    simp only [Dig, Col, Enum.length_prod, len_fin]
    ring
  have hcap := ho
  change (tailWord D ct).length ≤ o.length at hcap
  simp only [tailWord, List.length_append] at hcap
  rw [hbot, hdig] at hcap
  exact run_tailP_word D states _ (tailOK_output (ready_tailOK D states mpk x μ r) o) mpk x μ r
    (tailInput_output D states (ready_tailData D states mpk x μ r) o) hN hw
    (by simp only [Function.update_self]; omega)
    (by simp only [Function.update_self]; omega)
    (by simpa only [Function.update_self] using ho)

private theorem shift_length (o w : List Bool) : (shiftAppend o w).length = o.length :=
  EncW.length_shiftAppend o w

private theorem shift_comp (o a b : List Bool) :
    shiftAppend (shiftAppend o a) b = shiftAppend o (a++b) := EncW.shiftAppend_comp_any o a b

theorem ctEnc_four_parts (ct : Ciphertext (setting D) (Wb D) (Jh D) (Fin (t+1))) : (ctEncAt D (t+1)).enc ct =
    ((bWord D ct ++ hWord D ct) ++ aWord D ct) ++ tailWord D ct := by
  rw [ctEnc_prefix_tail]
  rfl

/-- The concrete core returns the scheme ciphertext from its actual initialized store. -/
theorem run_encCoreP_ciphertext (hb : 0 < D.b) (hN : 2 ≤ D.N)
    (hw : states * 128 ≤ 2 * D.N) :
    (encCoreP D).run (readyCore D states mpk x μ r) 0 =
      (ctEncAt D (t+1)).enc (encrypt (helperMap D) states (half D) mpk (fun i => (x i).val) (msgR D μ) r) := by
  let ct := encrypt (helperMap D) states (half D) mpk (fun i => (x i).val) (msgR D μ) r
  let S := readyCore D states mpk x μ r
  let o := S 0
  have ho : o.length = ((ctEncAt D (t+1)).enc ct).length := by
    rw [show o = readyCore D states mpk x μ r 0 from rfl, ready_output, List.length_replicate,
      (ctEncAt D (t+1)).length ct]
    rfl
  have hparts := ho
  rw [ctEnc_four_parts D ct] at hparts
  simp only [List.length_append] at hparts
  have hH : (hWord D ct).length ≤ o.length := by omega
  have hA : (aWord D ct).length ≤ o.length := by omega
  have hT : (tailWord D ct).length ≤ o.length := by omega
  have hbRun : mrowP.run (S ∘ bSlot) 0 = shiftAppend o (bWord D ct) := by
    have hh := run_ready_b D states mpk x μ r o
    have he : Function.update (S ∘ bSlot) 0 o = S ∘ bSlot := EncW.update_bView S
    change mrowP.run (Function.update (S ∘ bSlot) 0 o) 0 = _ at hh
    rw [he] at hh
    exact hh
  rw [run_encCoreP_output D S, hbRun]
  dsimp only
  rw [run_ready_helper D states mpk x μ r hb _ (by simpa only [shift_length] using hH)]
  rw [run_ready_aut D states mpk x μ r hb _ (by simpa only [shift_length] using hA)]
  rw [run_ready_tail D states mpk x μ r hN hw _ (by simpa only [shift_length] using hT)]
  simp only [shift_comp, ← List.append_assoc]
  rw [← ctEnc_four_parts D ct]
  change (o ++ (ctEncAt D (t+1)).enc ct).drop ((ctEncAt D (t+1)).enc ct).length = _
  rw [← ho, List.drop_left]

/-- Actual encoded public/coin input words produce the exact serialized ciphertext. -/
noncomputable def initializedCoreP (D : Dims) (layers states : ℕ) : SigabaNeo.Tape.Prog 326 :=
  .seq (encInitP D layers states) (Prog.map coreTape (encCoreP D))

theorem run_initializedCoreP_ciphertext (hb : 0 < D.b) (hN : 2 ≤ D.N)
    (hw : states * 128 ≤ 2 * D.N) :
    (initializedCoreP D (t+1) states).run (encStart (encCoinWord D (t+1) r)
      ((mpkEncAt D (t+1)).enc mpk ++ (Growing.encAttribute (t+1) x ++ [μ]))) 0 =
      (ctEncAt D (t+1)).enc (encrypt (helperMap D) states (half D) mpk (fun i => (x i).val) (msgR D μ) r) := by
  rw [initializedCoreP, Prog.run_seq, run_encInitP_start, run_map coreTape_inj]
  change Function.extend coreTape _ _ (coreTape 0) = _
  rw [coreTape_inj.extend_apply]
  exact run_encCoreP_ciphertext D states mpk x μ r hb hN hw

end AdvancedEncryption.ExpLUT.Prog.EncW.Layer
