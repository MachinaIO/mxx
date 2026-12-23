import MxxImplPEExpLUT.Core.ExpLUT.Prog.LayerEncryption
import MxxImplPEExpLUT.Core.ExpLUT.Prog.EncMachine

namespace AdvancedEncryption.ExpLUT.Prog.EncW.Layer

open SigabaNeo SigabaNeo.Encode SigabaNeo.Lattices SigabaNeo.Lattices.Algo
  SigabaNeo.Lattices.Algo.NegaG SigabaNeo.Tape Matrix Cslib Cslib.Probability
open PE.BranchingProgram

open EncIO SigabaNeo.Tape.Prog SigabaNeo.Tape.XProg AdvancedEncryption.RingBTVW.Prog

variable (D : Dims) (t states : ℕ)

theorem wf_initializedCoreP : (initializedCoreP D (t+1) states).WF :=
  ⟨wf_encInitP D (t+1) states, (wf_encCoreP D).map coreTape_inj⟩

theorem coinFree_initializedCoreP : (initializedCoreP D (t+1) states).CoinFree := by
  simp only [initializedCoreP, Prog.CoinFree, Prog.coinFreeB, Bool.and_eq_true]
  exact ⟨coinFree_encInitP D (t+1) states, coinFree_mapP coreTape (coinFree_encCoreP D)⟩

noncomputable def prepare (η L e : ℕ) : XProg 105 :=
  seq (prog EncIO.parse) (frame sampleFrame (encCoinsP D (t+1) η L e))

/-- The exact distribution at the entrance to the deterministic encryption VM. -/
theorem law_prepare {η L e : ℕ} (hL : 1 ≤ L) (hLK : L ≤ D.K)
    (hη : η + 1 ≤ 2 ^ (L - 1)) (he : e < D.K) (pw mpk x μ : List Bool) :
    (prepare D t η L e).law (inputStore 0 (encodeTuple [pw, mpk, x, μ])) =
      (encCoinsLaw (setting D) (Wb D) (Jh D) (Fin (t+1))
        (cbdR D η) (cbdR D η) (floodR D e)).map
          (fun r ↦ io2 (R := 103) (encCoinWord D (t+1) r) (mpk ++ (x ++ μ)) []) := by
  rw [prepare, XProg.law_seq, XProg.law_prog, Prog.law_eq_run_of_coinFree _ EncIO.coinFree_parse, EncIO.run_parse, PMF.pure_bind]
  have ha := appendLaw_frame sampleFrame (appendLaw_encCoinsP D (t+1) hL hLK hη he)
  rw [ha _ (by simp [P5, P3, io2, sampleFrame]), PMF.map_comp]
  congr 1
  funext r t
  by_cases ht : t = 0
  · subst ht; simp [io2, sampleFrame]
  · simp [io2, sampleFrame, ht]

theorem wf_prepare (η L e : ℕ) : (prepare D t η L e).WF :=
  ⟨EncIO.wf_parse, wf_encCoinsP D (t+1) η L e⟩

/-- Deterministic encryption returns only the ciphertext on tape zero. -/
noncomputable def cleanCoreP : SigabaNeo.Tape.Prog 326 :=
  .seq (initializedCoreP D (t+1) states) eraseNonoutput

theorem run_cleanCoreP (mpk : MPK (setting D) (Wb D) (Jh D) (Fin (t+1))) (x : Growing.Attribute (t+1)) (μ : Bool)
    (r : EncCoins (setting D) (Wb D) (Jh D) (Fin (t+1))) (hb : 0 < D.b) (hN : 2 ≤ D.N)
    (hw : states * 128 ≤ 2 * D.N) :
    (cleanCoreP D t states).run (encStart (encCoinWord D (t+1) r)
      ((mpkEncAt D (t+1)).enc mpk ++ (Growing.encAttribute (t+1) x ++ [μ]))) =
      inputStore 0 ((ctEncAt D (t+1)).enc (encrypt (helperMap D) states (half D) mpk (fun i => (x i).val) (msgR D μ) r)) := by
  rw [cleanCoreP, Prog.run_seq, run_eraseNonoutput, run_initializedCoreP_ciphertext D states mpk x μ r hb hN hw]

theorem wf_cleanCoreP : (cleanCoreP D t states).WF := ⟨wf_initializedCoreP D t states, wf_eraseP _⟩
theorem coinFree_cleanCoreP : (cleanCoreP D t states).CoinFree := by
  simp only [cleanCoreP, Prog.CoinFree, Prog.coinFreeB, Bool.and_eq_true]
  exact ⟨coinFree_initializedCoreP D t states, coinFree_eraseP _⟩

noncomputable def widePrepare (η L e : ℕ) : XProg 326 :=
  .frame prepareFrame (prepare D t η L e)

theorem law_widePrepare {η L e : ℕ} (hL : 1 ≤ L) (hLK : L ≤ D.K)
    (hη : η + 1 ≤ 2 ^ (L - 1)) (he : e < D.K) (pw mpk x μ : List Bool) :
    (widePrepare D t η L e).law (inputStore 0 (encodeTuple [pw, mpk, x, μ])) =
      (encCoinsLaw (setting D) (Wb D) (Jh D) (Fin (t+1)) (cbdR D η) (cbdR D η) (floodR D e)).map
        (fun r ↦ io2 (R := 324) (encCoinWord D (t+1) r) (mpk ++ (x ++ μ)) []) := by
  rw [widePrepare, XProg.law_frame, restrict_inputStore,
    law_prepare D t hL hLK hη he pw mpk x μ, PMF.map_comp]
  congr 1
  funext r
  exact embed_prepare_output _ _ _

noncomputable def coinLength : ℕ := D.N * D.K +
  (fixedSize (vecE D (BCol (Wb D) D.K)) +
    (fixedSize (matE D (Jh D) (Col D.K)) +
      (fixedSize (floodEnc D (t+1)) + D.N * D.K)))

def publicLength : ℕ := fixedSize (mpkEncAt D (t+1)) + (8*(t+1)+1)

theorem length_encCoinWord (r : EncCoins (setting D) (Wb D) (Jh D) (Fin (t+1))) :
    (encCoinWord D (t+1) r).length = coinLength D t := by
  simp only [encCoinWord, List.length_append,
    (vecE D (BCol (Wb D) D.K)).length r.eb, (matE D (Jh D) (Col D.K)).length r.eh,
    FixedEnc.length, coinLength, fixedSize]

theorem length_publicWord (mpk : MPK (setting D) (Wb D) (Jh D) (Fin (t+1))) (x : Growing.Attribute (t+1)) (μ : Bool) :
    ((mpkEncAt D (t+1)).enc mpk ++ (Growing.encAttribute (t+1) x ++ [μ])).length = publicLength D t := by
  simp only [List.length_append, FixedEnc.length, Growing.attribute_length, List.length_cons,
    List.length_nil, publicLength, fixedSize]

noncomputable def normalizeInputsP : SigabaNeo.Tape.Prog 326 :=
  .seq (trimP 321 323 (coinLength D t))
    (.seq (trimP 322 323 (publicLength D t)) (eraseP inputScratch))

theorem run_normalizeInputsP (S : Store 326) :
    (normalizeInputsP D t).run S = encStart (takeD (coinLength D t) (S 321))
      (takeD (publicLength D t) (S 322)) := by
  funext i
  simp only [normalizeInputsP, Prog.run_seq, run_eraseP,
    run_trimP (321 : Fin 326) 323 (by decide),
    run_trimP (322 : Fin 326) 323 (by decide), encStart]
  by_cases h1 : i = 321 <;> by_cases h2 : i = 322 <;>
    simp [inputScratch, sourceTape, h1, h2]

theorem run_normalizeInputsP_start (mpk : MPK (setting D) (Wb D) (Jh D) (Fin (t+1))) (x : Growing.Attribute (t+1)) (μ : Bool)
    (r : EncCoins (setting D) (Wb D) (Jh D) (Fin (t+1))) :
    (normalizeInputsP D t).run (encStart (encCoinWord D (t+1) r)
      ((mpkEncAt D (t+1)).enc mpk ++ (Growing.encAttribute (t+1) x ++ [μ]))) =
    encStart (encCoinWord D (t+1) r) ((mpkEncAt D (t+1)).enc mpk ++ (Growing.encAttribute (t+1) x ++ [μ])) := by
  rw [run_normalizeInputsP]
  simp [encStart, sourceTape, takeD_of_length' (length_encCoinWord D t r),
    takeD_of_length' (length_publicWord D t mpk x μ)]

theorem wf_normalizeInputsP : (normalizeInputsP D t).WF :=
  ⟨wf_trimP _ _ _, wf_trimP _ _ _, wf_eraseP _⟩

theorem coinFree_normalizeInputsP : (normalizeInputsP D t).CoinFree := by
  simp only [normalizeInputsP, Prog.CoinFree, Prog.coinFreeB, Bool.and_eq_true]
  exact ⟨coinFree_trimP _ _ _, coinFree_trimP _ _ _, coinFree_eraseP _⟩

/-- The complete randomized encryption program, with no abstract core parameter. -/
noncomputable def encryptionP (η L e : ℕ) : XProg 326 :=
  .seq (widePrepare D t η L e) (.prog (.seq relocateP (.seq (normalizeInputsP D t) (cleanCoreP D t states))))

theorem wf_encryptionP (η L e : ℕ) : (encryptionP D t states η L e).WF :=
  ⟨wf_prepare D t η L e, ⟨⟨trivial, trivial, trivial, trivial⟩,
    wf_normalizeInputsP D t, wf_cleanCoreP D t states⟩⟩

/-- Exact randomized encryption law, including parsing, sampling, execution, and cleanup. -/
theorem law_encryptionP {η L e : ℕ} (hL : 1 ≤ L) (hLK : L ≤ D.K)
    (hη : η + 1 ≤ 2 ^ (L - 1)) (he : e < D.K)
    (hb : 0 < D.b) (hN : 2 ≤ D.N) (hw : states * 128 ≤ 2 * D.N)
    (pw : List Bool) (mpk : MPK (setting D) (Wb D) (Jh D) (Fin (t+1))) (x : Growing.Attribute (t+1)) (μ : Bool) :
    (encryptionP D t states η L e).law (inputStore 0
      (encodeTuple [pw, (mpkEncAt D (t+1)).enc mpk, Growing.encAttribute (t+1) x, [μ]])) =
      (encCoinsLaw (setting D) (Wb D) (Jh D) (Fin (t+1)) (cbdR D η) (cbdR D η) (floodR D e)).map
        (fun r ↦ inputStore 0 ((ctEncAt D (t+1)).enc
          (encrypt (helperMap D) states (half D) mpk (fun i => (x i).val) (msgR D μ) r))) := by
  have hc : (Prog.seq relocateP (.seq (normalizeInputsP D t) (cleanCoreP D t states))).CoinFree := by
    simp only [Prog.CoinFree, Prog.coinFreeB, Bool.and_eq_true]
    exact ⟨rfl, coinFree_normalizeInputsP D t, coinFree_cleanCoreP D t states⟩
  rw [encryptionP, XProg.law_seq, law_widePrepare D t hL hLK hη he, PMF.bind_map]
  have hrun : ∀ r : EncCoins (setting D) (Wb D) (Jh D) (Fin (t+1)),
      (XProg.prog (.seq relocateP (.seq (normalizeInputsP D t) (cleanCoreP D t states)))).law
        (io2 (R := 324) (encCoinWord D (t+1) r) ((mpkEncAt D (t+1)).enc mpk ++ (Growing.encAttribute (t+1) x ++ [μ])) []) =
      PMF.pure (inputStore 0 ((ctEncAt D (t+1)).enc
        (encrypt (helperMap D) states (half D) mpk (fun i => (x i).val) (msgR D μ) r))) := by
    intro r
    rw [XProg.law_prog, Prog.law_eq_run_of_coinFree _ hc, Prog.run_seq,
      run_relocateP, Prog.run_seq, run_normalizeInputsP_start D t mpk x μ r,
      run_cleanCoreP D t states mpk x μ r hb hN hw]
  exact (congrArg (PMF.bind (encCoinsLaw (setting D) (Wb D) (Jh D) (Fin (t+1))
    (cbdR D η) (cbdR D η) (floodR D e))) (funext hrun)).trans (PMF.bind_pure_comp _ _)

noncomputable def encProgram (η L e : ℕ) : XProg 326 :=
  .seq (encryptionP D t states η L e) frameCiphertextP

theorem wf_encProgram (η L e : ℕ) : (encProgram D t states η L e).WF :=
  ⟨wf_encryptionP D t states η L e, wf_frameCiphertextP⟩

theorem law_encProgram {η L e : ℕ} (hL : 1 ≤ L) (hLK : L ≤ D.K)
    (hη : η + 1 ≤ 2 ^ (L - 1)) (he : e < D.K)
    (hb : 0 < D.b) (hN : 2 ≤ D.N) (hw : states * 128 ≤ 2 * D.N)
    (pw : List Bool) (mpk : MPK (setting D) (Wb D) (Jh D) (Fin (t+1))) (x : Growing.Attribute (t+1)) (μ : Bool) :
    (encProgram D t states η L e).law (inputStore 0
      (encodeTuple [pw, (mpkEncAt D (t+1)).enc mpk, Growing.encAttribute (t+1) x, [μ]])) =
      (encLaw (setting D) (Wb D) (Jh D) (Fin (t+1)) (cbdR D η) (cbdR D η) (floodR D e) (helperMap D) states (half D) mpk (fun i => (x i).val) (msgR D μ)).map
        (fun ct ↦ inputStore 0 (encodeTuple [(ctEncAt D (t+1)).enc ct])) := by
  rw [encProgram, XProg.law_seq, law_encryptionP D t states hL hLK hη he hb hN hw,
    PMF.bind_map]
  have hh := congrArg (PMF.bind (encCoinsLaw (setting D) (Wb D) (Jh D) (Fin (t+1))
    (cbdR D η) (cbdR D η) (floodR D e)))
      (funext fun r ↦ law_frameCiphertextP ((ctEncAt D (t+1)).enc
        (encrypt (helperMap D) states (half D) mpk (fun i => (x i).val) (msgR D μ) r)))
  rw [encLaw, PMF.map_comp]
  exact hh.trans (PMF.bind_pure_comp _ _)


/-- The public encryption machine is clocked on the entire framed input. -/
def inputLength (header : List Bool) :=
  (2*header.length+1) + (2*fixedSize (mpkEncAt D (t+1))+1) + (2*(8*(t+1))+1) + 3

noncomputable def encryptionMachine (header : List Bool) (η L e : ℕ) : Machine :=
  (encProgram D t states η L e).toMachineT 0 0 (inputLength D t header)

theorem encryption_run (header : List Bool) {η L e : ℕ} (hL : 1 ≤ L) (hLK : L ≤ D.K)
    (hη : η+1 ≤ 2^(L-1)) (he : e < D.K) (hb : 0 < D.b) (hN : 2 ≤ D.N)
    (hw : states*128 ≤ 2*D.N) (mpk : MPK (setting D) (Wb D) (Jh D) (Fin (t+1)))
    (x : Growing.Attribute (t+1)) (μ : Bool) :
    (encryptionMachine D t states header η L e).run
      (encodeTuple [header, (mpkEncAt D (t+1)).enc mpk, Growing.encAttribute (t+1) x, [μ]]) =
      (encLaw (setting D) (Wb D) (Jh D) (Fin (t+1)) (cbdR D η) (cbdR D η) (floodR D e) (helperMap D) states (half D) mpk
        (fun i => (x i).val) (msgR D μ)).map (fun ct => encodeTuple [(ctEncAt D (t+1)).enc ct]) := by
  rw [encryptionMachine, XProg.run_toMachineT _ (wf_encProgram D t states η L e) 0 0 _ _
    (by simp only [inputLength, fixedSize, encodeTuple_cons, encodeTuple_nil, List.length_append,
        length_frame, List.length_cons, List.length_nil, FixedEnc.length, Growing.attribute_length]; omega),
    law_encProgram D t states hL hLK hη he hb hN hw, PMF.map_comp]
  congr 1

end AdvancedEncryption.ExpLUT.Prog.EncW.Layer
