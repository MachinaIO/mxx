import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerCipherWellFormed
import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerKeyGen
import SigabaNeoStd.Machines.Prog.FrameIO
import SigabaNeoStd.Machines.Prog.DetX

namespace AdvancedEncryption.ExpLUT.LayerFamily.Address

open SigabaNeo SigabaNeo.Tape SigabaNeo.Tape.RingVM SigabaNeo.Lattices SigabaNeo.Lattices.Algo
  SigabaNeo.Encode AdvancedEncryption.ExpLUT.Prog AdvancedEncryption.PE.BranchingProgram Matrix
  AdvancedEncryption.PE.TapeBanks Tape.Prog

/-- `unfrP` from the input tape `351` into `d` (scratch `347`, `348`). -/
def uI (d : Fin 352) : Fin 4 → Fin 352 := ![351, d, 347, 348]

theorem run_unfrI {d : Fin 352} (hu : Function.Injective (uI d)) (s : Store 352)
    (u r : List Bool) (h : s 351 = Turing.MultiTapeTM.frame u ++ r) (h348 : s 348 = []) :
    run (Prog.map (uI d) unfrP) s =
      Function.update (Function.update (Function.update s 351 r) d (s d ++ u)) 347 [] := by
  rw [run_map hu, run_unfrP (s ∘ uI d) u r h h348, extend_update hu, extend_update hu,
    extend_update hu, extend_comp_self]
  rfl

/-- **Parsing** `encodeTuple [pw, sk, C, ct]`: `pw` dropped, `sk`, `C`, `ct` appended to the
physical tapes `123`, `120`, `124`. -/
def parseD : Tape.Prog 352 :=
  Prog.map (uI 349) unfrP ⨾ Prog.map (uI 123) unfrP ⨾ Prog.map (uI 120) unfrP ⨾
    Prog.map (uI 124) unfrP ⨾ clr 349

theorem run_parseD (s : Store 352) (p a b e : List Bool)
    (h351 : s 351 = SigabaNeo.encodeTuple [p, a, b, e]) (h348 : s 348 = []) (h349 : s 349 = []) :
    run parseD s = Function.update (Function.update (Function.update (Function.update
      (Function.update s 351 []) 123 (s 123 ++ a)) 120 (s 120 ++ b))
      124 (s 124 ++ e)) 347 [] := by
  have e4 : SigabaNeo.encodeTuple [p, a, b, e] = Turing.MultiTapeTM.frame p ++
      (Turing.MultiTapeTM.frame a ++ (Turing.MultiTapeTM.frame b ++
        (Turing.MultiTapeTM.frame e ++ []))) := by
    simp [encodeTuple_cons, encodeTuple_nil]
  simp only [parseD, run_seq, run_clear]
  rw [run_unfrI (d := 349) (by decide) _ p _ (by rw [h351, e4]) h348]
  rw [run_unfrI (d := 123) (by decide) _ a (Turing.MultiTapeTM.frame b ++ (Turing.MultiTapeTM.frame e ++ []))
    (by simp [Function.update_apply, Fin.ext_iff]) (by simp [Function.update_apply, Fin.ext_iff, h348])]
  rw [run_unfrI (d := 120) (by decide) _ b (Turing.MultiTapeTM.frame e ++ []) (by simp [Function.update_apply, Fin.ext_iff]) (by simp [Function.update_apply, Fin.ext_iff, h348])]
  rw [run_unfrI (d := 124) (by decide) _ e [] (by simp [Function.update_apply, Fin.ext_iff]) (by simp [Function.update_apply, Fin.ext_iff, h348])]
  funext t
  simp only [Function.update_apply]
  by_cases h1 : t = 347
  · simp [h1]
  by_cases h2 : t = 124
  · subst h2; simp
  by_cases h3 : t = 351
  · subst h3; simp
  by_cases h4 : t = 120
  · subst h4; simp
  by_cases h5 : t = 123
  · subst h5; simp
  by_cases h6 : t = 349
  · subst h6; simp [h349]
  simp only [h1, h2, h3, h4, h5, h6, if_false]

private theorem parser_ok : parseD.WF ∧ parseD.CoinFree := by
  unfold parseD
  have h (d : Fin 352) (hd : Function.Injective (uI d)) :=
    wf_coinFree_map (uI d) hd (show unfrP.WF ∧ unfrP.CoinFree from ⟨wf_unfrP,coinFree_unfrP⟩)
  exact wf_coinFree_seq (h 349 (by decide)) (wf_coinFree_seq (h 123 (by decide))
    (wf_coinFree_seq (h 120 (by decide)) (wf_coinFree_seq (h 124 (by decide)) ⟨trivial,rfl⟩)))

def outputBit : Tape.Prog 352 := .ifBit (Fin.castAdd 105 (tWd 179))
  (putW 0 (encodeTuple [[true]])) (putW 0 (encodeTuple [[false]]))

private theorem output_ok : outputBit.WF ∧ outputBit.CoinFree :=
  ⟨⟨wf_putW ..,wf_putW ..⟩,Bool.and_eq_true_iff.mpr ⟨coinFree_putW ..,coinFree_putW ..⟩⟩

noncomputable def framedDec (D : Dims) (bits t : ℕ) : Tape.Prog 352 :=
  .seq parseD (.seq (decryptWords D bits t) outputBit)

private theorem framed_ok (D : Dims) (bits t : ℕ) :
    (framedDec D bits t).WF ∧ (framedDec D bits t).CoinFree :=
  wf_coinFree_seq parser_ok (wf_coinFree_seq (decryptWords_properties ..) output_ok)

theorem framed_run (D : Dims) {S t : ℕ} (hS : 0 < S) (F : Growing.Program S (t+1))
    (mpk : MPK (setting D) (Wb D) (Jh D) (Fin (t+1))) (k : Keyt D)
    (ct : Ciphertext (setting D) (Wb D) (Jh D) (Fin (t+1))) (pw : List Bool)
    (hb : D.b = address S) :
    let sk := (mpkEncAt D (t+1)).enc mpk ++ (keyEnc D).enc k
    let cw := (ctEncAt D (t+1)).enc ct
    let input := encodeTuple [pw,sk,matrixTableWord hS F,cw]
    (framedDec D (address S) t).run (inputStore 351 input) 0 =
      encodeTuple [[Prog.decodeBit D (decryptRaw (helperMap D) mpk (GrowingBP.program hS F) k ct)]] := by
  intro sk cw input
  let s := inputStore (351 : Fin 352) input
  let v := parseD.run s
  have parsed := run_parseD s pw sk (matrixTableWord hS F) cw (by simp [s,inputStore,input])
    (by simp [s,inputStore]) (by simp [s,inputStore])
  let l : Store 247 := v ∘ Fin.castAdd 105
  let r : Store 105 := v ∘ Fin.natAdd 247
  have split : v = banks l r := by
    funext a
    refine Fin.addCases (motive := fun i => v i = banks l r i) (fun i => ?_) (fun i => ?_) a
    · simp [banks,l]
    · simp [banks,r,Fin.addCases_right]
  have field (i : Fin 247) : l i = parseD.run s (Fin.castAdd 105 i) := rfl
  have val := decryptWords_run D hS F hb D.hb mpk k ct l r
    (by rw [field,parsed]; simp [s,inputStore,tWd,Fin.ext_iff])
    (by rw [field,parsed]; simp [s,inputStore,tWd,Fin.ext_iff,sk])
    (by rw [field,parsed]; simp [s,inputStore,tWd,Fin.ext_iff,cw])
  change outputBit.run ((decryptWords D (address S) t).run v) 0 = _
  rw [split,outputBit,run_ifBit,val]
  cases Prog.decodeBit D (decryptRaw (helperMap D) mpk (GrowingBP.program hS F) k ct) <;>
    simp [Tape.hd,run_putW]

noncomputable def inputLength (D : Dims) (S t : ℕ) (pw : List Bool) :=
  2*(pw.length + codecSize (mpkEncAt D (t+1)) + codecSize (keyEnc D) +
    t*2^address S*address S + 2^address S + codecSize (ctEncAt D (t+1))) + 4

noncomputable def machine (S : ℕ) (hS : 0 < S) (t : ℕ) : Machine :=
  let n := t+1
  let D := dimensions (address S) n
  let pw := PE.paramsWord (Growing.univ S hS n) (linearUseParams n)
  (framedDec D (address S) t).toMachineT 351 0 (inputLength D S t pw)

theorem deterministic (S : ℕ) (hS : 0 < S) (t : ℕ) : (machine S hS t).Deterministic :=
  deterministic_ofPTM (((coinIndep_ofDeterministic _).seq
    (Tape.Prog.coinIndep_compile _ (framed_ok ..).2)).seq (coinIndep_ofDeterministic _)) _

/-- The clocked decryption machine on the harness's four-field input returns
the framed mathematical decryption bit for every positive layer count. -/
theorem machine_run {S t : ℕ} (hS : 0 < S) (F : Growing.Program S (t+1)) :
    let D := dimensions (address S) (t+1)
    let pw := PE.paramsWord (Growing.univ S hS (t+1)) (linearUseParams (t+1))
    ∀ (mpk : MPK (setting D) (Wb D) (Jh D) (Fin (t+1))) (k : Keyt D)
      (ct : Ciphertext (setting D) (Wb D) (Jh D) (Fin (t+1))),
      (machine S hS t).run (encodeTuple [pw,(mpkEncAt D (t+1)).enc mpk ++ (keyEnc D).enc k,
        matrixTableWord hS F,(ctEncAt D (t+1)).enc ct]) =
        PMF.pure (encodeTuple [[Prog.decodeBit D (decryptRaw (helperMap D) mpk (GrowingBP.program hS F) k ct)]]) := by
  intro D pw mpk k ct
  let inp := encodeTuple [pw,(mpkEncAt D (t+1)).enc mpk ++ (keyEnc D).enc k,
    matrixTableWord hS F,(ctEncAt D (t+1)).enc ct]
  have len : inp.length ≤ inputLength D S t pw := by
    simp only [inp,inputLength,encodeTuple_cons,encodeTuple_nil,List.length_append,
      length_frame,List.length_nil,matrixTableWord_length,FixedEnc.length,codecSize]; omega
  change ((framedDec D (address S) t).toMachineT 351 0 _).run inp = _
  rw [run_toMachineT _ (framed_ok ..).1 _ _ _ _ len,law_eq_run_of_coinFree _ (framed_ok ..).2,
    PMF.pure_map]
  exact congrArg PMF.pure (framed_run D hS F mpk k ct pw rfl)

end AdvancedEncryption.ExpLUT.LayerFamily.Address
