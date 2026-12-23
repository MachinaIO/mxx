import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerKeyInterface
import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerCheckedMachine

namespace AdvancedEncryption.ExpLUT.LayerFamily

open SigabaNeo SigabaNeo.Encode SigabaNeo.Lattices SigabaNeo.Tape Cslib
open PE PE.BranchingProgram Prog

/-- The framed length of a KeyGen call on a canonical predicate at a positive index. -/
noncomputable def keyInputLength (D : Dims) (S t : ℕ) (pw : List Bool) :=
  2*(pw.length + codecSize (mskEncAt D (t+1)) + (t*2^address S*address S + 2^address S)) + 3

private theorem input_length (D : Dims) {S t : ℕ} (hS : 0 < S) (F : Growing.Program S (t+1))
    (msk : MSK (setting D) (Wb D) (Jh D) (Fin (t+1))) (pw : List Bool) :
    (encodeTuple [pw, (mskEncAt D (t+1)).enc msk, matrixTableWord hS F]).length =
      keyInputLength D S t pw := by
  have hm := (mskEncAt D (t+1)).length msk
  simp only [Tape.Prog.encodeTuple_cons, Tape.Prog.encodeTuple_nil, List.length_append,
    Tape.Prog.length_frame, List.length_nil, matrixTableWord_length, keyInputLength, codecSize, hm]
  omega

theorem box_conditions (b n : ℕ) :
    let D := dimensions b n
    let B := boxBits b n
    B ≤ D.K ∧ 2*acceptRadius b n < 2^B ∧ 2^(B+1) ≤ D.q ∧ 2*(D.K-B) < D.q := by
  dsimp only
  let B := boxBits b n
  let K := modulusBits b n
  have hu := base_le b n
  have pos : 0 < B := by dsimp [B,boxBits]; nlinarith
  have gap : B+2 < K := by dsimp [K,B,boxBits,modulusBits]; nlinarith
  have splitB : 2^B = 2^(B-1)*2 := by conv_lhs => rw [← Nat.sub_add_cancel (show 1 ≤ B by omega), pow_succ]
  have pp := Nat.one_le_two_pow (n := B-1)
  change B ≤ K ∧ 2*acceptRadius b n < 2^B ∧ 2^(B+1) ≤ 2^K-1 ∧ 2*(K-B) < 2^K-1
  have rad : acceptRadius b n ≤ 2^(B-1)-1 := Nat.sub_le _ _
  have cap := Nat.pow_lt_pow_right (by decide : 1 < 2) (show B+1 < K by omega)
  have many : ∀ k : ℕ, 3 ≤ k → 2*k+1 < 2^k := by
    intro k h
    induction k, h using Nat.le_induction with
    | base => decide
    | succ k _ ih => rw [pow_succ]; omega
  have := many K (by omega)
  omega

/-- A finite-clock KeyGen machine for the indexed table encoding. -/
noncomputable def keyMachine (S : ℕ) (hS : 0 < S) (t : ℕ) : Machine :=
  let b := address S
  let n := t+1
  let D := dimensions b n
  let pw := paramsWord (Growing.univ S hS n) (linearUseParams n)
  TableFormat.checkedMachine hS t (keyInputLength D S t pw)
    (KeyMachine.framed D S t (boxBits b n) (acceptRadius b n))

theorem key_clock_contains (S : ℕ) (hS : 0 < S) (t : ℕ) :
    let b := address S
    let n := t+1
    let D := dimensions b n
    let pw := paramsWord (Growing.univ S hS n) (linearUseParams n)
    (KeyMachine.framed D S t (boxBits b n) (acceptRadius b n)).timeBoundT
      (inputBound 0 (keyInputLength D S t pw)) ≤ (keyMachine S hS t).time :=
  TableFormat.checked_clock ..

/-- Noncanonical predicate queries yield a fixed answer for every secret key. -/
theorem key_invalid {S t : ℕ} (hS : 0 < S) (w : List Bool)
    (bad : ¬ ∃ F : Growing.Program S (t+1), matrixTableWord hS F = w) (msk : List Bool) :
    let pw := paramsWord (Growing.univ S hS (t+1)) (linearUseParams (t+1))
    (keyMachine S hS t).run (encodeTuple [pw,msk,w]) = PMF.pure [] := by
  intro pw
  let x := encodeTuple [pw,msk,w]
  let L := keyInputLength (dimensions (address S) (t+1)) S t pw
  rw [keyMachine,TableFormat.checked_run _ _ _ _ (KeyMachine.framed_wf ..)]
  apply ite_eq_left
  by_cases fit : x.length ≤ L
  · rw [List.take_of_length_le (fit.trans (Nat.le_succ L)),TableFormat.inspect_query _ _ _ _ _ _ fit,
        ite_eq_right (bad ∘ (TableFormat.valid_iff hS t w).mp)]
  · exact TableFormat.inspect_long hS t L (x.take (L+1)) (by simp [List.length_take]; omega)

set_option maxRecDepth 8192 in
set_option backward.isDefEq.respectTransparency false in
set_option backward.isDefEq.respectTransparency.types false in
/-- On the primitive's framed inputs, the machine returns the public key and one sampled
key with exactly the scheme's box-rejection law, including its abort output. -/
theorem key_run {S t : ℕ} (hS : 0 < S) (F : Growing.Program S (t+1)) :
    let n := t+1
    let b := address S
    let D := dimensions b n
    let kb := keyBox b n
    let pw := paramsWord (Growing.univ S hS n) (linearUseParams n)
    ∀ msk : MSK (setting D) (Wb D) (Jh D) (Fin n),
      (keyMachine S hS t).run (encodeTuple [pw, (mskEncAt D n).enc msk, matrixTableWord hS F]) =
        (keyGenLaw (S := setting D) kb.Big kb.Small kb.hBig gadDec (helperMap D) msk
          (GrowingBP.program hS F)).map (fun k =>
          encodeTuple [(mpkEncAt D n).enc msk.mpk ++ (keyEnc D).enc k]) := by
  intro n b D kb pw msk
  obtain ⟨hBK,hr,hq,hcount⟩ := box_conditions b n
  have len := input_length D hS F msk pw
  have valid := (TableFormat.valid_iff hS t _).mpr ⟨F,rfl⟩
  rw [keyMachine, TableFormat.checked_run _ _ _ _ (KeyMachine.framed_wf D S t _ _),
    List.take_of_length_le (len.le.trans (Nat.le_succ _))]
  dsimp only
  rw [TableFormat.inspect_query hS t _ _ _ _ len.le,
    ite_eq_left valid, ite_eq_right (by decide : [true] ≠ []),
    KeyMachine.law_framed D hS F rfl (table_fits_modulus b n) _ _ (key_bounds b n)
      hBK hr hq hcount msk pw, PMF.map_comp]
  exact congrArg (fun boxes : KeyBoxes D =>
    (keyGenLaw (S := setting D) boxes.Big boxes.Small boxes.hBig gadDec (helperMap D) msk
      (GrowingBP.program hS F)).map (fun k =>
        encodeTuple [(mpkEncAt D n).enc msk.mpk ++ (keyEnc D).enc k])) (keyBox_def b n).symm

end AdvancedEncryption.ExpLUT.LayerFamily
