import MxxImplPEExpLUT.Core.ExpLUT.Prog.KeyEvalRead
/-! Load the master secret key codec into the actual KeyGen evaluator. -/
namespace AdvancedEncryption.ExpLUT.Prog
open SigabaNeo SigabaNeo.Encode SigabaNeo.Lattices SigabaNeo.Lattices.Algo
  SigabaNeo.Tape SigabaNeo.Tape.MVM Cslib Cslib.Probability Cslib.BitString

/-- The master secret key codec concatenates its public key and trapdoor. -/
theorem mskEnc_append_at (D : Dims) (n : ℕ) (msk : MSK (setting D) (Wb D) (Jh D) (Fin n)) :
    (mskEncAt D n).enc msk = (mpkEncAt D n).enc msk.mpk ++
      (matE D (Wb D) (Fin D.K)).enc msk.T := rfl

/-- Read the saved input MSK0 into MPK17 and trapdoor16. -/
noncomputable def keyInputAt (D : Dims) (n : ℕ) : Code :=
  .seq (.clr 6) <| .seq (bitsC 5 rB1 6) <|
  .seq (readFieldC 0 17 0 (codecSize (mpkEncAt D n)))
    (readFieldC 0 16 (codecSize (mpkEncAt D n)) (codecSize (matE D (Wb D) (Fin D.K))))

theorem wf_keyInputAt (D : Dims) (n : ℕ) : (keyInputAt D n).WFc :=
  ⟨trivial, by repeat constructor, wf_readFieldC _ _ _ _, wf_readFieldC _ _ _ _⟩

theorem keyInputAt_pred (D : Dims) (n : ℕ) : (keyInputAt D n).writes rCs = false := by
  simp [keyInputAt, bitsC, Code.writes,
    readFieldC_frame 0 17 _ _ rCs (by decide) (by decide) (by decide),
    readFieldC_frame 0 16 _ _ rCs (by decide) (by decide) (by decide)]

theorem exec_keyInputAt (D : Dims) (n : ℕ) (msk : MSK (setting D) (Wb D) (Jh D) (Fin n)) (w : St)
    (hM : w 0 = (mskEncAt D n).enc msk) :
    let v := exec D.N D.K (keyInputAt D n) w
    v 17 = (mpkEncAt D n).enc msk.mpk ∧
    v 16 = (matE D (Wb D) (Fin D.K)).enc msk.T := by
  let u := Function.update (Function.update (Function.update w 6 []) 5 [true]) rB1 [false]
  have hu : u 0 = (mpkEncAt D n).enc msk.mpk ++ (matE D (Wb D) (Fin D.K)).enc msk.T := by
    simpa [u, mskEnc_append_at] using hM
  have hb : u rB1 = [false] := by simp [u]
  have hp := exec_readFieldC (N := D.N) (K := D.K) 0 17 (by decide) (by decide)
    [] ((mpkEncAt D n).enc msk.mpk) ((matE D (Wb D) (Fin D.K)).enc msk.T) u
    (by simpa using hu) hb
  have hlp : ((mpkEncAt D n).enc msk.mpk).length = codecSize (mpkEncAt D n) :=
    (mpkEncAt D n).length msk.mpk
  have hlt : ((matE D (Wb D) (Fin D.K)).enc msk.T).length =
      codecSize (matE D (Wb D) (Fin D.K)) := (matE D (Wb D) (Fin D.K)).length msk.T
  rw [hlp] at hp
  let v := exec D.N D.K (readFieldC 0 17 0 (codecSize (mpkEncAt D n))) u
  have hv (r : Fin 64) (h29 : r ≠ 29) (h30 : r ≠ 30) (h17 : r ≠ 17) : v r = u r :=
    exec_writes _ _ _ (readFieldC_frame _ _ _ _ r h29 h30 h17)
  have ht := exec_readFieldC (N := D.N) (K := D.K) 0 16 (by decide) (by decide)
    ((mpkEncAt D n).enc msk.mpk) ((matE D (Wb D) (Fin D.K)).enc msk.T) [] v
    (by rw [hv 0 (by decide) (by decide) (by decide), hu]; simp)
    ((hv rB1 (by decide) (by decide) (by decide)).trans hb)
  rw [hlp, hlt] at ht
  dsimp only
  rw [keyInputAt, exec_seq, exec_seq,
    exec_bitsC _ _ _ (by decide) (by decide) (by decide) _ (by simp), exec_seq]
  constructor
  · rw [exec_writes _ _ _ (readFieldC_frame _ _ _ _ 17 (by decide) (by decide) (by decide))]
    exact hp
  · exact ht

end AdvancedEncryption.ExpLUT.Prog
