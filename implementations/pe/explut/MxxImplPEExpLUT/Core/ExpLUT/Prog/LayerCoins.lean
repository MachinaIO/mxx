import MxxImplPEExpLUT.Core.ExpLUT.Prog.EncCoins

namespace AdvancedEncryption.ExpLUT.Prog.EncW.Layer

open SigabaNeo SigabaNeo.Encode SigabaNeo.Lattices SigabaNeo.Lattices.Algo
  SigabaNeo.Lattices.Algo.NegaG SigabaNeo.Tape Matrix Cslib Cslib.Probability
open PE.BranchingProgram

open SigabaNeo.Tape.XProg AdvancedEncryption.RingBTVW.Prog

variable (D : Dims) (layers : ℕ)

noncomputable def floodEnc :=
  ((FixedEnc.fun (α := Fin D.b) (FixedEnc.fun (α := Dig D.K) (vecE D (Col D.K)))).prod
    ((FixedEnc.fun (α := (Fin layers)) (vecE D (Col D.K))).prod
    ((FixedEnc.fun (α := (Fin layers)) (FixedEnc.fun (α := Dig D.K) (vecE D (Col D.K)))).prod
      (vecE D (Col D.K)))))

abbrev nFl : ℕ := (Enum.list (α := Fin D.b × Dig D.K)).length * (Enum.list (α := Col D.K)).length +
  ((Enum.list (α := (Fin layers))).length * (Enum.list (α := Col D.K)).length +
  ((Enum.list (α := (Fin layers) × Dig D.K)).length * (Enum.list (α := Col D.K)).length +
    (Enum.list (α := Col D.K)).length))

theorem floodLaw_enc {e : ℕ} (he : e < D.K) :
    (floodLaw (setting D) (Fin layers) (floodR D e)).map (floodEnc D layers).enc =
      catPow ((floodR D e).map (rEnc D).enc) (nFl D layers) := by
  set μ := (floodR D e).map (rEnc D).enc
  have hF : ∀ (κ ι : Type) [Enum κ] [Fintype κ] [DecidableEq κ] [Enum ι] [Fintype ι]
      [DecidableEq ι], (iidFam (floodR D e) κ ι).map
        (FixedEnc.fun (α := κ) (vecE D ι)).enc =
        catPow μ ((Enum.list (α := κ)).length * (Enum.list (α := ι)).length) := by
    intro κ ι _ _ _ _ _ _
    exact lawMat (floodR D e) κ ι
  have h1 : (floodLaw (setting D) (Fin layers) (floodR D e)).map (floodEnc D layers).enc =
      cat ((iidFam (floodR D e) (Fin D.b × Dig D.K) (Col D.K)).map fun eaut =>
            (FixedEnc.fun (α := Fin D.b) (FixedEnc.fun (α := Dig D.K) (vecE D (Col D.K)))).enc
              (fun t d => eaut (t, d)))
          (cat ((iidFam (floodR D e) (Fin layers) (Col D.K)).map
            (FixedEnc.fun (α := (Fin layers)) (vecE D (Col D.K))).enc)
          (cat ((iidFam (floodR D e) ((Fin layers) × Dig D.K) (Col D.K)).map fun edin =>
            (FixedEnc.fun (α := (Fin layers)) (FixedEnc.fun (α := Dig D.K) (vecE D (Col D.K)))).enc
              (fun t d => edin (t, d)))
          ((iidLaw (floodR D e) (Col D.K)).map (vecE D (Col D.K)).enc))) := by
    show PMF.map (floodEnc D layers).enc ((iidFam (floodR D e) (Fin D.b × Dig D.K) (Col D.K)).bind
      fun eaut => (iidFam (floodR D e) (Fin layers) (Col D.K)).bind fun ein =>
        (iidFam (floodR D e) ((Fin layers) × Dig D.K) (Col D.K)).bind fun edin =>
          PMF.map (fun e0 => ((fun t d => eaut (t, d), ein, fun t d => edin (t, d), e0) :
            (Fin D.b → Dig D.K → Col D.K → Rg D) × ((Fin layers) → Col D.K → Rg D) ×
              ((Fin layers) → Dig D.K → Col D.K → Rg D) × (Col D.K → Rg D)))
            (iidLaw (floodR D e) (Col D.K))) = _
    simp only [cat, PMF.bind_map, PMF.map_bind, PMF.map_comp, Function.comp_def]
    rfl
  rw [h1]
  have e1 : (fun eaut : Fin D.b × Dig D.K → Col D.K → Rg D =>
      (FixedEnc.fun (α := Fin D.b) (FixedEnc.fun (α := Dig D.K) (vecE D (Col D.K)))).enc
        (fun t d => eaut (t, d))) =
      (FixedEnc.fun (α := Fin D.b × Dig D.K) (vecE D (Col D.K))).enc :=
    funext fun eaut => (fun_prod_enc _ eaut).symm
  have e3 : (fun edin : (Fin layers) × Dig D.K → Col D.K → Rg D =>
      (FixedEnc.fun (α := (Fin layers)) (FixedEnc.fun (α := Dig D.K) (vecE D (Col D.K)))).enc
        (fun t d => edin (t, d))) =
      (FixedEnc.fun (α := (Fin layers) × Dig D.K) (vecE D (Col D.K))).enc :=
    funext fun edin => (fun_prod_enc _ edin).symm
  rw [e1, e3, hF, hF, hF, lawVec, ← catPow_add, ← catPow_add, ← catPow_add]

/-- The coin queue consumed by the deterministic encryption core. -/
noncomputable def encCoinWord (r : EncCoins (setting D) (Wb D) (Jh D) (Fin layers)) : List Bool :=
  (rEnc D).enc r.s ++ ((vecE D (BCol (Wb D) D.K)).enc r.eb ++
    ((matE D (Jh D) (Col D.K)).enc r.eh ++
      ((floodEnc D layers).enc (r.eaut, r.ein, r.edin, r.e0) ++ (rEnc D).enc r.em)))

/-- Independent encoded blocks, with the same base law for secret and base errors. -/
noncomputable def encCoinWordLaw (χ χfl : PMF (Rg D)) : PMF (List Bool) :=
  cat (catPow (χ.map (rEnc D).enc) (nEncSmall D))
    (cat (catPow (χfl.map (rEnc D).enc) (nFl D layers)) (χ.map (rEnc D).enc))

/-- Encoding the scheme's independent coins gives exactly the three sampler blocks. -/
theorem encCoinsLaw_word (χ : PMF (Rg D)) {e : ℕ} (he : e < D.K) :
    (encCoinsLaw (setting D) (Wb D) (Jh D) (Fin layers) χ χ (floodR D e)).map (encCoinWord D layers) =
      encCoinWordLaw D layers χ (floodR D e) := by
  have h1 : (encCoinsLaw (setting D) (Wb D) (Jh D) (Fin layers) χ χ (floodR D e)).map (encCoinWord D layers) =
      cat (χ.map (rEnc D).enc)
        (cat ((iidLaw χ (BCol (Wb D) D.K)).map (vecE D (BCol (Wb D) D.K)).enc)
          (cat ((iidFam χ (Jh D) (Col D.K)).map (matE D (Jh D) (Col D.K)).enc)
            (cat ((floodLaw (setting D) (Fin layers) (floodR D e)).map (floodEnc D layers).enc)
              (χ.map (rEnc D).enc)))) := by
    unfold encCoinWord
    dsimp only [encCoinsLaw, floodLaw, setting, canonSetting]
    simp only [cat, PMF.map_bind, PMF.bind_map,
      PMF.map_comp, PMF.bind_bind, Function.comp_def]
  rw [h1, lawVec, lawMat, floodLaw_enc D layers he, encCoinWordLaw, nEncSmall]
  rw [← cat_assoc, ← cat_assoc]
  have hone : χ.map (rEnc D).enc = catPow (χ.map (rEnc D).enc) 1 :=
    (catPow_one _).symm
  conv_lhs => arg 1; arg 1; arg 1; rw [hone]
  rw [← catPow_add, ← catPow_add]
  congr 2
  omega

/-- The complete encryption sampler, preserving tape 1 and clearing scratch tapes 2–6. -/
noncomputable def encCoinsP (η L e : ℕ) : XProg 7 :=
  seq (cbdManyP D η L (nEncSmall D))
    (seq (floodManyP D e (nFl D layers)) (cbdRP D η L))

theorem appendLaw_encCoinsP {η L e : ℕ} (hL : 1 ≤ L) (hLK : L ≤ D.K)
    (hη : η + 1 ≤ 2 ^ (L - 1)) (he : e < D.K) :
    AppendLaw (encCoinsP D layers η L e) 0 P5
      ((encCoinsLaw (setting D) (Wb D) (Jh D) (Fin layers)
        (cbdR D η) (cbdR D η) (floodR D e)).map (encCoinWord D layers)) := by
  rw [encCoinsLaw_word D layers _ he]
  exact (law_cbdManyP D hL hLK hη (nEncSmall D)).seq
    ((law_floodManyP D he (nFl D layers)).seq (law_cbdRP D hL hLK hη) P5_upd0) P5_upd0


/-- The one's-complement leaf choice preserves the original sampler's control invariant. -/
theorem wf_encCoinsP (η L e : ℕ) : (encCoinsP D layers η L e).WF :=
  ⟨wf_repF (wf_cbdPM η L D.K) (preserves_cbdPM η L D.K (by simp [Outside])) _,
    wf_repF (by unfold entF; exact ⟨wf_coinsF _, wf_zerosF _⟩) (preserves6_entF _ _) _,
    wf_repF (wf_cbdPM η L D.K) (preserves_cbdPM η L D.K (by simp [Outside])) _⟩

/-- The sampler's law on the actual two-input handler layout. -/
theorem law_encCoinsP {η L e : ℕ} (hL : 1 ≤ L) (hLK : L ≤ D.K)
    (hη : η + 1 ≤ 2 ^ (L - 1)) (he : e < D.K) (pref input : List Bool) :
    (encCoinsP D layers η L e).law (io2 (R := 5) pref input []) =
      (encCoinsLaw (setting D) (Wb D) (Jh D) (Fin layers)
        (cbdR D η) (cbdR D η) (floodR D e)).map
          (fun r ↦ io2 (R := 5) (pref ++ encCoinWord D layers r) input []) := by
  rw [appendLaw_encCoinsP D layers hL hLK hη he _ (by simp [P5, P3, io2]), PMF.map_comp]
  congr 1
  funext r t
  by_cases ht : t = 0
  · subst ht; simp [io2]
  · simp [io2, Function.update_apply, ht]

end AdvancedEncryption.ExpLUT.Prog.EncW.Layer
