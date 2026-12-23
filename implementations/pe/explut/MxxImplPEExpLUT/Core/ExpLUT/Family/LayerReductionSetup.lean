import MxxImplPEExpLUT.Core.RingBTVW.Prog.Blocks
import MxxImplPEExpLUT.Core.Utils.Game.LayerCodes
import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerGameBridge
import MxxImplPEExpLUT.Core.ExpLUT.Prog.LayerCoins

namespace AdvancedEncryption.ExpLUT.LayerFamily.ReductionSetup
open SigabaNeo SigabaNeo.Encode SigabaNeo.Lattices SigabaNeo.Lattices.Algo SigabaNeo.Tape
  SigabaNeo.Tape.XProg Cslib Cslib.Probability AdvancedEncryption.ExpLUT.Prog
open AdvancedEncryption.RingBTVW.Prog PE PE.BranchingProgram

variable (D : Dims) (n : ℕ)

abbrev Raw := Growing.Attribute n × CInst D × (BCol (Wb D) D.K → Rg D) ×
  (Jh D → Col D.K → Rg D) × Rg D × FloodV (setting D) (Fin n) ×
  (PrI (setting D) (Fin n) → Wb D → Bool)

noncomputable def draw (e : ℕ) (i : CInst D) (x : Growing.Attribute n) : PMF (Raw D n) :=
  (iidLaw (unifW D) (BCol (Wb D) D.K)).bind fun B2 =>
  (iidFam (unifW D) (Jh D) (Col D.K)).bind fun H2 =>
  (unifW D).bind fun d2 =>
  (floodLaw (setting D) (Fin n) (floodR D e)).bind fun fl =>
  (zrLaw (setting D) (Wb D) (Fin n)).map fun zr => (x,i,B2,H2,d2,fl,zr)

def attributeEnc : FixedEnc (Growing.Attribute n) (8*n) :=
  ⟨Growing.encAttribute n,(Growing.encAttribute n).injective,Growing.attribute_length⟩

noncomputable def programEnc :=
  FixedEnc.fun (α := PrI (setting D) (Fin n)) (FixedEnc.fun (α := Wb D) AdvancedEncryption.ExpLUT.Prog.bitEnc)

noncomputable def wordEnc :=
  (attributeEnc n).prod ((instEnc D).prod ((vecE D (BCol (Wb D) D.K)).prod
    ((FixedEnc.fun (α := Jh D) (vecE D (Col D.K))).prod ((rEnc D).prod
    ((EncW.Layer.floodEnc D n).prod (programEnc D n))))))

noncomputable abbrev programBits :=
  (Enum.list (α := PrI (setting D) (Fin n))).length * (Enum.list (α := Wb D)).length

private theorem programming_word : (zrLaw (setting D) (Wb D) (Fin n)).map (programEnc D n).enc =
    BitString.uniformList (programBits D n) := by
  unfold zrLaw programEnc
  rw [fun_enc_pi, uniform_map_enc _ (by
    rw [Fintype.card_fun, Fintype.card_bool, Fintype.card_fin, len_fin, mul_one]),
    catPow_uniformList, mul_one]

noncomputable def sampleWordLaw (e : ℕ) : PMF (List Bool) :=
  cat (catPow (υW D.N D.K) (nU D))
    (cat (catPow ((floodR D e).map (rEnc D).enc) (EncW.Layer.nFl D n)) (BitString.uniformList (programBits D n)))

theorem draw_words {e : ℕ} (he : e < D.K) (i : CInst D) (x : Growing.Attribute n) :
    (draw D n e i x).map (wordEnc D n).enc =
      (sampleWordLaw D n e).map fun u => (attributeEnc n).enc x ++ ((instEnc D).enc i ++ u) := by
  have h1 : (draw D n e i x).map (wordEnc D n).enc =
      (cat ((iidLaw (unifW D) (BCol (Wb D) D.K)).map (vecE D (BCol (Wb D) D.K)).enc)
        (cat ((iidFam (unifW D) (Jh D) (Col D.K)).map
          (FixedEnc.fun (α := Jh D) (vecE D (Col D.K))).enc)
        (cat ((unifW D).map (rEnc D).enc)
        (cat ((floodLaw (setting D) (Fin n) (floodR D e)).map (EncW.Layer.floodEnc D n).enc)
          ((zrLaw (setting D) (Wb D) (Fin n)).map (programEnc D n).enc))))).map
        fun u => (attributeEnc n).enc x ++ ((instEnc D).enc i ++ u) :=
    map_bind5 (iidLaw (unifW D) (BCol (Wb D) D.K)) (iidFam (unifW D) (Jh D) (Col D.K)) (unifW D)
      (floodLaw (setting D) (Fin n) (floodR D e)) (zrLaw (setting D) (Wb D) (Fin n))
      (fun B2 H2 d2 fl zr => ((x, i, B2, H2, d2, fl, zr) : Raw D n)) (wordEnc D n).enc
      (fun u => (attributeEnc n).enc x ++ ((instEnc D).enc i ++ u)) (vecE D (BCol (Wb D) D.K)).enc
      (FixedEnc.fun (α := Jh D) (vecE D (Col D.K))).enc (rEnc D).enc (EncW.Layer.floodEnc D n).enc (programEnc D n).enc
      fun _ _ _ _ _ => rfl
  rw [h1, EncW.Layer.floodLaw_enc D n he, programming_word, ← hμVec, lawMat, υW_eq, sampleWordLaw]
  congr 1
  rw [← cat_assoc, ← cat_assoc, ← catPow_add, ← catPow_succ_cat, Nat.add_assoc]

def inputProgram := SigabaNeo.Tape.Prog.seq (.prim (.tail 0))
  (SigabaNeo.Tape.Prog.prependN (8*n) 1 0 2 3 : SigabaNeo.Tape.Prog 40)

noncomputable def sampler (e : ℕ) : XProg 40 :=
  seq (unifCanonP D.N D.K (nU D))
    (seq (frame e7 (repF (EncW.Layer.nFl D n * D.N) (entF D.K e))) (frame e7 (coinsF (programBits D n))))

/-- Drop the registry marker, prepend the selected attribute and append the sampled fields. -/
noncomputable def program (e : ℕ) : XProg 40 := seq (prog (inputProgram n)) (sampler D n e)

theorem append_sampler {e : ℕ} (he : e < D.K) : AppendLaw (sampler D n e) 0 UCPre (sampleWordLaw D n e) := by
  have h1 := appendLaw_unifCanonP D.K_pos (N := D.N) (nU D)
  have h2 : AppendLaw (frame e7 (repF (EncW.Layer.nFl D n * D.N) (entF D.K e))) 0 UCPre
      (catPow ((floodR D e).map (rEnc D).enc) (EncW.Layer.nFl D n)) :=
    (appendLaw_frame e7 (law_repF (law_entF e) (EncW.Layer.nFl D n * D.N))).mono
      (fun s hs => p5_of_ucpre s hs) (by rw [floodR_enc he, catPow_mul])
  have h3 : AppendLaw (frame e7 (coinsF (programBits D n))) 0 UCPre (BitString.uniformList (programBits D n)) :=
    (appendLaw_frame e7 (law_coinsF (programBits D n))).mono (fun s hs => p3_of_ucpre s hs) rfl
  exact h1.seq (h2.seq h3 ucpre_upd0) ucpre_upd0

private theorem law_prefix (w a : List Bool) (ha : a.length = (8*n)) :
    (prog (inputProgram n)).law (io2 (R := 38) w a []) = PMF.pure (io2 (R := 38) (a ++ w.tail) [] []) := by
  rw [law_prog, inputProgram, SigabaNeo.Tape.Prog.law_seq_pure (SigabaNeo.Tape.Prog.law_prim _ _),
    SigabaNeo.Tape.Prog.law_prependN (8*n) (by decide) (by decide) (by decide) (by decide)
      (by decide) (by decide) _ (by simp [Prim.apply, io2, ha]) (by simp [Prim.apply, io2])
      (by simp [Prim.apply, io2])]
  congr 1
  funext j
  simp only [Function.update_apply, Prim.apply, io2]
  split_ifs <;> simp_all
  omega

theorem program_law {e : ℕ} (he : e < D.K) (i : CInst D) (x : Growing.Attribute n) :
    (program D n e).law (io2 (R := 38) (dwR D (enc D i)) (Growing.encAttribute n x) []) =
      (draw D n e i x).map fun σ => io2 (R := 38) ((wordEnc D n).enc σ) [] [] := by
  have hR : (draw D n e i x).map (fun σ => io2 (R := 38) ((wordEnc D n).enc σ) [] []) =
      ((draw D n e i x).map (wordEnc D n).enc).map fun w => io2 (R := 38) w [] [] :=
    (PMF.map_comp (wordEnc D n).enc (draw D n e i x)
      (fun w => io2 (R := 38) w [] [])).symm
  rw [program, law_seq, law_prefix n _ _ (Growing.attribute_length x), PMF.pure_bind,
    append_sampler D n he _ (ucpre_io2 _), hR, draw_words D n he, PMF.map_comp]
  congr 1
  funext u
  simp only [Function.comp_apply, ← instEnc_eq]
  funext j
  simp only [Function.update_apply, io2]
  split_ifs <;> first | rfl | (subst_vars; simp_all)
  rfl

theorem program_wf (e : ℕ) : (program D n e).WF := by
  unfold program sampler
  exact ⟨⟨trivial,SigabaNeo.Tape.Prog.wf_prependN ..⟩, wf_unifCanonP _ _ _,
    wf_repF (by unfold entF; exact ⟨wf_coinsF _, wf_zerosF _⟩) (preserves6_entF _ _) _, wf_coinsF _⟩

/-- Decoding the sampled fields reconstructs the secret used in the adaptive game. -/
noncomputable def toSecret (S t : ℕ) (s : Raw (dimensions (address S) (t+1)) (t+1)) :
    ReductionSecret S t :=
  ⟨s.1,redPub s.2.1 s.2.2.1 s.2.2.2.1 s.2.2.2.2.1,s.2.2.2.2.2.2,
    redCore s.2.1 s.2.2.1 s.2.2.2.1 s.2.2.2.2.1,s.2.2.2.2.2.1⟩

theorem draw_secret (S t : ℕ) (i : CInst (dimensions (address S) (t+1))) (x : Growing.Attribute (t+1)) :
    (draw (dimensions (address S) (t+1)) (t+1) (floodBits (address S) (t+1)) i x).map (toSecret S t) =
      sampledSecret t i x := by
  simp only [draw,sampledSecret,PMF.map_bind,PMF.map_comp]
  rfl

variable (S t : ℕ) (hS : 0 < S)
private abbrev d := dimensions (address S) (t+1)

/-- Challenger state represented by the fixed-width fields output by the sampler. -/
noncomputable def rawSpec (i : CInst (d S t)) :=
  (trapdoorSpec hS t i).comap (toSecret S t) (draw (d S t) (t+1) (floodBits (address S) (t+1)) i)

noncomputable def game (A : Machine 3) (i : CInst (d S t)) :=
  (A.runWith (PE.Generic.oracle (rawSpec S t hS i))
    (PE.paramsWord (Growing.univ S hS (t+1)) (linearUseParams (t+1))) {}).map PE.Generic.obs

theorem game_eq (A : Machine 3) (i : CInst (d S t)) : game S t hS A i = trapdoorGame hS t A i := by
  let prog := A.machine.runOracle A.time (PE.paramsWord (Growing.univ S hS (t+1)) (linearUseParams (t+1)))
  have image := PE.Generic.runWith_comap (trapdoorSpec hS t i) (toSecret S t) prog
    (draw (d S t) (t+1) (floodBits (address S) (t+1)) i) (draw_secret S t i)
  have obs := congrArg (PMF.map PE.Generic.obs) image
  rw [PMF.map_comp] at obs
  exact obs

/-- The submitted family has enough modulus bits for this exact finite-bit sampler. -/
theorem setup_law (i : CInst (d S t)) (x : Growing.Attribute (t+1)) :
    let D := d S t
    (program D (t+1) (floodBits (address S) (t+1))).law
        (io2 (R := 38) (dwR D (enc D i)) (Growing.encAttribute (t+1) x) []) =
      ((rawSpec S t hS i).setup x).map fun s => io2 (R := 38) ((wordEnc D (t+1)).enc s) [] [] := by
  apply program_law
  change 16*unitSize (address S) (t+1) < 1024*(unitSize (address S) (t+1))^2
  have h := base_le (address S) (t+1)
  nlinarith [Nat.le_self_pow (by decide : 2 ≠ 0) (unitSize (address S) (t+1))]

/-- Clear scratch bounds at the handler boundary after the output has been sampled. -/
noncomputable def cleanProgram (e : ℕ) :=
  seq (program D n e) (clearL (scrFrom 40 1))

private theorem clear_output (w : List Bool) :
    (clearL (scrFrom 40 1)).law (io2 (R := 38) w [] []) = PMF.pure (io2 (R := 38) w [] []) := by
  rw [law_clearL]
  congr 1
  funext i
  simp only [mem_scrFrom,io2]
  split_ifs <;> first | rfl | omega

private theorem clear_samples {α : Type} (μ : PMF α) (f : α → List Bool) :
    (μ.map fun x => io2 (R := 38) (f x) [] []).bind (clearL (scrFrom 40 1)).law =
      μ.map fun x => io2 (R := 38) (f x) [] [] := by
  rw [PMF.bind_map]
  change μ.bind (fun x => (clearL (scrFrom 40 1)).law (io2 (R := 38) (f x) [] [])) = _
  simp_rw [clear_output]
  rfl

theorem cleanProgram_law (i : CInst (d S t)) (x : Growing.Attribute (t+1)) :
    let D := d S t
    (cleanProgram D (t+1) (floodBits (address S) (t+1))).law
        (io2 (R := 38) (dwR D (enc D i)) (Growing.encAttribute (t+1) x) []) =
      ((rawSpec S t hS i).setup x).map fun s => io2 (R := 38) ((wordEnc D (t+1)).enc s) [] [] := by
  dsimp only
  rw [cleanProgram,law_seq,setup_law S t hS i x]
  exact clear_samples _ _

/-- Setup handler at any scratch width sufficient for the 40-tape sampler. -/
noncomputable def setupHandler {R : ℕ} (room : 38 ≤ R) :=
  liftP room (cleanProgram (d S t) (t+1) (floodBits (address S) (t+1)))

theorem setupHandler_wf {R : ℕ} (room : 38 ≤ R) : (setupHandler S t room).WF :=
  wf_liftP room ⟨program_wf .., wf_clearL _⟩

theorem setupHandler_law {R : ℕ} (room : 38 ≤ R) (w : List Bool) (x : Growing.Attribute (t+1))
    (valid : IWR (d S t) w) :
    let D := d S t
    let codes := PE.Generic.layerCodes (n := t+1) hS (wordEnc D (t+1))
    (setupHandler S t room).law (io2 w ((Growing.univ S hS (t+1)).encAttr x) []) =
      ((rawSpec S t hS (instR D w)).setup x).map fun s => io2 (R := R) (codes.sig.enc s) [] [] := by
  obtain ⟨i,rfl⟩ := valid
  dsimp only
  rw [instR_dwR]
  exact law_liftP_map room (cleanProgram_law S t hS i x)

end AdvancedEncryption.ExpLUT.LayerFamily.ReductionSetup
