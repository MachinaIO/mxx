import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerReductionMatrixRows
import MxxImplPEExpLUT.Core.ExpLUT.Prog.KeyEvalRead

namespace AdvancedEncryption.ExpLUT.LayerFamily
open SigabaNeo SigabaNeo.Encode SigabaNeo.Lattices SigabaNeo.Tape SigabaNeo.Tape.MVM Cslib
open SigabaNeo.Lattices.Algo (encRM)
open AdvancedEncryption.ExpLUT.Prog

/-- The length of the `B` field of the public-key word. -/
noncomputable abbrev nB (D : Dims) : ℕ := codecSize (matE D (Fin 2) (BCol (Wb D) D.K))

/-- The length of the `H` field of the public-key word. -/
noncomputable abbrev nH (D : Dims) : ℕ := codecSize (FixedEnc.fun (α := Jh D) (matE D (Fin 2) (Col D.K)))

/-- **The set-up code of `simXC`** (public-key word in `14`, `simKeyC`'s constants). -/
noncomputable def setXC (D : Dims) : Code :=
  .seq (.cp rxW rTW) <| .seq (.cp rxTb rTb) <| .seq (.cp rxOne rOne) <|
  .seq (.eqb rxTru rxW rTW) <| .seq (.eqb rxFal rxTb rxW) <| .seq (.eqb rB1 rxTb rxW) <|
  .seq (readFieldC 14 rxH (nB D) (nH D)) (natC rxTs rB1 (2 ^ D.b * D.mb))

theorem wf_setXC (D : Dims) : (setXC D).WFc :=
  ⟨trivial, trivial, trivial, trivial, trivial, trivial, wf_readFieldC _ _ _ _, natC_wfc _ _ _⟩

theorem hEnc_flat (D : Dims) {t : ℕ} (mpk : MPK (setting D) (Wb D) (Jh D) (Fin (t+1))) :
    (FixedEnc.fun (α := Jh D) (matE D (Fin 2) (Col D.K))).enc mpk.H =
      encL D.N D.K ((Enum.list (α := Jh D)).flatMap fun k => matL (fun a c => mpk.H k a c)) := by
  show ((Enum.list (α := Jh D)).map mpk.H).flatMap (matE D (Fin 2) (Col D.K)).enc = _
  refine (List.flatMap_map _ _ _).trans ?_
  unfold encL
  rw [List.flatMap_assoc]
  congr 1
  funext k
  exact matE_enc D (mpk.H k)

/-- The `H` field of the public-key word is the helper queue of module 5. -/
theorem mpkEnc_H (D : Dims) {t : ℕ} (mpk : MPK (setting D) (Wb D) (Jh D) (Fin (t+1))) :
    ∃ tail, (mpkEncAt D (t+1)).enc mpk = (matE D (Fin 2) (BCol (Wb D) D.K)).enc mpk.B ++
      encL D.N D.K (xHL (xHs D mpk) (xHi D mpk) (List.range D.b)) ++ tail := by
  rw [xHL_eq, ← hEnc_flat]
  simp only [mpkEncAt, FixedEnc.comap, FixedEnc.prod]
  exact ⟨_, (List.append_assoc _ _ _).symm⟩

theorem length_xHL (D : Dims) {t : ℕ} (mpk : MPK (setting D) (Wb D) (Jh D) (Fin (t+1))) :
    (encL D.N D.K (xHL (xHs D mpk) (xHi D mpk) (List.range D.b))).length = nH D := by
  rw [xHL_eq, ← hEnc_flat]
  exact (FixedEnc.fun (α := Jh D) (matE D (Fin 2) (Col D.K))).length mpk.H

theorem rep_ne_pow (b : ℕ) : List.replicate b false ≠ List.replicate (2 ^ b) false := fun h => by
  have := congrArg List.length h
  simp only [List.length_replicate] at this
  exact absurd this (Nat.lt_two_pow_self).ne

/-- **`setXC` establishes module 5's inputs.** -/
theorem setXOk_setXC (D : Dims) {t : ℕ} (mpk : MPK (setting D) (Wb D) (Jh D) (Fin (t+1))) (w : St) (hM : w 14 = (mpkEncAt D (t+1)).enc mpk)
    (hW : w rTW = List.replicate (2 ^ D.b) false) (hb : w rTb = List.replicate D.b false)
    (h1 : w rOne = encRM D.N D.K 1) (hk : (w rKc).length = gD D) (hT : MulTmpl D.N D.K w) :
    SetXOk D (setXC D) mpk w := by
  obtain ⟨tail, hsplit⟩ := mpkEnc_H D mpk
  have hne := rep_ne_pow D.b
  set u : St := exec D.N D.K (.eqb rB1 rxTb rxW) (exec D.N D.K (.eqb rxFal rxTb rxW)
    (exec D.N D.K (.eqb rxTru rxW rTW) (exec D.N D.K (.cp rxOne rOne)
    (exec D.N D.K (.cp rxTb rTb) (exec D.N D.K (.cp rxW rTW) w))))) with hu
  have u14 : u 14 = (matE D (Fin 2) (BCol (Wb D) D.K)).enc mpk.B ++
      encL D.N D.K (xHL (xHs D mpk) (xHi D mpk) (List.range D.b)) ++ tail := by
    rw [← hsplit, ← hM]; simp [u]
  have uB1 : u rB1 = [false] := by simp [u, hW, hb, hne]
  have uTb : u rxTb = List.replicate D.b false := by simp [u, hb]
  have uTru : u rxTru = [true] := by simp [u]
  have uFal : u rxFal = [false] := by simp [u, hW, hb, hne]
  have uW : u rxW = List.replicate (2 ^ D.b) false := by simp [u, hW]
  have uOne : u rxOne = encRM D.N D.K 1 := by simp [u, h1]
  have uK : u rKc = w rKc := by simp [u]
  have uRh : u rxRh = w rxRh := by simp [u]
  have uHi : ∀ r : Fin 64, 57 ≤ r.val → u r = w r := by
    intro r hr
    have : r ≠ rB1 ∧ r ≠ rxFal ∧ r ≠ rxTru ∧ r ≠ rxOne ∧ r ≠ rxTb ∧ r ≠ rxW := by
      refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩ <;> intro h <;> subst h <;> simp at hr
    simp [u, this.1, this.2.1, this.2.2.1, this.2.2.2.1, this.2.2.2.2.1,
      this.2.2.2.2.2]
  set v := exec D.N D.K (readFieldC 14 rxH (nB D) (nH D)) u with hv
  have vH : v rxH = encL D.N D.K (xHL (xHs D mpk) (xHi D mpk) (List.range D.b)) := by
    have e := exec_readFieldC (N := D.N) (K := D.K) 14 rxH (by decide) (by decide) _ _ tail u u14 uB1
    rw [(matE D (Fin 2) (BCol (Wb D) D.K)).length mpk.B, length_xHL] at e
    exact e
  have vkeep : ∀ r : Fin 64, r ≠ 29 → r ≠ 30 → r ≠ rxH → v r = u r := fun r h29 h30 hH =>
    exec_writes _ _ _ (readFieldC_frame _ _ _ _ r h29 h30 hH)
  have hz : exec D.N D.K (setXC D) w = Function.update v rxTs
      (List.replicate (2 ^ D.b * D.mb) false) := by
    rw [setXC]
    simp only [exec_seq]
    exact exec_natC rxTs rB1 (by decide) _ v ((vkeep rB1 (by decide) (by decide) (by decide)).trans uB1)
  refine ⟨⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩, ?_, ?_, ?_⟩
  · rw [hz, Function.update_of_ne (by decide)]; exact vH
  · rw [hz, Function.update_of_ne (by decide), vkeep _ (by decide) (by decide) (by decide)]; exact uTb
  · rw [hz, Function.update_of_ne (by decide), vkeep _ (by decide) (by decide) (by decide)]; exact uTru
  · rw [hz, Function.update_of_ne (by decide), vkeep _ (by decide) (by decide) (by decide)]; exact uFal
  · rw [hz, Function.update_of_ne (by decide), vkeep _ (by decide) (by decide) (by decide), uK]
    exact hk
  · rw [hz, Function.update_of_ne (by decide), vkeep _ (by decide) (by decide) (by decide), uW]
    simp
  · refine hT.of_writes fun q hq => ?_
    have h1 : q ≠ rxTs := by intro h; subst h; simp at hq
    have h2 : q ≠ 29 := by intro h; subst h; simp at hq
    have h3 : q ≠ 30 := by intro h; subst h; simp at hq
    have h4 : q ≠ rxH := by intro h; subst h; simp at hq
    rw [hz, Function.update_of_ne h1, vkeep _ h2 h3 h4, uHi q hq]
  · rw [hz, Function.update_of_ne (by decide), vkeep _ (by decide) (by decide) (by decide)]
    exact uRh
  · rw [hz, Function.update_self]; simp
  · rw [hz, Function.update_of_ne (by decide), vkeep _ (by decide) (by decide) (by decide)]
    exact uOne


theorem simKey_preserves (D : Dims) (t : ℕ) :
    ∀ r : Fin 64, (r = rTW ∨ r = rTb ∨ r = rOne ∨ r = rKc ∨ 57 ≤ r.val) →
      (simKeyC D t).writes r = false := by
  simp only [simKeyC, seLoopKC, seSlabC, seEvalC, sePostMC, Code.writes, natC_writes_eq]
  decide

/-- With the encoded MPK restored after evaluating the trapdoor, the row program
places the exact simulated sampler matrix in register 16. -/
theorem simulated_rows_run (D : Dims) {S t : ℕ} (hS : 0 < S)
    (F : PE.BranchingProgram.Growing.Program S (t+1)) (hb : D.b = address S) (hbK : D.b < D.K)
    (mpk : MPK (setting D) (Wb D) (Jh D) (Fin (t+1)))
    (ct : Ciphertext (setting D) (Wb D) (Jh D) (Fin (t+1))) (x : Fin (t+1) → ℕ)
    (P : AdvancedEncryption.ExpLUT.Prog (setting D) (Wb D) (Jh D) (Fin (t+1)))
    (Cf : List Bool) (w : St) (hin : SimKeyIn D hS F mpk ct x P Cf w) :
    let f := GrowingBP.program hS F
    let u := Function.update (exec D.N D.K (simKeyC D t) w) 14 ((mpkEncAt D (t+1)).enc mpk)
    exec D.N D.K (.seq (setXC D) simXC) u 16 =
      encL D.N D.K (rowsWord (α := PIdxS D) (β := ZIdxS D)
        (simX (helperMap D) (h1Of mpk) (keyPK (helperMap D) mpk f)
          (simKey (helperMap D) mpk f ct x P))) := by
  intro f u
  have keep (r : Fin 64) (hr : r = rTW ∨ r = rTb ∨ r = rOne ∨ r = rKc ∨ 57 ≤ r.val) :
      u r = w r := by
    have h14 : r ≠ 14 := by
      rcases hr with rfl | rfl | rfl | rfl | h <;> first | decide | (intro e; subst e; simp at h)
    dsimp only [u]; rw [Function.update_of_ne h14]
    exact exec_writes _ _ _ (simKey_preserves D t r hr)
  have hX := setXOk_setXC D mpk u (Function.update_self ..)
    ((keep rTW (by decide)).trans hin.cst.tw) ((keep rTb (by decide)).trans hin.cst.tb)
    ((keep rOne (by decide)).trans hin.cst.one)
    (by rw [keep rKc (by decide)]; exact hin.cst.kc)
    (hin.cst.tm.of_writes fun q hq => keep q (Or.inr (Or.inr (Or.inr (Or.inr hq)))))
  rw [exec_seq]
  exact (exec_simXC D mpk _ _ _ hX.xin (by
    rw [hX.rh]; dsimp only [u]; rw [Function.update_of_ne (by decide)]
    exact exec_simKeyC D hb hbK hS F mpk ct x P Cf w hin) hX.ts hX.one).1

end AdvancedEncryption.ExpLUT.LayerFamily
