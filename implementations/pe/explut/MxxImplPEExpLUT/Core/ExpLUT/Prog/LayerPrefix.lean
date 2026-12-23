import MxxImplPEExpLUT.Core.ExpLUT.Prog.LayerInit
import MxxImplPEExpLUT.Core.ExpLUT.Prog.LayerTailCodec

namespace AdvancedEncryption.ExpLUT.Prog.EncW.Layer

open SigabaNeo SigabaNeo.Encode SigabaNeo.Lattices SigabaNeo.Lattices.Algo
  SigabaNeo.Lattices.Algo.NegaG SigabaNeo.Tape SigabaNeo.Tape.Prog Matrix
open PE.BranchingProgram

variable (D : Dims) (states : ℕ) {t : ℕ}

theorem run_bPhase_ciphertext (S : Store 66) (h : BPhaseOK D S)
    (mpk : MPK (setting D) (Wb D) (Jh D) (Fin (t+1))) (x : Growing.Attribute (t+1)) (μ : Bool)
    (r : EncCoins (setting D) (Wb D) (Jh D) (Fin (t+1))) (restB restE : List Bool)
    (hs : S 1 = wd D r.s) (hy : (S 2).length = D.N * D.K) (hz : S 3 = wd D 0)
    (hB : S 4 = (matE D (Fin 2) (BCol (Wb D) D.K)).enc mpk.B ++ restB)
    (hE : S 5 = (vecE D (BCol (Wb D) D.K)).enc r.eb ++ restE) :
    mrowP.run S = Function.update (Function.update (Function.update S 0
      ((S 0 ++ (vecE D (BCol (Wb D) D.K)).enc
        (encrypt (helperMap D) states (half D) mpk (fun i => (x i).val) (msgR D μ) r).b).drop
          ((Enum.list (α := BCol (Wb D) D.K)).length * (D.N * D.K)))) 4 restB) 5 restE := by
  have hM : ((matE D (Fin 2) (BCol (Wb D) D.K)).enc mpk.B).length =
      ((Enum.list (α := BCol (Wb D) D.K)).length +
        (Enum.list (α := BCol (Wb D) D.K)).length) * (D.N * D.K) := by
    rw [(matE D (Fin 2) (BCol (Wb D) D.K)).length mpk.B, len_fin]; ring
  have hV : ((vecE D (BCol (Wb D) D.K)).enc r.eb).length =
      (Enum.list (α := BCol (Wb D) D.K)).length * (D.N * D.K) :=
    (vecE D (BCol (Wb D) D.K)).length r.eb
  rw [run_mrowP D.K_pos S h.scratch h.hK h.hN h.hNK h.hL h.hK1 h.h11 h.h12 h.h13
    (by rw [hs, length_wd]) (by rw [hz, length_wd])]
  rw [hs, hz, hB, hE, row_b D mpk.B restB r.s (length_wd D 0) hy (decRM_wd D 0) r.eb restE]
  have dropB := @List.drop_left Bool ((matE D (Fin 2) (BCol (Wb D) D.K)).enc mpk.B) restB
  have dropE := @List.drop_left Bool ((vecE D (BCol (Wb D) D.K)).enc r.eb) restE
  simp only [hM] at dropB
  simp only [hV] at dropE
  rw [dropB, dropE]
  rfl

theorem autOutput_codec (hb : 0 < D.b) (mpk : MPK (setting D) (Wb D) (Jh D) (Fin (t+1)))
    (x : Growing.Attribute (t+1)) (μ : Bool)
    (r : EncCoins (setting D) (Wb D) (Jh D) (Fin (t+1))) :
    blockStream (fun t ↦ autBlockWord D r.s t
      (fun u ↦ mpk.H (helperIndex D hb t, u)) (fun u ↦ r.eh (helperIndex D hb t, u))
      (mpk.Aaut (helperIndex D hb t)) (r.eaut (helperIndex D hb t))) 0 D.b =
      (FixedEnc.fun (α := Fin D.b) (FixedEnc.fun (α := Dig D.K) (vecE D (Col D.K)))).enc
        (encrypt (helperMap D) states (half D) mpk (fun i => (x i).val) (msgR D μ) r).caut := by
  rw [← autBlocks_codec D hb (FixedEnc.fun (α := Dig D.K) (vecE D (Col D.K)))
    (encrypt (helperMap D) states (half D) mpk (fun i => (x i).val) (msgR D μ) r).caut]
  unfold blockStream
  apply List.flatMap_congr
  intro t ht
  have ht' : t < D.b := by simpa using ht
  have hv := helperIndex_val D hb t ht'
  unfold autBlockWord
  rw [digitRows_autTW D r.s (2 ^ t)
    (gcAut (setting D) ((setting D).idx (2 ^ t)) (mpk.H (helperIndex D hb t, 1))
      (helperRow D r.s (2 ^ D.b - 2 ^ t) (mpk.H (helperIndex D hb t, 1))
        (r.eh (helperIndex D hb t, 1))))
    (mpk.Aaut (helperIndex D hb t)) (r.eaut (helperIndex D hb t))]
  simp [helperRow, encrypt, autGC, helpers, helperMap, je, hv]
  rfl

/-- The concrete automorphism phase writes `caut` and exhausts all four encoded families. -/
theorem run_autBlocksP_ciphertext (S : Store 85) (h : AutBlockOK D S) (hb : 0 < D.b)
    (mpk : MPK (setting D) (Wb D) (Jh D) (Fin (t+1))) (x : Growing.Attribute (t+1)) (μ : Bool)
    (r : EncCoins (setting D) (Wb D) (Jh D) (Fin (t+1)))
    (hs : S 1 = wd D r.s) (h1 : S 9 = wd D 1) (hg : (S 6).length = gD D)
    (h7 : S 7 = []) (h8 : S 8 = [])
    (hH : S 2 = (FixedEnc.fun (α := Jh D) (matE D (Fin 2) (Col D.K))).enc mpk.H)
    (hEh : S 3 = (FixedEnc.fun (α := Jh D) (vecE D (Col D.K))).enc r.eh)
    (hA : S 4 = (FixedEnc.fun (α := Fin D.b)
      (FixedEnc.fun (α := Dig D.K) (matE D (Fin 2) (Col D.K)))).enc mpk.Aaut)
    (hE : S 5 = (FixedEnc.fun (α := Fin D.b)
      (FixedEnc.fun (α := Dig D.K) (vecE D (Col D.K)))).enc r.eaut)
    (hout : D.b * ((D.K + D.K + (D.K + D.K)) *
      (D.K * ((D.K + D.K) * (D.N * D.K)))) ≤ (S 0).length) :
    (autBlocksP D 0 D.b).run S = autState S
      ((S 0 ++ (FixedEnc.fun (α := Fin D.b)
        (FixedEnc.fun (α := Dig D.K) (vecE D (Col D.K)))).enc
          (encrypt (helperMap D) states (half D) mpk (fun i => (x i).val) (msgR D μ) r).caut).drop
            (D.b * ((D.K + D.K + (D.K + D.K)) * (D.K * ((D.K + D.K) * (D.N * D.K))))))
      [] [] [] [] := by
  have hr := run_autBlocksP D S h r.s
    (fun t u ↦ mpk.H (helperIndex D hb t, u)) (fun t u ↦ r.eh (helperIndex D hb t, u))
    (fun t ↦ mpk.Aaut (helperIndex D hb t)) (fun t ↦ r.eaut (helperIndex D hb t))
    0 D.b [] [] [] [] hs h1 hg h7 h8
    (by rw [helperBlocks_codec D hb (matE D (Fin 2) (Col D.K)) mpk.H, List.append_nil]; exact hH)
    (by rw [helperBlocks_codec D hb (vecE D (Col D.K)) r.eh, List.append_nil]; exact hEh)
    (by rw [autBlocks_codec D hb (FixedEnc.fun (α := Dig D.K) (matE D (Fin 2) (Col D.K))) mpk.Aaut, List.append_nil]; exact hA)
    (by rw [autBlocks_codec D hb (FixedEnc.fun (α := Dig D.K) (vecE D (Col D.K))) r.eaut, List.append_nil]; exact hE) hout
  rw [autOutput_codec D states hb mpk x μ r] at hr
  exact hr

theorem helperPairs_codec (hb : 0 < D.b) (mpk : MPK (setting D) (Wb D) (Jh D) (Fin (t+1)))
    (x : Growing.Attribute (t+1)) (μ : Bool)
    (r : EncCoins (setting D) (Wb D) (Jh D) (Fin (t+1))) :
    blockStream (fun t ↦ helperPairWord D r.s t
      (fun u ↦ mpk.H (helperIndex D hb t, u)) (fun u ↦ r.eh (helperIndex D hb t, u))) 0 D.b =
      (FixedEnc.fun (α := Jh D) (vecE D (Col D.K))).enc
        (encrypt (helperMap D) states (half D) mpk (fun i => (x i).val) (msgR D μ) r).h := by
  rw [← helperBlocks_codec D hb (vecE D (Col D.K))
    (encrypt (helperMap D) states (half D) mpk (fun i => (x i).val) (msgR D μ) r).h]
  unfold blockStream
  apply List.flatMap_congr
  intro t ht
  have ht' : t < D.b := by simpa using ht
  have hv := helperIndex_val D hb t ht'
  simp [helperPairWord, helperRow, encrypt, helpers, helperMap, je, hv]
  rfl

/-- The full executable helper phase writes the scheme's `h` field and consumes its input families. -/
theorem run_helperPairsP_ciphertext (S : Store 69) (h : HelperOK D S) (hb : 0 < D.b)
    (mpk : MPK (setting D) (Wb D) (Jh D) (Fin (t+1))) (x : Growing.Attribute (t+1)) (μ : Bool)
    (r : EncCoins (setting D) (Wb D) (Jh D) (Fin (t+1)))
    (hs : S 1 = wd D r.s) (h1 : S 7 = wd D 1) (hg : (S 4).length = gD D)
    (h5 : S 5 = []) (h6 : S 6 = [])
    (hH : S 2 = (FixedEnc.fun (α := Jh D) (matE D (Fin 2) (Col D.K))).enc mpk.H)
    (hE : S 3 = (FixedEnc.fun (α := Jh D) (vecE D (Col D.K))).enc r.eh)
    (hout : D.b * (2 * ((D.K + D.K) * (D.N * D.K))) ≤ (S 0).length) :
    (helperPairsP D 0 D.b).run S = helperState S
      ((S 0 ++ (FixedEnc.fun (α := Jh D) (vecE D (Col D.K))).enc
        (encrypt (helperMap D) states (half D) mpk (fun i => (x i).val) (msgR D μ) r).h).drop
          (D.b * (2 * ((D.K + D.K) * (D.N * D.K))))) [] [] := by
  have hr := run_helperPairsP D S h r.s
    (fun t u ↦ mpk.H (helperIndex D hb t, u)) (fun t u ↦ r.eh (helperIndex D hb t, u))
    0 D.b [] [] hs h1 hg h5 h6
    (by rw [helperBlocks_codec D hb (matE D (Fin 2) (Col D.K)) mpk.H, List.append_nil]; exact hH)
    (by rw [helperBlocks_codec D hb (vecE D (Col D.K)) r.eh, List.append_nil]; exact hE) hout
  rw [helperPairs_codec D states hb mpk x μ r] at hr
  exact hr

end AdvancedEncryption.ExpLUT.Prog.EncW.Layer
