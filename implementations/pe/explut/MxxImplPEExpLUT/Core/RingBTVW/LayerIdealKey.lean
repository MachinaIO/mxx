import MxxImplPEExpLUT.Core.RingBTVW.LayerImplementation

namespace AdvancedEncryption.RingBTVW.LayerProgram

open SigabaNeo SigabaNeo.Lattices Matrix Family Fresh PE.BranchingProgram

set_option maxHeartbeats 3200000
set_option backward.isDefEq.respectTransparency false
set_option maxRecDepth 12000

/-- For each setup outcome and every bounded byte string, the submitted KeyGen
has a law determined by the public key and the decoded register circuit. -/
theorem keyGen_ideal {S t : ℕ} (hS : 0 < S) (w : List Bool)
    (hw : w.length ≤ predicateBound S (t+1)) :
    let n := t+1
    let m := parameterIndex S n
    let L := predicateBound S n
    let c := config m L
    let hk := digit_capacity m
    ∀ v ∈ (setupKeys m n L).support,
      PE.keyGen (U := Growing.univ S hS n) (linearUseParams n) (implementation S hS n)
          ((masterCodec n hk c).enc v.2) w =
        (idealKeyLaw c.Big c.Small c.hBig c.dec v.1
          (keyMatrix v.1 (RegisterExecution.decoded S n w).predicate)).map fun o =>
          (publicCodec n hk c).enc v.1 ++ (keyEnc c).enc (keyOfOutput o) := by
  intro n m L c hk v hv
  obtain ⟨hT,hm⟩ := msk_trapdoor (S := ringAt m n) _ v hv
  let exec := RegisterExecution.decoded S n w
  let Bf := keyMatrix v.1 exec.predicate
  let T := realTrap (S := ringAt m n) (Wd := Fin (columns m)) (trapMat v.2.2.1 v.2.2.2) Bf
  have shift := trapdoor_shift m n L v hv Bf
  have cov : GoodTrap (S := ringAt m n) (Wd := Fin (columns m)) c.Big c.Small c.dec v.1 Bf T := by
    constructor
    · intro z
      dsimp [T,Bf]
      rw [shortMap_realTrap v.1 _ hT, gadgetMap_eq, Matrix.sub_mulVec]
      exact sub_add_cancel ..
    · exact fun y hy u => shifted_into_big m L hy (shift u)
  have law := publicKeyMachine_law_word hS exec w hw (KeyFront.registerWord_eq ..)
    v.2.1 v.2.2.1 v.2.2.2
  have guard := guardedKey_run hS n v.2.1 v.2.2.1 v.2.2.2 w
  dsimp only at guard
  rw [if_pos (show w.length ≤ predicateBound S n from hw)] at guard
  replace law := guard.trans law
  rw [hm] at law
  unfold PE.keyGen
  rw [show v.2 = (v.1,v.2.2.1,v.2.2.2) by rw [← hm]]
  rw [PE.run_of_machine _ _ _ _ _ _ (fun _ => rfl) law, PMF.map_comp]
  rw [← keyLaw_eq_ideal (S := ringAt m n) (Wd := Fin (columns m)) c.Big c.Small c.hBig c.dec (decomp_ok m L) v.1 Bf T cov]
  rfl

/-- Oversized oracle queries produce the empty response for every master secret. -/
theorem keyGen_long {S : ℕ} (hS : 0 < S) (n : ℕ) (w : List Bool)
    (hw : predicateBound S n < w.length) (pk e r) :
    let m := parameterIndex S n
    let c := config m (predicateBound S n)
    PE.keyGen (U := Growing.univ S hS n) (linearUseParams n) (implementation S hS n)
      ((masterCodec n (digit_capacity m) c).enc (pk,e,r)) w = PMF.pure [] := by
  intro m c
  have hg := guardedKey_run hS n pk e r w
  dsimp only at hg
  rw [if_neg (Nat.not_le_of_lt hw)] at hg
  unfold PE.keyGen Impl.run
  rw [show (implementation S hS n).machine .keyGen = guardedKeyMachine S hS n from rfl,hg,
    PMF.pure_map,PMF.pure_map]
  change PMF.pure ((decodeTuple 1 []).getD 0 []) = _
  unfold decodeTuple
  rw [dif_neg]
  · rfl
  · rintro ⟨xs,hl,hw⟩
    match xs,hl with
    | [y],_ =>
      have := congrArg List.length hw
      simp [encodeTuple,Turing.MultiTapeTM.length_frame] at this

end AdvancedEncryption.RingBTVW.LayerProgram
