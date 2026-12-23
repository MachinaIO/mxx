import MxxImplPEExpLUT.Core.RingBTVW.LayerPublicEval
import MxxImplPEExpLUT.Core.RingBTVW.LayerSampling

/-! Recovery probability after sampling the honest setup, key and encryption randomness. -/
namespace AdvancedEncryption.RingBTVW.LayerProgram

open Cslib SigabaNeo SigabaNeo.Lattices Matrix Family Fresh PE.BranchingProgram
open scoped ENNReal

/-- Real key generation and decryption for a decoded public predicate. -/
noncomputable def recovery (S n : ℕ) (C : List Bool) (pred : SLP (Input n) × Wire (Input n))
    (x : Growing.Attribute n) (b : Bool) : PMF Bool :=
  let m := parameterIndex S n
  let L := predicateBound S n
  let c := config m L
  (setupKeys m n L).bind fun v =>
    (keyLawFromWord (digit_capacity m) S n C v.2.1 (trapMat v.2.2.1 v.2.2.2) c.Big c.Small c.hBig c.dec).bind
      fun o => (encryptionCoins m n L).map fun r =>
        decide (decodeBit c.hN (decryptRaw v.1 pred (keyOfOutput o) (encrypt v.1 (inputBits x) b r)) = b)

set_option maxHeartbeats 3000000 in
theorem recovery_probability {S n C pred} (hS : 0 < S) (accepted : readPredicate S n C = some pred)
    (x : Growing.Attribute n) (ha : circuitBit S n C (Growing.encAttribute n x) = false)
    (b : Bool) :
    1 - ((2 : ℝ≥0∞)^n)⁻¹ ≤ recovery S n C pred x b true := by
  let m := parameterIndex S n
  let L := predicateBound S n
  let c := config m L
  have hidx : n ≤ m := by
    have hs : 1 ≤ S * 1020 := by omega
    have := Nat.mul_le_mul_left n hs
    dsimp [m, parameterIndex]
    omega
  unfold recovery
  apply PMF.bind_apply_ge
  intro v hv
  obtain ⟨hT, hm⟩ := msk_trapdoor (S := ringAt m n) _ v hv
  let T := realTrap (S := ringAt m n) (Wd := Fin (columns m)) (trapMat v.2.2.1 v.2.2.2)
    (keyMatrix v.1 pred)
  have shift := trapdoor_shift m n L v hv (keyMatrix v.1 pred)
  have hf := (read_sound accepted).2 (inputBits x)
  rw [input_encoding] at hf
  have fail := decrypt_fail_le (digit_capacity m) c.hN (by rw [Fintype.card_fin]; exact Nat.two_pow_pos _)
    v.1 (inputBits x) b pred (hf.symm.trans ha)
    c.Big c.Small c.hBig c.dec (decomp_ok m L) T (by
      intro z
      dsimp [T]
      rw [shortMap_realTrap v.1 _ hT, gadgetMap_eq, Matrix.sub_mulVec]
      exact sub_add_cancel ..)
    (fun y hy u => shifted_into_big m L hy (shift u))
    (encryptionCoins m n L) (2^floodBits m) (2^boxBits m) (by
      intro y hy
      obtain ⟨h₀,h₁⟩ := cnorm_of_mem_keyBall (show y ∈ (config m L).Small from hy)
      exact ⟨fun i => (h₀ i).trans (radius_le m), fun i => (h₁ i).trans (radius_le m)⟩)
    (fun u i => (decomp_short m L u i).trans Nat.one_le_two_pow)
    (encryption_short m n L) (noise_ok_of_depth pred (read_depth accepted))
  have hab := boxSample_none_le c.Big c.hBig c.Small (shortMap v.1) c.dec T v.1.p (inner m)
    (inner_subset m L) (fun y hy u => shifted_into_small m L hy (shift u))
  change 1 - _ ≤ ((keyLawFromWord (digit_capacity m) S n C v.2.1
    (trapMat v.2.2.1 v.2.2.2) c.Big c.Small c.hBig c.dec).bind fun o =>
      (encryptionCoins m n L).map fun r => decide (decodeBit c.hN
        (decryptRaw v.1 pred (keyOfOutput o) (encrypt v.1 (inputBits x) b r)) = b)) true
  simp only [keyLawFromWord, accepted, hm]
  rw [PMF.apply_true_eq]
  apply tsub_le_tsub_left _ 1
  exact fail.trans (hab.trans ((abort_le_index m L).trans (ENNReal.inv_le_inv.mpr
    (pow_le_pow_right₀ one_le_two hidx))))

/-- Every publicly authorized input admits a decoded circuit and satisfies the
recovery guarantee under the joint honest sampling law. -/
theorem authorized_recovery {S n} (hS : 0 < S) (impl : Impl PE.sig)
    (eval : impl.machine .eval = publicEval S n (evalBound S hS n))
    (C : List Bool) (x : Growing.Attribute n)
    (authorized : PE.Authorized (U := Growing.univ S hS n) (linearUseParams n) impl C x) :
    ∃ pred, readPredicate S n C = some pred ∧ ∀ b,
      1 - ((2 : ℝ≥0∞)^n)⁻¹ ≤ recovery S n C pred x b true := by
  obtain ⟨ok, _, hval⟩ := (public_authorized hS impl eval C x).mp authorized
  cases h : readPredicate S n C with
  | none => simp [h] at ok
  | some pred => exact ⟨pred, rfl, recovery_probability hS h x hval⟩

end AdvancedEncryption.RingBTVW.LayerProgram
