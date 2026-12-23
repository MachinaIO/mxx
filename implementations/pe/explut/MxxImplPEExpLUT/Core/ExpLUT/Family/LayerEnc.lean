import MxxPrimitives.PECore.ExpLUT.Family.LayerParameters
import MxxImplPEExpLUT.Core.ExpLUT.Prog.LayerEncMachine

namespace AdvancedEncryption.ExpLUT.LayerFamily

open SigabaNeo SigabaNeo.Encode PE PE.BranchingProgram Prog

/-- Public encryption for t+1 layers, with the same dimensions and header as Setup. -/
noncomputable def encMachine (S : ℕ) (hS : 0 < S) (t : ℕ) : Machine :=
  EncW.Layer.encryptionMachine (dimensions (address S) (t+1)) t S
    (paramsWord (Growing.univ S hS (t+1)) (linearUseParams (t+1))) 16 6 (floodBits (address S) (t+1))

theorem enc_run (S : ℕ) (hS : 0 < S) (t : ℕ) :
    let D := dimensions (address S) (t+1)
    let header := paramsWord (Growing.univ S hS (t+1)) (linearUseParams (t+1))
    ∀ (pk : MPK (setting D) (Wb D) (Jh D) (Fin (t+1))) (x : Growing.Attribute (t+1)) (msg : Bool),
      (encMachine S hS t).run
          (encodeTuple [header, (mpkEncAt D (t+1)).enc pk, Growing.encAttribute (t+1) x, [msg]]) =
        (encLaw (setting D) (Wb D) (Jh D) (Fin (t+1)) (cbdR D 16) (cbdR D 16)
          (floodR D (floodBits (address S) (t+1))) (helperMap D) S (half D) pk
          (fun i => (x i).val) (msgR D msg)).map (fun ct => encodeTuple [(ctEncAt D (t+1)).enc ct]) := by
  dsimp only
  intro pk x msg
  let b := address S
  let D := dimensions b (t+1)
  have hu : 1 ≤ unitSize b (t+1) := Nat.mul_pos (by omega : 0 < b+16) (Nat.succ_pos _)
  have hu2 := Nat.le_self_pow (by decide : 2 ≠ 0) (unitSize b (t+1))
  have hb : 0 < b := Nat.clog_pos (by decide) (show 1 < S*256 by omega)
  have ha : S*256 ≤ 2^b := Nat.le_pow_clog (by decide) _
  have hr : 2^b ≤ D.N := Nat.pow_le_pow_right (by decide : 0 < 2)
    (show b ≤ ringBits b (t+1) by unfold ringBits; omega)
  have hn : 2 ≤ D.N := (show 2^1 ≤ 2^b from Nat.pow_le_pow_right (by decide) hb).trans hr
  apply EncW.Layer.encryption_run _ t S _ (by decide) _ (by decide) _ hb hn _ pk x msg
  · change 6 ≤ 1024*(unitSize b (t+1))^2
    omega
  · change 16*unitSize b (t+1) < 1024*(unitSize b (t+1))^2
    omega
  · change S*128 ≤ 2*D.N
    omega

end AdvancedEncryption.ExpLUT.LayerFamily
