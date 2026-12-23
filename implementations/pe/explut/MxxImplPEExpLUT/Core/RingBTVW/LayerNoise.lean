import MxxImplPEExpLUT.Core.RingBTVW.Family.Parameters
import MxxImplPEExpLUT.Core.RingBTVW.LayerCorrect

/-! Noise margins for the compiled register predicate at all layer counts. -/
namespace AdvancedEncryption.RingBTVW.LayerProgram

open Cslib SigabaNeo.Lattices PE.BranchingProgram Family Fresh
open Concrete (pow_le_pow' pow_mul_le)

/-- Choose the dyadic lattice scale to cover the number of register instructions. -/
def parameterIndex (S n : ℕ) := 128*(3+n*(S*1020))

theorem depth_le_scale {S n} (hS : 0 < S) (F : Growing.Program S n) :
    SLP.depth (registerPredicate hS F).1 (registerPredicate hS F).2 ≤ scale (parameterIndex S n) := by
  apply (SLP.depth_le_length ..).trans
  rw [registerPredicate, RP.length_pred]
  have h := index_le (parameterIndex S n)
  unfold parameterIndex at h
  exact (registers_bound hS F).trans (by unfold parameterIndex; omega)

private theorem log_square (r : ℕ) : (r+1)^2 ≤ 4*2^r := by
  induction r with
  | zero => decide
  | succ r ih =>
    rw [pow_succ 2]
    rcases r with _ | _ | r
    · decide
    · decide
    · calc
        _ ≤ 2*(r+1+1+1)^2 := by ring_nf; omega
        _ ≤ _ := (Nat.mul_le_mul_left 2 ih).trans_eq (by ring)

private theorem gsw_linear (m : ℕ) :
    gswFactor (Fintype.card (Col (digits m))*degree m) (degree m) (digits m) ≤ 2^(193760*scale m) := by
  let r := roundLog m+1
  have hk : digits m ≤ 2^(28*r) := by
    unfold digits modulusBits
    have hp := Nat.one_le_two_pow (n := 27+2*roundLog m)
    apply le_trans _ (Nat.pow_le_pow_right (by decide) (show 27+2*roundLog m+1 ≤ 28*r by dsimp [r]; omega))
    rw [pow_succ]; omega
  have hN : degree m ≤ 2^(36*r) := by
    apply Nat.pow_le_pow_right (by decide)
    dsimp [r]; omega
  have hr : 0 < r := Nat.succ_pos _
  have h := Params.Gen.gswFactor_le hk hN (by omega) (m := 722*r) (g := 48440*r^2)
    (by omega) (by nlinarith [Nat.le_self_pow (by decide : 2 ≠ 0) r])
  apply h.trans (pow_le_pow' _)
  have hs : r^2 ≤ 4*scale m := log_square _
  omega

private theorem gsw_layers (m : ℕ) :
    gswFactor (Fintype.card (Col (digits m))*degree m) (degree m) (digits m) ^ scale m
      ≤ 2^(51055760*(scale m)^2) :=
  Params.Gen.gswPow_le (gsw_linear m) (by nlinarith : 193760*scale m*scale m ≤ 51055760*(scale m)^2) le_rfl

theorem sim_shift_of_depth {S n} (pred : SLP (Input n) × Wire (Input n))
    (depth : SLP.depth pred.1 pred.2 ≤ scale (parameterIndex S n)) :
    let m := parameterIndex S n
    simTrapBound (degree m) (digits m) (SLP.depth pred.1 pred.2)
      ≤ 2^(shiftBits m) := by
  let m := parameterIndex S n
  apply Params.Gen.simTrapBound_le (wn_le m) (row_le m) (gsw_layers m) depth
  change 65*scale m + 159*scale m + 51055760*(scale m)^2 ≤ 51055984*(scale m)^2
  have := Nat.le_self_pow (by decide : 2 ≠ 0) (scale m)
  omega

theorem noise_ok_of_depth {S n} (pred : SLP (Input n) × Wire (Input n))
    (depth : SLP.depth pred.1 pred.2 ≤ scale (parameterIndex S n)) :
    let m := parameterIndex S n
    4 * noiseBound (Wd := Fin (columns m)) (Wt := TrapCol (digits m)) (N := degree m)
      (digit_capacity m) (2^floodBits m) (2^boxBits m) pred + 2 < 2^modulusBits m := by
  let m := parameterIndex S n
  have hs := scale_pos m
  have hsq := Nat.le_self_pow (by decide : 2 ≠ 0) (scale m)
  have hT := Params.Gen.card_trapCol_le (digits_le m) (by omega) (e := 31*scale m) (by omega)
  have hE := Params.Gen.E_le (columns_le m) (degree_le m) (floodBits m)
    (e := 869*scale m) (by simp only [floodBits]; omega)
  apply Params.Gen.noise_ok (digit_capacity m) (floodBits m) _ depth _
    (wn_le m) (row_le m) (gsw_layers m) hE
    (pow_mul_le (pow_mul_le hT (degree_le m)) (le_refl (2^(floodBits m)))) le_rfl
  · simp only [floodBits]; omega
  · rw [modulusBits_eq]; unfold boxBits
    change 65*scale m+159*scale m+51055760*(scale m)^2+869*scale m+51056224*(scale m)^2+6 ≤ 2^27*(scale m)^2
    omega

theorem read_depth {S n C p w} (h : readPredicate S n C = some (p,w)) :
    SLP.depth p w ≤ scale (parameterIndex S n) := by
  have hl := (read_sound h).1
  have hs := index_le (parameterIndex S n)
  unfold parameterIndex at hs
  exact (SLP.depth_le_length ..).trans (hl.trans (by unfold parameterIndex; omega))

private noncomputable abbrev settingAt (S n : ℕ) := ringSetting (degree (parameterIndex S n))
  (2^modulusBits (parameterIndex S n)) (digits (parameterIndex S n)) (digit_capacity _) (Input n)

/-- On every accepted public word, the decoder recovers an authorized bit for
valid short keys and bounded encryption coins. -/
theorem decrypt_word {S n C p w} (accepted : readPredicate S n C = some (p,w))
    (x : Growing.Attribute n) (ha : circuitBit S n C (Growing.encAttribute n x) = false)
    (msg : Bool)
    (mpk : MPK (settingAt S n) (Fin (columns (parameterIndex S n))) (TrapCol (digits (parameterIndex S n))))
    (r : EncCoins (settingAt S n) (Fin (columns (parameterIndex S n))) (TrapCol (digits (parameterIndex S n))))
    (sk : SecretKey (Fin (columns (parameterIndex S n))) (TrapCol (digits (parameterIndex S n)))
      (R := Negacyclic (ZMod (2^modulusBits (parameterIndex S n))) (degree (parameterIndex S n))) (k := digits (parameterIndex S n)))
    (valid : ValidKey mpk (p,w) sk)
    (e : cnorm r.e' ≤ 2^floodBits (parameterIndex S n))
    (e₀ : rnorm r.e₀ ≤ 2^floodBits (parameterIndex S n)) (e₁ : rnorm r.e₁ ≤ 2^floodBits (parameterIndex S n))
    (small : ∀ i c c', cnorm (r.Rm i c c') ≤ 1) (ej : ∀ j, rnorm (r.ej j) ≤ 2^floodBits (parameterIndex S n))
    (k₀ : ∀ c d, cnorm (sk.k₀ c d) ≤ 2^boxBits (parameterIndex S n))
    (k₁ : ∀ c d, cnorm (sk.k₁ c d) ≤ 2^boxBits (parameterIndex S n))
    (k₂ : ∀ c d, cnorm (sk.k₂ c d) ≤ 2^boxBits (parameterIndex S n)) :
    decodeBit (Nat.two_pow_pos _) (decryptRaw mpk (p,w) sk
      (encrypt mpk (inputBits x) msg r)) = msg := by
  have he := (read_sound accepted).2 (inputBits x)
  rw [input_encoding] at he
  exact decrypt_correct_of_bounds (digit_capacity _) (Nat.two_pow_pos _)
    (by rw [Fintype.card_fin]; exact Nat.two_pow_pos _) mpk (inputBits x) msg r _ sk valid
    (he.symm.trans ha) _ _ e e₀ e₁ small ej k₀ k₁ k₂ (noise_ok_of_depth (p,w) (read_depth accepted))

end AdvancedEncryption.RingBTVW.LayerProgram
