import MxxImplPEExpLUT.Core.RingBTVW.LayerDecode
import MxxImplPEExpLUT.Core.RingBTVW.Correctness

namespace AdvancedEncryption.RingBTVW.LayerProgram

open Cslib SigabaNeo.Lattices Matrix Fresh PE.BranchingProgram

variable {N q k n S : ℕ} [NeZero q] (hk : q < 2^k) {Wd Wt : Type}
  [Fintype Wd] [Fintype Wt] (hS : 0 < S)

private noncomputable abbrev settings (N q k n : ℕ) [NeZero q] (hk : q < 2^k) :=
  ringSetting N q k hk (Input n)

/-- Key generation takes the public predicate word and aborts on a rejected encoding. -/
noncomputable def keyLawFromWord (S n : ℕ) (C : List Bool)
    (mpk : MPK (settings N q k n hk) Wd Wt)
    (Tm : Matrix Wt (Col k) (Negacyclic (ZMod q) N))
    (Big Small : Finset (KeyShort Wd Wt (Negacyclic (ZMod q) N))) (hBig : Big.Nonempty)
    (dec : Negacyclic (ZMod q) N → Col k → Negacyclic (ZMod q) N) :
    PMF (Option (KeyShort Wd Wt (Negacyclic (ZMod q) N) × (Col k → Negacyclic (ZMod q) N))) :=
  match readPredicate S n C with
  | none => PMF.pure none
  | some pred => keyLaw Big Small hBig dec mpk (realTrap (S := settings N q k n hk) Tm
      (keyMatrix mpk pred))

theorem keyLaw_predicateWord (F : Growing.Program S n)
    (mpk : MPK (settings N q k n hk) Wd Wt)
    (Tm : Matrix Wt (Col k) (Negacyclic (ZMod q) N))
    (Big Small : Finset (KeyShort Wd Wt (Negacyclic (ZMod q) N))) (hBig : Big.Nonempty)
    (dec : Negacyclic (ZMod q) N → Col k → Negacyclic (ZMod q) N) :
    keyLawFromWord hk S n (predicateWord hS F) mpk Tm Big Small hBig dec =
    keyLaw Big Small hBig dec mpk (realTrap (S := settings N q k n hk) Tm
      (keyMatrix mpk (registerPredicate hS F))) := by
  rw [keyLawFromWord, read_predicateWord]

/-- Decryption evaluates the same output wire from which the key matrix was derived. -/
theorem decrypt_identity (mpk : MPK (settings N q k n hk) Wd Wt)
    (F : Growing.Program S n) (x : Growing.Attribute n) (ha : Growing.output hS n F x = false)
    (M : Bool) (r : EncCoins (settings N q k n hk) Wd Wt)
    (sk : SecretKey Wd Wt (R := Negacyclic (ZMod q) N) (k := k))
    (hsk : ValidKey mpk (registerPredicate hS F) sk) :
    decryptRaw mpk (registerPredicate hS F) sk (encrypt mpk (inputBits x) M r) =
      (if M then (settings N q k n hk).half else 0) +
        noise mpk (inputBits x) (registerPredicate hS F) sk r := by
  apply decryptRaw_eq (ringSetting_fhatCorrect hk _) _ _ _ _ _ _ hsk
  have h := Circuit.eval_bits (R := Negacyclic (ZMod q) N) (inputBits x)
    ((registerPredicate hS F).1.circuit (registerPredicate hS F).2)
  rw [SLP.evalBool_circuit, registerPredicate_eval, ha] at h
  exact h.trans (by simp)

end AdvancedEncryption.RingBTVW.LayerProgram
