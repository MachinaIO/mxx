import MxxImplPEExpLUT.Core.RingBTVW.LayerDecryption
import SigabaNeoStd.Machines.Prog.BoundedInput
import MxxImplPEExpLUT.Core.RingBTVW.LayerKeyMachine
import MxxImplPEExpLUT.Core.RingBTVW.LayerEncryptionLaw
import MxxImplPEExpLUT.Core.RingBTVW.LayerRecovery

namespace AdvancedEncryption.RingBTVW.LayerProgram

open SigabaNeo SigabaNeo.Encode SigabaNeo.Lattices SigabaNeo.Tape Fresh Family PE.BranchingProgram

/-- Check the entire request length before running the public key sampler. -/
noncomputable def guardedKeyMachine (S : ℕ) (hS : 0 < S) (n : ℕ) : Machine :=
  (Tape.Prog.boundedInput (keyInputBound S hS n)).andThenGuard (publicKeyMachine S hS n)

theorem guardedKey_run {S : ℕ} (hS : 0 < S) (n : ℕ) (pk e r) (w : List Bool) :
    let m := parameterIndex S n
    let c := config m (predicateBound S n)
    let x := encodeTuple [PE.paramsWord (Growing.univ S hS n) (linearUseParams n),
      (masterCodec n (digit_capacity m) c).enc (pk,e,r),w]
    (guardedKeyMachine S hS n).run x =
      if w.length ≤ predicateBound S n then (publicKeyMachine S hS n).run x else PMF.pure [] := by
  intro m c x
  have size : x.length ≤ keyInputBound S hS n ↔ w.length ≤ predicateBound S n := by
    let bits {α : Type} {b : ℕ} (_ : FixedEnc α b) := b
    change x.length ≤ (2*(PE.paramsWord (Growing.univ S hS n) (linearUseParams n)).length+1) +
      ((2*bits (masterCodec n (digit_capacity m) c)+1)+(2*predicateBound S n+1)) ↔ _
    simp only [bits,x,Tape.Prog.encodeTuple_cons,Tape.Prog.encodeTuple_nil,List.length_append,
      Tape.Prog.length_frame,List.length_nil,FixedEnc.length,Nat.add_zero]
    dsimp only [c,m]
    omega
  rw [guardedKeyMachine,Machine.run_andThenGuard,Tape.Prog.boundedInput_run,PMF.pure_bind]
  by_cases h : w.length ≤ predicateBound S n <;> simp [size,h]

noncomputable def implementation (S : ℕ) (hS : 0 < S) (n : ℕ) : Impl PE.sig where
  machine
    | .setup => setupMachine S hS n
    | .enc => Encryption.machine S hS n
    | .keyGen => guardedKeyMachine S hS n
    | .dec => Decryption.machine S n hS
    | .eval => publicEval S n (evalBound S hS n)
  deterministic a h := by
    cases a
    · cases h
    · cases h
    · cases h
    · exact Decryption.deterministic S n hS
    · exact publicEval_deterministic S n _

theorem implementation_expressive (S : ℕ) (hS : 0 < S) (n : ℕ) :
    PE.Expressive (Growing.univ S hS n) (linearUseParams n) (implementation S hS n) :=
  expressive hS _ rfl

namespace Operations

variable (S : ℕ) (hS : 0 < S) (n : ℕ)
private abbrev idx := parameterIndex S n
private noncomputable abbrev cfg := config (idx S n) (predicateBound S n)
private abbrev cap := digit_capacity (idx S n)

theorem setup :
    PE.setup (U := Growing.univ S hS n) (linearUseParams n) (implementation S hS n) =
      (setupKeys (idx S n) n (predicateBound S n)).map fun v =>
        ((publicCodec n (cap S n) (cfg S n)).enc v.1,(masterCodec n (cap S n) (cfg S n)).enc v.2) := by
  unfold PE.setup
  rw [PE.run_of_machine _ _ _ _ _ _ (fun _ => rfl) (setup_run S hS n),PMF.map_comp]
  rfl

theorem enc (pk) (x : Growing.Attribute n) (b : Bool) :
    PE.enc (U := Growing.univ S hS n) (linearUseParams n) (implementation S hS n)
        ((publicCodec n (cap S n) (cfg S n)).enc pk) x b =
      (encryptionCoins (idx S n) n (predicateBound S n)).map fun r =>
        (Encryption.ciphertextCodec (cap S n) (cfg S n) n).enc (encrypt pk (inputBits x) b r) := by
  unfold PE.enc
  rw [PE.run_of_machine _ _ _ _ _ _ (fun _ => rfl) (Encryption.enc_run S hS n pk x b)]
  exact PMF.map_comp ..

variable {S} {t : ℕ}

theorem keyGen_registers (exec : RegisterExecution S (t+1)) (C : List Bool)
    (accepted : readPredicate S (t+1) C = some exec.predicate) (w : List Bool)
    (hw : w.length ≤ predicateBound S (t+1)) (same : KeyFront.registerWord S (t+1) w = exec.word) (pk e r) :
    let n := t+1
    PE.keyGen (U := Growing.univ S hS n) (linearUseParams n) (implementation S hS n)
        ((masterCodec n (cap S n) (cfg S n)).enc (pk,e,r)) w =
      (keyLawFromWord (cap S n) S n C pk (trapMat e r)
        (cfg S n).Big (cfg S n).Small (cfg S n).hBig (cfg S n).dec).map fun o =>
        (publicCodec n (cap S n) (cfg S n)).enc pk ++ (keyEnc (cfg S n)).enc (keyOfOutput o) := by
  intro n
  unfold PE.keyGen
  change readPredicate S n C = some exec.predicate at accepted
  simp only [keyLawFromWord,accepted]
  have hg := guardedKey_run hS n pk e r w
  change w.length ≤ predicateBound S n at hw
  dsimp only at hg
  rw [if_pos hw] at hg
  rw [PE.run_of_machine _ _ _ _ _ _ (fun _ => rfl) (hg.trans (publicKeyMachine_law_word hS exec w hw same pk e r)),PMF.map_comp]
  rfl

theorem keyGen (F : Growing.Program S (t+1)) (pk e r) :
    let n := t+1
    PE.keyGen (U := Growing.univ S hS n) (linearUseParams n) (implementation S hS n)
        ((masterCodec n (cap S n) (cfg S n)).enc (pk,e,r)) (predicateWord hS F) =
      (keyLawFromWord (cap S n) S n (predicateWord hS F) pk (trapMat e r)
        (cfg S n).Big (cfg S n).Small (cfg S n).hBig (cfg S n).dec).map fun o =>
        (publicCodec n (cap S n) (cfg S n)).enc pk ++ (keyEnc (cfg S n)).enc (keyOfOutput o) :=
  keyGen_registers hS (.compiled hS F) _ (read_predicateWord hS F) _ (predicateWord_bound hS F) (KeyFront.registerWord_compiled hS F) pk e r

theorem dec_registers (exec : RegisterExecution S (t+1)) (w : List Bool)
    (hw : w.length ≤ predicateBound S (t+1)) (same : KeyFront.registerWord S (t+1) w = exec.word) (pk sk ct) :
    let n := t+1
    PE.dec (U := Growing.univ S hS n) (linearUseParams n) (implementation S hS n)
        ((publicCodec n (cap S n) (cfg S n)).enc pk ++ (keyEnc (cfg S n)).enc sk)
        w ((Encryption.ciphertextCodec (cap S n) (cfg S n) n).enc ct) =
      PMF.pure [decodeBit (cfg S n).hN (RingBTVW.decryptRaw pk exec.predicate sk ct)] := by
  intro n
  unfold PE.dec Impl.run
  rw [show (implementation S hS n).machine .dec = Decryption.machine S n hS from rfl,Decryption.machine_law_word hS exec w hw same pk sk ct,
    PMF.pure_map,PMF.pure_map]
  change PMF.pure ((decodeTuple 1 (encodeTuple [[_]])).getD 0 []) = _
  exact congrArg (fun z : List (List Bool) => PMF.pure (z.getD 0 [])) (decodeTuple_encodeTuple [[_]])

theorem dec (F : Growing.Program S (t+1)) (pk sk ct) :
    let n := t+1
    PE.dec (U := Growing.univ S hS n) (linearUseParams n) (implementation S hS n)
        ((publicCodec n (cap S n) (cfg S n)).enc pk ++ (keyEnc (cfg S n)).enc sk)
        (predicateWord hS F) ((Encryption.ciphertextCodec (cap S n) (cfg S n) n).enc ct) =
      PMF.pure [decodeBit (cfg S n).hN (RingBTVW.decryptRaw pk (registerPredicate hS F) sk ct)] :=
  dec_registers hS (.compiled hS F) _ (predicateWord_bound hS F) (KeyFront.registerWord_compiled hS F) pk sk ct

private theorem experiment_map {V O R : Type} {W : Type} (initial : PMF V) (coins : PMF R)
    (pub master : V → W) (out : V → O → W) (cipher : V → R → W)
    (key : W → PMF W) (enc : W → PMF W) (dec : W → W → PMF W)
    (output : V → PMF O) (recognize : W → Bool) (answer : V → O → R → Bool)
    (hk : ∀ v, key (master v) = (output v).map (out v))
    (he : ∀ v, enc (pub v) = coins.map (cipher v))
    (hd : ∀ v ∈ initial.support, ∀ o r,
      (dec (out v o) (cipher v r)).map recognize = PMF.pure (answer v o r)) :
    (((initial.map fun v => (pub v,master v)).bind fun p =>
      (key p.2).bind fun sk => (enc p.1).bind fun ct => dec sk ct).map recognize) =
      initial.bind fun v => (output v).bind fun o => coins.map (answer v o) := by
  rw [PMF.bind_map, PMF.map_bind]
  apply Cslib.Probability.PMF.bind_congr_on_support
  intro v hv
  simp only [Function.comp_apply, hk, PMF.bind_map, PMF.map_bind, he]
  apply congrArg ((output v).bind)
  funext o
  apply congrArg coins.bind
  funext r
  exact hd v hv o r

set_option maxHeartbeats 3000000 in
set_option backward.isDefEq.respectTransparency false in
/-- The harness experiment on a compiled predicate has the scheme's recovery law. -/
theorem decryptLaw_registers (exec : RegisterExecution S (t+1)) (C : List Bool)
    (accepted : readPredicate S (t+1) C = some exec.predicate) (w : List Bool)
    (hw : w.length ≤ predicateBound S (t+1)) (same : KeyFront.registerWord S (t+1) w = exec.word) (x : Growing.Attribute (t+1)) (b : Bool) :
    let n := t+1
    (PE.decryptLaw (Growing.univ S hS n) (linearUseParams n) (implementation S hS n) x w b).map
      (fun w => decide (w = [b])) = recovery S n C exec.predicate x b := by
  intro n
  unfold PE.decryptLaw recovery
  simp only [Cslib.Probability.PMF.monad_bind_eq_bind,setup]
  apply experiment_map (setupKeys (idx S n) n (predicateBound S n))
    (encryptionCoins (idx S n) n (predicateBound S n))
    (fun v => (publicCodec n (cap S n) (cfg S n)).enc v.1)
    (fun v => (masterCodec n (cap S n) (cfg S n)).enc v.2)
    (key := fun master => PE.keyGen (U := Growing.univ S hS n) (linearUseParams n) (implementation S hS n) master w)
    (enc := fun w => PE.enc (U := Growing.univ S hS n) (linearUseParams n) (implementation S hS n) w x b)
    (dec := fun sk ct => PE.dec (U := Growing.univ S hS n) (linearUseParams n) (implementation S hS n) sk w ct)
    (output := fun v => keyLawFromWord (cap S n) S n C v.2.1 (trapMat v.2.2.1 v.2.2.2)
      (cfg S n).Big (cfg S n).Small (cfg S n).hBig (cfg S n).dec)
    (recognize := fun w => decide (w = [b]))
    (answer := fun v o r => decide (decodeBit (cfg S n).hN (RingBTVW.decryptRaw v.1
      exec.predicate (keyOfOutput o) (encrypt v.1 (inputBits x) b r)) = b))
    (out := fun v o => (publicCodec n (cap S n) (cfg S n)).enc v.2.1 ++
    (keyEnc (cfg S n)).enc (keyOfOutput o))
    (cipher := fun v r => (Encryption.ciphertextCodec (cap S n) (cfg S n) n).enc
      (encrypt v.1 (inputBits x) b r))
  · rintro ⟨pk,mpk,e,r⟩
    exact keyGen_registers hS exec C accepted w hw same mpk e r
  · intro v
    exact enc S hS n v.1 x b
  · intro v hv o r
    have hm := (msk_trapdoor (S := ringAt (idx S n) n) _ _ hv).2
    change v.2.1 = v.1 at hm
    rw [hm, dec_registers hS exec w hw same v.1 (keyOfOutput o) (encrypt v.1 (inputBits x) b r), PMF.pure_map]
    simp

theorem decryptLaw_recovery (F : Growing.Program S (t+1)) (x : Growing.Attribute (t+1)) (b : Bool) :
    let n := t+1
    let C := predicateWord hS F
    (PE.decryptLaw (Growing.univ S hS n) (linearUseParams n) (implementation S hS n) x C b).map
      (fun w => decide (w = [b])) = recovery S n C (registerPredicate hS F) x b :=
  decryptLaw_registers hS (.compiled hS F) _ (read_predicateWord hS F) _ (predicateWord_bound hS F) (KeyFront.registerWord_compiled hS F) x b

end Operations
end AdvancedEncryption.RingBTVW.LayerProgram
