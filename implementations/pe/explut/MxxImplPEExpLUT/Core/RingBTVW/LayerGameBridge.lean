import MxxImplPEExpLUT.Core.Utils.Game.JointViews
import MxxImplPEExpLUT.Core.RingBTVW.LayerIdealKey
import MxxImplPEExpLUT.Core.RingBTVW.LayerSimulation
import MxxImplPEExpLUT.Core.Utils.Game.PublicKeys

namespace AdvancedEncryption.RingBTVW.LayerProgram

open SigabaNeo SigabaNeo.Lattices Family Fresh Cslib PE.BranchingProgram
open PE.Generic

set_option maxHeartbeats 2000000
set_option maxRecDepth 12000
set_option backward.isDefEq.respectTransparency false

variable {S : ℕ} (hS : 0 < S) (t : ℕ)
private abbrev n := t+1
private abbrev m := parameterIndex S (n t)
private abbrev L := predicateBound S (n t)
private noncomputable abbrev c := config (m (S := S) t) (L (S := S) t)
private abbrev hk := digit_capacity (m (S := S) t)
private noncomputable abbrev keys := setupKeys (m (S := S) t) (n t) (L (S := S) t)

noncomputable def publicKeyAnswer (S t : ℕ) (pk : MPK (ringAt (m (S := S) t) (n t)) (Fin (columns (m (S := S) t))) (TrapCol (digits (m (S := S) t)))) (w : List Bool) : PMF (List Bool) :=
  let cfg := c (S := S) t
  if w.length ≤ L (S := S) t then
    (idealKeyLaw (S := ringAt (m (S := S) t) (n t)) cfg.Big cfg.Small cfg.hBig cfg.dec pk
      (keyMatrix pk (RegisterExecution.decoded S (n t) w).predicate)).map fun o =>
      (publicCodec (n t) (hk (S := S) t) cfg).enc pk ++ (keyEnc cfg).enc (keyOfOutput o)
  else PMF.pure []

private theorem key_eq (v : (keys (S := S) t).support) (w : List Bool) :
    PE.keyGen (U := Growing.univ S hS (n t)) (linearUseParams (n t)) (implementation S hS (n t))
      ((masterCodec (n t) (hk (S := S) t) (c (S := S) t)).enc v.val.2) w =
      publicKeyAnswer S t v.val.1 w := by
  dsimp only [publicKeyAnswer]
  split
  · exact keyGen_ideal hS w (by assumption) v.val v.property
  · exact keyGen_long hS _ w (Nat.lt_of_not_ge (show ¬ w.length ≤ L (S := S) t by assumption)) v.val.2.1 v.val.2.2.1 v.val.2.2.2

/-- Observations of the submitted game with any challenge kernel depend on the trapdoor
only through the public Setup output. This includes arbitrary adaptive key queries. -/
theorem game_public_keys (challenge : List Bool → (Growing.univ S hS (n t)).Attr →
    (Growing.univ S hS (n t)).Msg → PMF (List Bool)) (A : Machine 3) :
    let U := Growing.univ S hS (n t)
    let p := linearUseParams (n t)
    let I := implementation S hS (n t)
    let pub := (publicCodec (n t) (hk (S := S) t) (c (S := S) t)).enc
    (PE.game p I challenge A).map (fun r => (r.1,r.2.attr,r.2.msg,r.2.bad)) =
      (A.runWith (oracle (publicKeySpec p I pub ((keys (S := S) t).map Prod.fst)
        (publicKeyAnswer S t) (fun pk => challenge (pub pk)))) (PE.paramsWord U p) {}).map obs := by
  intro U p I pub
  exact game_public_key_answers p I pub (masterCodec (n t) (hk (S := S) t) (c (S := S) t)).enc
    (keys (S := S) t) (publicKeyAnswer S t) (Operations.setup S hS (n t))
    (fun v hv => key_eq hS t ⟨v,hv⟩) challenge A

private noncomputable abbrev setting := ringAt (m (S := S) t) (n t)
private abbrev PK := MPK (setting (S := S) t) (Fin (columns (m (S := S) t))) (TrapCol (digits (m (S := S) t)))
private abbrev CT := Ciphertext (setting (S := S) t) (Fin (columns (m (S := S) t))) (TrapCol (digits (m (S := S) t)))

/-- The same challenge query is used throughout the hybrid sequence. Only the
joint distribution of the public key and the zero-message ciphertext varies. -/
noncomputable def shiftedView (S t : ℕ) (μ : Bool) (ct : CT (S := S) t) :=
  (Encryption.ciphertextCodec (hk (S := S) t) (c (S := S) t) (n t)).enc
    {ct with κ := ct.κ + if μ then (setting (S := S) t).half else 0}

noncomputable def jointGame (A : Machine 3) (V : Growing.Attribute (n t) → PMF (PK (S := S) t × CT (S := S) t)) :=
  let U := Growing.univ S hS (n t)
  let p := linearUseParams (n t)
  (A.runWith (oracle (jointViewSpec (U := U) p (implementation S hS (n t))
    (publicCodec (n t) (hk (S := S) t) (c (S := S) t)).enc (publicKeyAnswer S t)
    (shiftedView S t) V)) (PE.paramsWord U p) {}).map obs

noncomputable def realJoint (S t : ℕ) (x : Growing.Attribute (n t)) : PMF (PK (S := S) t × CT (S := S) t) :=
  ((keys (S := S) t).map Prod.fst).bind fun pk =>
    (encryptionCoins (m (S := S) t) (n t) (L (S := S) t)).map fun r => (pk,encrypt pk (inputBits x) false r)

noncomputable def idealJoint (S t : ℕ) (_ : Growing.Attribute (n t)) : PMF (PK (S := S) t × CT (S := S) t) :=
  ((keys (S := S) t).map Prod.fst).bind fun pk =>
    (simulatorCiphertext (hk (S := S) t) (c (S := S) t) (n t)).map (pk, ·)

/-- The real endpoint uses the implemented encryption distribution for its base ciphertext. -/
theorem real_joint_game (A : Machine 3) :
    (PE.real (Growing.univ S hS (n t)) (linearUseParams (n t)) (implementation S hS (n t)) A).map
      (fun r => (r.1,r.2.attr,r.2.msg,r.2.bad)) = jointGame hS t A (realJoint S t) := by
  unfold PE.real
  rw [game_public_keys hS t]
  apply public_to_joint
  intro pk x μ
  rw [Operations.enc]
  congr 1
  funext r
  cases μ <;> simp [shiftedView,encrypt]

private theorem shift_uniform (μ : Bool) :
    let uniform := simulatorCiphertext (hk (S := S) t) (c (S := S) t) (n t)
    let codec := (Encryption.ciphertextCodec (hk (S := S) t) (c (S := S) t) (n t)).enc
    uniform.map codec = uniform.map (shiftedView S t μ) := by
  intro uniform codec
  let shift (ct : CT (S := S) t) : CT (S := S) t :=
    {ct with κ := ct.κ + if μ then (setting (S := S) t).half else 0}
  have inv : uniform.map shift = uniform := by
    unfold uniform simulatorCiphertext ctU
    simp only [Cslib.Probability.PMF.monad_bind_eq_bind,Cslib.Probability.PMF.monad_pure_eq_pure,
      PMF.map_bind,PMF.pure_map]
    iterate 4 refine congrArg (PMF.bind _) (funext fun _ => ?_)
    exact bind_uniform_equiv (Equiv.addRight (if μ then (setting (S := S) t).half else 0))
      (fun κ => PMF.pure ({ Ψ := _, c₀ := _, c₁ := _, cj := _, κ := κ } : CT (S := S) t))
  exact (congrArg (PMF.map codec) inv).symm.trans (PMF.map_comp ..)

/-- The ideal endpoint uses an independent uniform base ciphertext at every positive layer count. -/
theorem ideal_joint_game (A : Machine 3) :
    (PE.ideal (Growing.univ S hS (n t)) (linearUseParams (n t)) (implementation S hS (n t))
      (simulator S hS (n t)) A).map (fun r => (r.1,r.2.attr,r.2.msg,r.2.bad)) =
      jointGame hS t A (idealJoint S t) := by
  unfold PE.ideal
  rw [game_public_keys hS t]
  apply public_to_joint (base := fun _ _ ct => ct)
  intro pk x μ
  exact (simulate_law S hS (n t) pk).trans (shift_uniform t μ)

end AdvancedEncryption.RingBTVW.LayerProgram
