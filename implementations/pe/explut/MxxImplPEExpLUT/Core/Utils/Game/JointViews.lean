import MxxImplPEExpLUT.Core.Utils.Game.PublicKeys
import MxxImplPEExpLUT.Core.Utils.Game.Coins

namespace AdvancedEncryption.PE.Generic

open SigabaNeo Cslib

variable {U : Universe} {PK CT Coins : Type}
variable (p : Params) (I : Impl sig) (pub : PK → List Bool)
  (answer : PK → List Bool → PMF (List Bool)) (encode : U.Msg → CT → List Bool)

open Classical in
/-- At selection the challenger draws both the public key and a base ciphertext.
The challenge query applies the message to that ciphertext. -/
noncomputable def jointViewSpec (V : U.Attr → PMF (PK × CT)) : Spec U (PK × CT) where
  setup := V
  pub v := pub v.1
  key v := answer v.1
  chal v μ := PMF.pure (encode μ v.2)
  auth w x := decide (Authorized p I w x)

/-- Move the one-shot challenge randomness to selection, retaining the same public
key for every subsequent key query and the same final admissibility flag. -/
theorem public_to_joint (keys : PMF PK) (coins : PMF Coins) (base : U.Attr → PK → Coins → CT)
    (challenge : PK → U.Attr → U.Msg → PMF (List Bool))
    (law : ∀ pk x μ, challenge pk x μ = coins.map (fun r => encode μ (base x pk r)))
    (A : Machine 3) :
    (A.runWith (oracle (publicKeySpec p I pub keys answer challenge)) (paramsWord U p) {}).map obs =
      (A.runWith (oracle (jointViewSpec p I pub answer encode (fun x =>
        keys.bind fun pk => coins.map (fun r => (pk,base x pk r))))) (paramsWord U p) {}).map obs := by
  let sp := publicKeySpec p I pub keys answer challenge
  let f := fun v : (U.Attr × PK) × Coins => (v.1.2,base v.1.1 v.1.2 v.2)
  let g := fun v : U.Attr × PK => fun μ r => encode μ (base v.1 v.2 r)
  let joint := jointViewSpec p I pub answer encode (fun x => keys.bind fun pk => coins.map (fun r => (pk,base x pk r)))
  let prog := A.machine.runOracle A.time (paramsWord U p)
  have eager := runWith_eagerCoins sp coins g (fun v μ => law v.2 v.1 μ) prog
  have img := runWith_comap joint f prog (eagerCoins sp coins g).setup (fun x => by
    change (((keys.map (x, ·)).bind (fun v => coins.map (v, ·))).map f) = _
    simp only [PMF.bind_map, PMF.map_bind, Function.comp_apply, PMF.map_comp]
    rfl)
  have h := congrArg (PMF.map obs) img
  rw [PMF.map_comp] at h
  exact eager.trans h

end AdvancedEncryption.PE.Generic
