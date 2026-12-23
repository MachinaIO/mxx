import MxxImplPEExpLUT.Core.Utils.Game.Bridge

namespace AdvancedEncryption.PE.Generic

open SigabaNeo Cslib

variable {U : Universe} {PK SK : Type}

open Classical in
/-- The challenger stores the selected attribute and just the public Setup key. -/
noncomputable def publicKeySpec (p : Params) (I : Impl sig) (pub : PK → List Bool)
    (keys : PMF PK) (answer : PK → List Bool → PMF (List Bool))
    (challenge : PK → U.Attr → U.Msg → PMF (List Bool)) : Spec U (U.Attr × PK) where
  setup x := keys.map (x, ·)
  pub v := pub v.2
  key v := answer v.2
  chal v := challenge v.2 v.1
  auth w x := decide (Authorized p I w x)

/-- Replace real key generation by a public law on all adaptive queries and marginalize
the master secret. The observation includes the authorization flag. -/
theorem game_public_key_answers (p : Params) (I : Impl sig) (pub : PK → List Bool) (secret : SK → List Bool)
    (keys : PMF (PK × SK)) (answer : PK → List Bool → PMF (List Bool))
    (setupLaw : setup (U := U) p I = keys.map fun v => (pub v.1,secret v.2))
    (keyLaw : ∀ v ∈ keys.support, ∀ w, keyGen (U := U) p I (secret v.2) w = answer v.1 w)
    (challenge : List Bool → U.Attr → U.Msg → PMF (List Bool)) (A : Machine 3) :
    (game p I challenge A).map (fun r => (r.1,r.2.attr,r.2.msg,r.2.bad)) =
      (A.runWith (oracle (publicKeySpec p I pub (keys.map Prod.fst) answer
        (fun pk => challenge (pub pk)))) (paramsWord U p) {}).map obs := by
  let ch := fun k => challenge (pub k)
  let raw := fun k => keyGen (U := U) p I (secret k)
  let sp := implSpec p I pub keys raw ch
  let projected := publicKeySpec p I pub (keys.map Prod.fst) answer ch
  let f := fun v : U.Attr × PK × SK => (v.1,v.2.1)
  let prog := A.machine.runOracle A.time (paramsWord U p)
  rw [game_eq_generic p I pub secret keys raw ch challenge setupLaw (fun _ _ => rfl) (fun _ _ _ => rfl)]
  have same := runWith_congr_support sp (projected.comap f sp.setup) rfl
    (fun _ _ _ => rfl) (by
      intro x σ h
      obtain ⟨v,hv,rfl⟩ := (PMF.mem_support_map_iff ..).mp h
      exact funext fun w => (keyLaw v hv w).symm) (fun _ _ _ => rfl) rfl prog
  have out := runWith_comap projected f prog sp.setup (fun x => by
    change ((keys.map (x, ·)).map f) = (keys.map Prod.fst).map (x, ·)
    rw [PMF.map_comp,PMF.map_comp]; rfl)
  change (ProbOracleComp.runWith (oracle sp) prog {}).map obs =
    (ProbOracleComp.runWith (oracle projected) prog {}).map obs
  rw [← same,← out,PMF.map_comp]
  rfl

end AdvancedEncryption.PE.Generic
