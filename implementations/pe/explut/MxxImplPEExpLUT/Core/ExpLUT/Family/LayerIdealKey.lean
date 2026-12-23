import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerOperations
import MxxImplPEExpLUT.Core.Utils.Game.PublicKeys

namespace AdvancedEncryption.ExpLUT.LayerFamily
open SigabaNeo SigabaNeo.Lattices Prog PE.BranchingProgram

set_option maxRecDepth 12000
set_option maxHeartbeats 1800000
set_option backward.isDefEq.respectTransparency false
set_option backward.isDefEq.respectTransparency.types false

private theorem publicLaw (D : Dims) (G : ℕ) (kb : KeyBoxes D) (f : BP (Fin n))
    (v : MPK (setting D) (Wb D) (Jh D) (Fin n) × MSK (setting D) (Wb D) (Jh D) (Fin n))
    (same : v.2.mpk = v.1) (trap : TrapOK v.1 v.2.T) (hc : KbCover kb G)
    (shift : ∀ y p, cnorm (realTrap (S := setting D) (J := Jh D) v.2.T (gadDec y) p) ≤ G) :
    (keyGenLaw kb.Big kb.Small kb.hBig gadDec (helperMap D) v.2 f).map
        (fun k => (mpkEncAt D n).enc v.2.mpk ++ (keyEnc D).enc k) =
      (idealKeyLaw kb.Big kb.Small kb.hBig gadDec (helperMap D) v.1 f).map
        (fun o => (mpkEncAt D n).enc v.1 ++ (keyEnc D).enc (keyOfOutput o)) := by
  rw [keyGenLaw,same,keyLaw_eq_ideal _ _ _ _ gadZ_gadDec _ _ _ _ (realTrap_good _ _ _ _ trap)
    (fun x hx y => hc x hx _ (shift y)),PMF.map_comp]
  rfl

variable {S t : ℕ} (hS : 0 < S)
private abbrev d := dimensions (address S) (t+1)

open Classical in
/-- Public oracle law on the complete serialized predicate domain. -/
noncomputable def publicKeyAnswer (t : ℕ) (pk : MPK (setting (d (S := S) (t := t))) (Wb (d (S := S) (t := t))) (Jh (d (S := S) (t := t))) (Fin (t+1)))
    (w : List Bool) : PMF (List Bool) :=
  let D := d (S := S) (t := t)
  let kb := keyBox (address S) (t+1)
  if h : ∃ F : Growing.Program S (t+1), predicateWord hS (t+1) F = w then
    (idealKeyLaw (S := setting D) kb.Big kb.Small kb.hBig gadDec (helperMap D) pk
      (GrowingBP.program hS h.choose)).map fun o =>
        (mpkEncAt D (t+1)).enc pk ++ (keyEnc D).enc (keyOfOutput o)
  else PMF.pure []

/-- Every adaptive key query on a supported master key has the public oracle law. -/
theorem keyGen_ideal (w : List Bool) :
    let D := d (S := S) (t := t)
    ∀ v ∈ (setupLawAt D (t+1) (χbin D)).support,
      PE.keyGen (U := Growing.univ S hS (t+1)) (linearUseParams (t+1)) (implementation S hS (t+1))
        ((mskEncAt D (t+1)).enc v.2) w = publicKeyAnswer hS t v.1 w := by
  intro D v hv
  let kb := keyBox (address S) (t+1)
  obtain ⟨same,trap,short⟩ := setup_support D (t+1) hv
  unfold publicKeyAnswer
  dsimp only
  split
  · rename_i accepted
    let F := accepted.choose
    have word : predicateWord hS (t+1) F = w := accepted.choose_spec
    have realKey := Operations.keyGen hS F v.2
    dsimp only at realKey
    rw [word] at realKey
    exact realKey.trans (publicLaw D _ kb _ v same trap (cover (address S) (t+1))
      (real_shift (address S) (t+1) v.2.T short))
  · exact Operations.keyGen_invalid hS _ w (by assumption)

attribute [local irreducible] setupLawAt implementation dimensions publicKeyAnswer in
/-- The submitted game has the same observable law when the challenger retains
only the public key and uses it to answer all key queries. -/
theorem game_public_keys (challenge : List Bool → (Growing.univ S hS (t+1)).Attr →
    (Growing.univ S hS (t+1)).Msg → PMF (List Bool)) (A : Machine 3) :
    let D := d (S := S) (t := t)
    let U := Growing.univ S hS (t+1)
    let p := linearUseParams (t+1)
    let I := implementation S hS (t+1)
    let pub := (mpkEncAt D (t+1)).enc
    let keys := setupLawAt D (t+1) (χbin D)
    (PE.game p I challenge A).map (fun r => (r.1,r.2.attr,r.2.msg,r.2.bad)) =
      (A.runWith (PE.Generic.oracle (PE.Generic.publicKeySpec p I pub (keys.map Prod.fst)
        (publicKeyAnswer hS t) (fun pk => challenge (pub pk)))) (PE.paramsWord U p) {}).map PE.Generic.obs := by
  intro D U p I pub keys
  refine PE.Generic.game_public_key_answers (U := U) p I pub (mskEncAt D (t+1)).enc keys (publicKeyAnswer hS t)
    (Operations.setup (t := t) hS) ?_ challenge A
  intro v hv w
  have law := keyGen_ideal (t := t) hS w
  dsimp only at law
  exact law v hv

end AdvancedEncryption.ExpLUT.LayerFamily
