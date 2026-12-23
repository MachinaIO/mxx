import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerOperations

namespace AdvancedEncryption.ExpLUT.LayerFamily.Operations

open SigabaNeo SigabaNeo.Lattices Prog PE.BranchingProgram
variable {S t : ℕ} (hS : 0 < S)

attribute [local irreducible] implementation setupLawAt keyGenLaw encLaw decryptRaw dimensions

set_option maxHeartbeats 1500000
set_option maxRecDepth 8192
set_option backward.isDefEq.respectTransparency false
set_option backward.isDefEq.respectTransparency.types false

private theorem jointLaw {V K C : Type} (start : PMF V) (pub master : V → List Bool)
    (keys : V → PMF K) (cipher : V → PMF C) (sk : V → K → List Bool) (ct : C → List Bool)
    (key enc : List Bool → PMF (List Bool)) (dec : List Bool → List Bool → PMF (List Bool))
    (recognize : List Bool → Bool) (result : V → K → C → Bool)
    (hk : ∀ v, key (master v) = (keys v).map (sk v))
    (he : ∀ v, enc (pub v) = (cipher v).map ct)
    (hd : ∀ v k c, (dec (sk v k) (ct c)).map recognize = PMF.pure (result v k c)) :
    (((start.map fun v => (pub v,master v)).bind fun pair =>
      (key pair.2).bind fun k => (enc pair.1).bind fun c => dec k c).map recognize) =
      start.bind fun v => (keys v).bind fun k => (cipher v).map (result v k) := by
  simp only [PMF.map_bind,PMF.bind_map,Function.comp_apply,hk,he,hd]
  rfl

theorem decryptLaw_recovery (F : Growing.Program S (t+1)) (x : Growing.Attribute (t+1)) (b : Bool) :
    (PE.decryptLaw (Growing.univ S hS (t+1)) (linearUseParams (t+1)) (implementation S hS (t+1))
      x (predicateWord hS (t+1) F) b).map (fun w => decide (w = [b])) = recovery hS F x b := by
  let d := dimensions (address S) (t+1)
  let kb := keyBox (address S) (t+1)
  let u := Growing.univ S hS (t+1)
  let p := linearUseParams (t+1)
  let I := implementation S hS (t+1)
  let word := predicateWord hS (t+1) F
  unfold PE.decryptLaw recovery experiment
  simp only [Cslib.Probability.PMF.monad_bind_eq_bind,setup]
  apply jointLaw (setupLawAt d (t+1) (χbin d))
    (fun v => (mpkEncAt d (t+1)).enc v.1) (fun v => (mskEncAt d (t+1)).enc v.2)
    (fun v => keyGenLaw kb.Big kb.Small kb.hBig gadDec (helperMap d) v.2 (GrowingBP.program hS F))
    (fun v => encLaw (setting d) (Wb d) (Jh d) (Fin (t+1)) (cbdR d 16) (cbdR d 16)
      (floodR d (floodBits (address S) (t+1))) (helperMap d) S (half d) v.1
      (fun i => (x i).val) (msgR d b))
    (fun v k => (mpkEncAt d (t+1)).enc v.2.mpk ++ (keyEnc d).enc k) (ctEncAt d (t+1)).enc
    (fun m => PE.keyGen (U := u) p I m word) (fun pk => PE.enc (U := u) p I pk x b)
    (fun sk ct => PE.dec (U := u) p I sk word ct) (fun w => decide (w = [b]))
    (fun v k ct => decide (decrypt (decodeBit d) (helperMap d) v.2.mpk (GrowingBP.program hS F) k ct = b))
  · exact fun v => keyGen hS F v.2
  · exact fun v => enc hS v.1 x b
  · intro v k ct
    rw [dec hS F v.2.mpk k ct,PMF.pure_map]
    simp only [List.singleton_inj]
    rfl

/-- Correctness in the harness experiment, for every authorized predicate word. -/
theorem correct (S : ℕ) (hS : 0 < S) (n : ℕ) :
    PE.Correct (Growing.univ S hS n) (linearUseParams n) (implementation S hS n) := by
  cases n with
  | zero =>
    intro x C _ b
    change 1 - ((2 : ℝ)^0)⁻¹ ≤ _
    simp
  | succ t =>
    intro x C auth b
    change Bool at b
    change Growing.Attribute (t+1) at x
    have eval : (implementation S hS (t+1)).machine .eval = publicEval S hS (t+1) := by unfold implementation; rfl
    obtain ⟨F,rfl,accepts⟩ := (authorized_iff hS _ eval C x).mp auth
    let p := PE.decryptLaw (Growing.univ S hS (t+1)) (linearUseParams (t+1))
      (implementation S hS (t+1)) x (predicateWord hS (t+1) F) b
    have same : (p.map (fun w => decide (w = [b]))) true = p [b] := by
      rw [PMF.map_apply, tsum_eq_single [b] (fun w hw => by simp [hw])]
      simp
    have prob := recovery_probability hS F x accepts b
    rw [← decryptLaw_recovery hS F x b] at prob
    change 1 - ((2 : ENNReal)^(t+1))⁻¹ ≤ (p.map (fun w => decide (w = [b]))) true at prob
    rw [same] at prob
    have realBound := ENNReal.toReal_mono (p.apply_ne_top _) prob
    have eps : ((2 : ENNReal)^(t+1))⁻¹ ≤ 1 := by
      exact ENNReal.inv_le_one.mpr (one_le_pow₀ one_le_two)
    rw [ENNReal.toReal_sub_of_le eps ENNReal.one_ne_top, ENNReal.toReal_one] at realBound
    change 1 - ((2 : ℝ)^(t+1))⁻¹ ≤ (p [b]).toReal
    simpa only [ENNReal.toReal_ofNat, ENNReal.toReal_inv, ENNReal.toReal_pow] using realBound

end AdvancedEncryption.ExpLUT.LayerFamily.Operations
