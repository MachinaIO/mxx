import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerImplementation
import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerRecovery
import MxxImplPEExpLUT.Core.Utils.EncodedRun

namespace AdvancedEncryption.ExpLUT.LayerFamily.Operations

open SigabaNeo SigabaNeo.Lattices Prog PE.BranchingProgram

set_option maxRecDepth 2048
set_option backward.isDefEq.respectTransparency false
set_option backward.isDefEq.respectTransparency.types false

variable {S t : ℕ} (hS : 0 < S)
attribute [local irreducible] setupMachine keyMachine encMachine Address.machine
  setupLawAt keyGenLaw encLaw decryptRaw dimensions

private abbrev header (S t : ℕ) (hs : 0 < S) := PE.paramsWord (Growing.univ S hs (t+1)) (linearUseParams (t+1))
private abbrev D := dimensions (address S) (t+1)

theorem setup :
    PE.setup (U := Growing.univ S hS (t+1)) (linearUseParams (t+1)) (implementation S hS (t+1)) =
      (setupLawAt (D (S := S) (t := t)) (t+1) (χbin _)).map fun v =>
        ((mpkEncAt _ (t+1)).enc v.1,(mskEncAt _ (t+1)).enc v.2) := by
  unfold PE.setup
  have law := PE.run_of_machine (implementation S hS (t+1)) .setup (header S t hS) [] (setupLawAt D (t+1) (χbin (D (S := S) (t := t)))) (fun v => [(mpkEncAt D (t+1)).enc v.1,(mskEncAt D (t+1)).enc v.2]) (fun _ => rfl) (setup_run S hS (t+1))
  exact (congrArg (PMF.map (fun out : List (List Bool) => (out.getD 0 [], out.getD 1 []))) law).trans (PMF.map_comp ..)

theorem enc (pk) (x : Growing.Attribute (t+1)) (b : Bool) :
    let d := D (S := S) (t := t)
    PE.enc (U := Growing.univ S hS (t+1)) (linearUseParams (t+1)) (implementation S hS (t+1))
      ((mpkEncAt d (t+1)).enc pk) x b =
      (encLaw (setting d) (Wb d) (Jh d) (Fin (t+1)) (cbdR d 16) (cbdR d 16)
        (floodR d (floodBits (address S) (t+1))) (helperMap d) S (half d) pk
        (fun i => (x i).val) (msgR d b)).map (ctEncAt d (t+1)).enc := by
  intro d
  unfold PE.enc
  have law := PE.run_of_machine (implementation S hS (t+1)) .enc (header S t hS) [(mpkEncAt d (t+1)).enc pk, Growing.encAttribute (t+1) x,[b]] (encLaw (setting d) (Wb d) (Jh d) (Fin (t+1)) (cbdR d 16) (cbdR d 16) (floodR d (floodBits (address S) (t+1))) (helperMap d) S (half d) pk (fun i => (x i).val) (msgR d b)) (fun ct => [(ctEncAt d (t+1)).enc ct]) (fun _ => rfl) (enc_run S hS t pk x b)
  exact (congrArg (PMF.map (fun out : List (List Bool) => out.getD 0 [])) law).trans (PMF.map_comp ..)

theorem keyGen (F : Growing.Program S (t+1)) (msk) :
    let d := D (S := S) (t := t)
    let kb := keyBox (address S) (t+1)
    PE.keyGen (U := Growing.univ S hS (t+1)) (linearUseParams (t+1)) (implementation S hS (t+1))
      ((mskEncAt d (t+1)).enc msk) (predicateWord hS (t+1) F) =
      (keyGenLaw (S := setting d) kb.Big kb.Small kb.hBig gadDec (helperMap d) msk
        (GrowingBP.program hS F)).map fun k => (mpkEncAt d (t+1)).enc msk.mpk ++ (keyEnc d).enc k := by
  intro d kb
  unfold PE.keyGen
  have law := PE.run_of_machine (implementation S hS (t+1)) .keyGen (header S t hS) [(mskEncAt d (t+1)).enc msk, predicateWord hS (t+1) F] (keyGenLaw (S := setting d) kb.Big kb.Small kb.hBig gadDec (helperMap d) msk (GrowingBP.program hS F)) (fun k => [(mpkEncAt d (t+1)).enc msk.mpk ++ (keyEnc d).enc k]) (fun _ => rfl) (key_run hS F msk)
  exact (congrArg (PMF.map (fun out : List (List Bool) => out.getD 0 [])) law).trans (PMF.map_comp ..)

/-- The oracle returns the empty key for every word outside the predicate encoding. -/
theorem keyGen_invalid (msk C : List Bool)
    (bad : ¬ ∃ F : Growing.Program S (t+1), predicateWord hS (t+1) F = C) :
    PE.keyGen (U := Growing.univ S hS (t+1)) (linearUseParams (t+1))
      (implementation S hS (t+1)) msk C = PMF.pure [] := by
  unfold PE.keyGen Impl.run
  erw [show (implementation S hS (t+1)).machine .keyGen = keyMachine S hS t from rfl,
    key_invalid hS C bad msk,PMF.pure_map,PMF.pure_map]
  change PMF.pure ((decodeTuple 1 []).getD 0 []) = _
  unfold decodeTuple
  rw [dif_neg]
  · rfl
  · rintro ⟨xs,hl,hw⟩
    match xs,hl with
    | [y],_ =>
      have := congrArg List.length hw
      simp [encodeTuple,Turing.MultiTapeTM.length_frame] at this

theorem dec (F : Growing.Program S (t+1)) (pk k ct) :
    let d := D (S := S) (t := t)
    PE.dec (U := Growing.univ S hS (t+1)) (linearUseParams (t+1)) (implementation S hS (t+1))
      ((mpkEncAt d (t+1)).enc pk ++ (keyEnc d).enc k) (predicateWord hS (t+1) F)
      ((ctEncAt d (t+1)).enc ct) =
      PMF.pure [decrypt (decodeBit d) (helperMap d) pk (GrowingBP.program hS F) k ct] := by
  intro d
  unfold PE.dec Impl.run
  erw [show (implementation S hS (t+1)).machine .dec = Address.machine S hS t from rfl,
    predicateWord, Address.machine_run hS F pk k ct,PMF.pure_map,PMF.pure_map]
  change PMF.pure ((decodeTuple 1 (encodeTuple [[_]])).getD 0 []) = _
  exact congrArg (fun z : List (List Bool) => PMF.pure (z.getD 0 [])) (decodeTuple_encodeTuple [[_]])

end AdvancedEncryption.ExpLUT.LayerFamily.Operations
