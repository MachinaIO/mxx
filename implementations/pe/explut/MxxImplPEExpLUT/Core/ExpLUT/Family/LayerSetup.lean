import MxxPrimitives.PECore.ExpLUT.Family.LayerParameters
import MxxImplPEExpLUT.Core.ExpLUT.Prog.Samplers

/-! Setup of the indexed ExpLUT family, including its parameter input and public output. -/

namespace AdvancedEncryption.ExpLUT.LayerFamily

open SigabaNeo SigabaNeo.Encode SigabaNeo.Tape AdvancedEncryption.PE
open AdvancedEncryption.PE.BranchingProgram Prog

def setupInput (S : ℕ) (hS : 0 < S) (n : ℕ) :=
  encodeTuple [paramsWord (Growing.univ S hS n) (linearUseParams n)]

noncomputable def setupMachine (S : ℕ) (hS : 0 < S) (n : ℕ) : Machine :=
  (setupLayers n (binSampler (dimensions (address S) n))).toMachineT 126 124
    (setupInput S hS n).length

theorem setup_run (S : ℕ) (hS : 0 < S) (n : ℕ) :
    let D := dimensions (address S) n
    (setupMachine S hS n).run (setupInput S hS n) =
      (setupLawAt D n (χbin D)).map fun v =>
        encodeTuple [(mpkEncAt D n).enc v.1, (mskEncAt D n).enc v.2] := by
  dsimp only
  unfold setupMachine
  rw [XProg.run_toMachineT _ (wf_setupP n _) 126 124 _ _ le_rfl, law_setupP]

end AdvancedEncryption.ExpLUT.LayerFamily
