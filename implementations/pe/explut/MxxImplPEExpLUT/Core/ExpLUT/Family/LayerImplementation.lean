import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerDecryptionMachine
import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerPredicate
import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerSetup
import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerEnc

namespace AdvancedEncryption.ExpLUT.LayerFamily

open SigabaNeo SigabaNeo.Tape SigabaNeo.Encode PE.BranchingProgram Tape.Prog

/-- At zero layers there is one attribute. Enc and Dec return the fourth
field (the message and ciphertext respectively), which is already framed. -/
private def lastField : Tape.Prog 4 := .seq unfrP (.seq unfrP unfrP)

private theorem lastField_det (bound : ℕ) : (lastField.toMachineT 0 0 bound).Deterministic :=
  deterministic_ofPTM (((coinIndep_ofDeterministic _).seq
    (Tape.Prog.coinIndep_compile lastField (by rfl))).seq (coinIndep_ofDeterministic _)) _

private noncomputable def zeroBound (S : ℕ) (hS : 0 < S) : ℕ :=
  2*((PE.paramsWord (Growing.univ S hS 0) (linearUseParams 0)).length +
    Prog.codecSize (Prog.mpkEncAt (dimensions (address S) 0) 0) +
    Prog.codecSize (Prog.mskEncAt (dimensions (address S) 0) 0) + 2) + 4

noncomputable def implementation (S : ℕ) (hS : 0 < S) (n : ℕ) : Impl PE.sig where
  machine
    | .setup => setupMachine S hS n
    | .enc => match n with
      | 0 => lastField.toMachineT 0 0 (zeroBound S hS)
      | t+1 => encMachine S hS t
    | .keyGen => match n with
      | 0 => (putW (0 : Fin 1) (encodeTuple [[]])).toMachineT 0 0 (zeroBound S hS)
      | t+1 => keyMachine S hS t
    | .dec => match n with
      | 0 => lastField.toMachineT 0 0 (zeroBound S hS)
      | t+1 => Address.machine S hS t
    | .eval => publicEval S hS n
  deterministic a h := by
    cases a
    · cases h
    · cases h
    · cases h
    · cases n with
      | zero => exact lastField_det _
      | succ t => exact Address.deterministic S hS t
    · exact publicEval_deterministic S hS n

theorem implementation_expressive (S : ℕ) (hS : 0 < S) (n : ℕ) :
    PE.Expressive (Growing.univ S hS n) (linearUseParams n) (implementation S hS n) :=
  expressive hS _ rfl

end AdvancedEncryption.ExpLUT.LayerFamily
