import MxxImplPEExpLUT.Core.ExpLUT.Prog.EncTightInit

/-! Symbolic register capacities shared by the variable-layer encryption phases. -/
namespace AdvancedEncryption.ExpLUT.Prog.EncTight

open SigabaNeo.Tape.Sym SigabaNeo.Tape.Prog.SpecT

/-- The inputs of a helper pair (`hBlkP`; tapes `5`, `6` the exponent templates, at most `W`). -/
def σHE : Asg := [pTop, pNK, pTop, pTop, pm, pn, pn, pNK, pK, pN, pNK, mo 2 [0, 1], pK,
  mo 2 [1, 2], mo 2 [1, 2], mo 4 [1, 2]] ++ List.replicate 53 pTop

/-- The inputs of an automorphism block (`autBlkP`; tapes `7`, `8` the exponent templates). -/
def σAE : Asg := [pTop, pNK, pTop, pTop, pTop, pTop, pm, pn, pn, pNK, pK, pN, pNK, mo 2 [0, 1], pK,
  mo 2 [1, 2], mo 2 [1, 2], mo 4 [1, 2], pC 1, mo 4 [0, 1]] ++ List.replicate 65 pTop

/-- The inputs of the last phases (`tailP`). -/
def tailLayout (layers : Poly) : Asg := [pTop, pNK, pTop, pTop, pTop, pTop, pTop, pTop, pTop, pTop, pTop, pTop, pTop, pTop,
  pTop, pC 1, pNK, mo 2 [1], mo 2 [1], mo 2 [1], mo 2 [1], mo 2 [1], mo 2 [1], mo 2 [1], mo 2 [1],
  pK, pN, pNK, mo 2 [0, 1], pK, mo 2 [1, 2], mo 2 [1, 2], mo 4 [1, 2], pC 1, mo 4 [0, 1], layers,
  pC 1, pNK, mo 2 [1, 1]] ++ List.replicate 65 pTop

end AdvancedEncryption.ExpLUT.Prog.EncTight
