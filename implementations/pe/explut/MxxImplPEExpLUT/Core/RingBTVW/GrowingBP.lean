import MxxPrimitives.PECore.GrowingBranchingProgram
import MxxImplPEExpLUT.Core.Utils.BranchingProgram.Byte

namespace AdvancedEncryption.RingBTVW.GrowingBP

open PE.BranchingProgram

def inputBits {n} (x : Growing.Attribute n) (p : Fin n × Fin 8) : Bool :=
  (x p.1).val.testBit (7 - p.2.val)

/-- Serializing the circuit inputs in layer and bit order gives the public attribute word. -/
theorem inputBits_encoding {n} (x : Growing.Attribute n) :
    (List.ofFn (fun i => List.ofFn (fun j => inputBits x (i,j)))).flatten =
      Growing.encAttribute n x := by
  change _ = (List.ofFn x).flatMap (symbolBits w8)
  rw [List.flatMap_def, List.map_ofFn]
  rfl

end AdvancedEncryption.RingBTVW.GrowingBP
