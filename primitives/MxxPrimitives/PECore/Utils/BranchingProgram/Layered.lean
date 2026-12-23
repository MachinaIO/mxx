import Init.Data.Fin.Fold

namespace AdvancedEncryption.PE.BranchingProgram

/-- A table program with `transitions` state updates followed by one Boolean output layer.
The number of states can be fixed independently of the layer count. -/
structure LayeredProgram (symbol : Type) (states transitions : Nat) where
  step : Fin transitions → Fin states → symbol → Fin states
  out : Fin states → symbol → Bool

namespace LayeredProgram

/-- Run the transition layers on the symbols read at each layer. -/
def run {α S t} (F : LayeredProgram α S t) (initial : Fin S) (read : Fin t → α) : Fin S :=
  Fin.foldl t (fun z i => F.step i z (read i)) initial

def output {α S t} (F : LayeredProgram α S t) (initial : Fin S)
    (read : Fin t → α) (last : α) : Bool :=
  F.out (F.run initial read) last

end LayeredProgram
end AdvancedEncryption.PE.BranchingProgram
