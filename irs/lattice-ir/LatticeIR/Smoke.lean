import LatticeIR.AbiV1

namespace LatticeIR.Smoke
open AbiV1
open Lean (Json)

/-- Quad fans out to ModUp and ModDown. The table port is shared across all four calls. -/
def diamond : Graph opSpec [.mat ⊠ .mat ⊠ .mat, .mat] (.mat ⊠ .mat) :=
  .bind .bgvCtMul (.var .here) <|
  .bind .rnsModUpWithTables
    (.pair (.var .here) (.snd (.snd (.var (.prev .here))))) <|
  .bind .bgvKsMul
    (.pair (.var .here) (.pair (.var (.prev (.prev (.prev .here))))
      (.snd (.snd (.var (.prev (.prev .here))))))) <|
  .bind .rnsModDownWithTables
    (.pair (.var .here) (.pair (.snd (.snd (.var (.prev (.prev (.prev .here))))))
      (.var (.prev (.prev .here))))) <|
  .ret (.pair (.var .here) (.var (.prev (.prev (.prev .here)))))

def sample := PGraph.stageExecGraphJsonWith "LatticeIR" "BGV\n\"diamond\""
  (P := fun _ => OpExecAbi)
  ⟨diamond, bgvCtMul 2 3, rnsModUp 2 3, bgvKsMul 2 3, rnsModDown 2 true, ()⟩
  [2 * row 2, 2 * row 2, tables 3, 4 * row 3] (fun _ a => a) 256

def split : Graph opSpec [.mat ⊠ .mat ⊠ .mat] (.mat ⊠ .mat) :=
  .bind .tfheNandSetup (.var .here) <|
  .ret (.pair (.snd (.snd (.var .here))) (.fst (.var .here)))

def splitSample := stageExecGraphJsonWith "LatticeIR" "TFHE" split
  [2524, 2524, tfheTables] (fun _ => tfheNandSetup 1 2)

private def ids (j : Json) (field : String) : Except String (List ℕ) := do
  let a ← (← j.getObjVal? field).getArr?
  a.toList.mapM fun x => do (← x.getObjVal? "buffer").getNat?

private def check : Except String Bool := do
  let j ← Json.parse (← sample)
  let seq ← (← j.getObjVal? "root").getObjVal? "Seq"
  let calls ← (← seq.getObjVal? "nodes").getArr?
  let xs ← calls.toList.mapM fun c => do ids (← c.getObjVal? "Call") "inputs"
  let k ← Json.parse (← splitSample)
  return xs == [[0,1,2], [4,2], [5,3,2], [6,2,4]] &&
    (← ids j "outputs") == [7,4] && (← ids k "outputs") == [5,3] &&
    (← j.getObjVal? "name").getStr?.toOption == some "LatticeIR/BGV\n\"diamond\""

#guard check.toOption == some true

end LatticeIR.Smoke
