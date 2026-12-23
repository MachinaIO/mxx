import LatticeIR.Graph
import Lean.Data.Json

namespace LatticeIR
open Lean (Json toJson)

structure PtxLaunchConfig where
  grid : ℕ × ℕ × ℕ
  block : ℕ × ℕ × ℕ
  sharedBytes : ℕ := 0
  cooperative : Bool := false

structure ExecArtifactRef where
  backend : String
  symbol : String
  sha256 : String
  ptxLaunch : Option PtxLaunchConfig := none

structure OpExecAbi where
  inputBytes : List ℕ
  outputBytes : List ℕ
  scalarParams : List ℕ := []
  shapeKey : List ℕ := []
  scratchBytes : ℕ := 0
  coinBytes : ℕ := 0
  artifacts : List ExecArtifactRef := []

structure Buffer where
  id : ℕ
  bytes : ℕ

/-- Unit has no storage. Every other leaf holds its original producer's allocation. -/
def buffersModel : Model := ⟨fun _ => Buffer⟩
abbrev BufTree := buffersModel.Value

namespace ExecGraph
private def tile (n : ℕ) := Json.mkObj [("Const", toJson n)]
private def dims (d : ℕ × ℕ × ℕ) := Json.arr #[tile d.1, tile d.2.1, tile d.2.2]

private def artifact (a : ExecArtifactRef) : String × Json :=
  (a.backend, Json.mkObj [("symbol", .str a.symbol), ("sha256", .str a.sha256),
    ("ptx_launch", match a.ptxLaunch with
      | none => .null
      | some p => Json.mkObj [("grid", dims p.grid), ("block", dims p.block),
        ("shared_bytes", tile p.sharedBytes), ("cooperative", .bool p.cooperative)])])

private def slice (b : Buffer) := Json.mkObj [("buffer", toJson b.id),
  ("byte_offset", tile 0), ("byte_len", tile b.bytes), ("family_index", .null)]

private def call (id : String) (a : OpExecAbi) (xs ys : List Buffer) :=
  Json.mkObj [("Call", Json.mkObj [("op_id", .str id),
    ("artifacts", Json.mkObj (a.artifacts.map artifact)),
    ("inputs", toJson (xs.map slice)), ("outputs", toJson (ys.map slice)),
    ("shape_key", toJson (a.shapeKey.map tile)), ("scalar_params", toJson (a.scalarParams.map tile)),
    ("scratch_bytes", tile a.scratchBytes), ("coin_bytes", tile a.coinBytes), ("in_place", .arr #[])])]

def flatten : (t : Ty) → BufTree t → List Buffer
  | .unit, _ => []
  | .pair a b, p => flatten a p.1 ++ flatten b p.2
  | .bits, v => [v]
  | .scalar, v => [v]
  | .mat, v => [v]
  | .poly, v => [v]

private abbrev Alloc := StateT (ℕ × List ℕ) (Except String)

private def leaf : Alloc Buffer := do
  let (id, n :: ns) ← get | throw "missing buffer size"
  if n == 0 then throw "zero buffer size"
  set (id + 1, ns)
  return ⟨id, n⟩

private def tree : (t : Ty) → Alloc (BufTree t)
  | .unit => pure ()
  | .pair a b => do return (← tree a, ← tree b)
  | .bits | .scalar | .mat | .poly => leaf

private def environment : (Γ : List Ty) → Alloc (Env BufTree Γ)
  | [] => pure (fun {_} h => nomatch h)
  | t :: ts => do
    let v ← tree t
    let ρ ← environment ts
    return Env.push ρ v

private def ports (name : String) (bs : List Buffer) :=
  toJson (bs.zipIdx.map fun (b, i) => Json.mkObj [
    ("name", .str (if bs.length == 1 then name else name ++ toString i)), ("buffer", toJson b.id)])

private def buffers (ns : List ℕ) (align : ℕ) := ns.zipIdx.map fun (n, i) =>
  Json.mkObj [("id", toJson i), ("align", toJson align), ("element_bytes", toJson n),
    ("family_count", .null)]

variable {O : Type} {s : OpSpec O} {P : O → Type}

private def copyNode (src dst : Buffer) :=
  Json.mkObj [("Copy", Json.mkObj [("src", slice src), ("dst", slice dst)])]

private def dedupInputs : List Buffer → List ℕ → Array ℕ → Array Json →
    List Buffer × Array ℕ × Array Json
  | [], _, ns, calls => ([], ns, calls)
  | b :: bs, seen, ns, calls =>
    if seen.contains b.id then
      let fresh : Buffer := ⟨ns.size, b.bytes⟩
      let (rest, ns', calls') :=
        dedupInputs bs (fresh.id :: seen) (ns.push b.bytes) (calls.push (copyNode b fresh))
      (fresh :: rest, ns', calls')
    else
      let (rest, ns', calls') := dedupInputs bs (b.id :: seen) ns calls
      (b :: rest, ns', calls')

private def lower (abi : (o : O) → P o → OpExecAbi) :
    {Γ : List Ty} → {t : Ty} → (g : Graph s Γ t) → g.Params P → Env BufTree Γ →
      Array ℕ → Array Json → Except String (Array ℕ × Array Json × List Buffer)
  | _, t, .ret e, _, ρ, ns, calls => pure (ns, calls, flatten t (e.eval (m := buffersModel) ρ))
  | _, _, .bind o e k, p, ρ, ns, calls => do
    let a := abi o p.1
    let rawXs := flatten (s.dom o) (e.eval (m := buffersModel) ρ)
    if rawXs.map Buffer.bytes != a.inputBytes then throw s!"{s.opId o}: input layout mismatch"
    let (xs, ns, calls) := dedupInputs rawXs [] ns calls
    let (v, _, rest) ← tree (s.cod o) (ns.size, a.outputBytes)
    if !rest.isEmpty then throw s!"{s.opId o}: extra output sizes"
    let ys := flatten (s.cod o) v
    lower abi k p.2 (Env.push ρ v) (ns ++ a.outputBytes.toArray)
      (calls.push (call (s.opId o) a xs ys))

end ExecGraph
open ExecGraph

variable {O : Type} {s : OpSpec O} {Γ : List Ty} {t : Ty} {P : O → Type}

/-- Checked v1 lowering. Input sizes are in handle order, left to right within each pair.
The application supplies concrete artifact digests from its build and one ABI per static instance. -/
def PGraph.stageExecGraphJsonWith (irName stageName : String) (g : PGraph s P Γ t)
    (inputBytes : List ℕ) (abi : (o : O) → P o → OpExecAbi) (align : ℕ := 8) :
    Except String String := do
  if align < 8 || align &&& (align - 1) != 0 then throw "invalid alignment"
  let (ρ, _, rest) ← environment Γ (0, inputBytes)
  if !rest.isEmpty then throw "extra stage input sizes"
  let (ns, calls, outs) ← lower abi g.graph g.params ρ inputBytes.toArray #[]
  let ins := inputBytes.zipIdx.map fun (n, i) => Buffer.mk i n
  return (Json.mkObj [("format_version", toJson 1), ("abi_version", toJson 1),
    ("name", .str (irName ++ "/" ++ stageName)), ("buffers", toJson (buffers ns.toList align)),
    ("inputs", ports "in" ins), ("outputs", ports "out" outs), ("artifacts", .arr #[]),
    ("root", Json.mkObj [("Seq", Json.mkObj [("nodes", .arr calls)])])]).compress

private def noParams : {Δ : List Ty} → {u : Ty} → (g : Graph s Δ u) → g.Params (fun _ => Unit)
  | _, _, .ret _ => ()
  | _, _, .bind _ _ k => ((), noParams k)

def stageExecGraphJsonWith (irName stageName : String) (g : Graph s Γ t)
    (inputBytes : List ℕ) (abi : O → OpExecAbi) (align : ℕ := 8) : Except String String :=
  PGraph.stageExecGraphJsonWith irName stageName ⟨g, noParams g⟩ inputBytes (fun o _ => abi o) align

/-- Structural preview for callers without a concrete parameter set. One byte per bit and
one 64-bit word per numeric leaf. Use stageExecGraphJsonWith for executable artifacts. -/
def Ty.previewBytes : Ty → List ℕ
  | .unit => []
  | .pair a b => a.previewBytes ++ b.previewBytes
  | .bits => [1]
  | _ => [8]

def stageExecGraphJson (irName stageName : String) (g : Graph s Γ t) : String :=
  match stageExecGraphJsonWith irName stageName g (Γ.flatMap Ty.previewBytes)
      (fun o => { inputBytes := (s.dom o).previewBytes, outputBytes := (s.cod o).previewBytes }) with
  | .ok json => json
  | .error reason => (Json.mkObj [("error", .str reason)]).compress

end LatticeIR
