import LatticeIR
import MxxFHEPrimitive.FHE

/-!
# BGV Protocol Design on Shared `LatticeIR`

Expresses all four stages of leveled RNS-BGV (`KeyGen`, `Enc`, `Eval`, `Dec`) using ONLY
the shared `LatticeIR.Op` opcode set (mirroring `crates/ir-core/src/node.rs`) — zero
BGV-specific opcodes are required.
-/

namespace MxxImplFHEBgv

open LatticeIR MxxFHEPrimitive

/-- Protocol stages of leveled BGV. -/
inductive Stage where
  | keyGen | enc | eval | dec
  deriving Repr, DecidableEq

def stageIn : Stage → Ty
  | .keyGen => .mat  -- public column of P · 2^j
  | .enc    => (.mat ⊠ .mat) ⊠ .bits
  | .eval   => (.mat ⊠ .mat) ⊠ (.scalar ⊠ .scalar) ⊠ (.mat ⊠ .mat) ⊠ (.mat ⊠ .mat)
  | .dec    => .mat ⊠ (.mat ⊠ .mat)

def stageOut : Stage → Ty
  | .keyGen => (.mat ⊠ .mat) ⊠ .mat ⊠ (.mat ⊠ .mat)
  | .enc    => .mat ⊠ .mat
  | .eval   => .mat ⊠ .mat
  | .dec    => .bits

local notation "v0" => Handle.here
local notation "v1" => Handle.prev v0
local notation "v2" => Handle.prev v1
local notation "v3" => Handle.prev v2
local notation "v4" => Handle.prev v3
local notation "v5" => Handle.prev v4
local notation "v6" => Handle.prev v5
local notation "v7" => Handle.prev v6
local notation "v8" => Handle.prev v7
local notation "v9" => Handle.prev v8
local notation "v10" => Handle.prev v9
local notation "v11" => Handle.prev v10
local notation "v12" => Handle.prev v11
local notation "v13" => Handle.prev v12
local notation "v14" => Handle.prev v13
local notation "v15" => Handle.prev v14
local notation "v16" => Handle.prev v15
local notation "v17" => Handle.prev v16
local notation "v18" => Handle.prev v17
local notation "v19" => Handle.prev v18
local notation "v20" => Handle.prev v19
local notation "v21" => Handle.prev v20
local notation "v22" => Handle.prev v21
local notation "h0" => Expr.var v0
local notation "h1" => Expr.var v1
local notation "h2" => Expr.var v2
local notation "h3" => Expr.var v3
local notation "h4" => Expr.var v4
local notation "h5" => Expr.var v5
local notation "h6" => Expr.var v6
local notation "h7" => Expr.var v7
local notation "h8" => Expr.var v8
local notation "h9" => Expr.var v9
local notation "h10" => Expr.var v10
local notation "h14" => Expr.var v14
local notation "h15" => Expr.var v15
local notation "h16" => Expr.var v16
local notation "h17" => Expr.var v17
local notation "h18" => Expr.var v18
local notation "h20" => Expr.var v20
local notation "h21" => Expr.var v21

abbrev Body (s : Stage) := Graph opSpec [stageIn s] (stageOut s)


/-- Key generation with batched relinearization rows. -/
def keyGenGraph : Body .keyGen :=
  .bind .gaussianSample .unit <| -- s
  .bind .uniformResidueSample .unit <| -- a
  .bind .gaussianSample .unit <| -- e
  .bind .matrixMul (.pair h2 h1) <|
  .bind .matrixAdd (.pair h1 h1) <|
  .bind .matrixAdd (.pair h0 h2) <|
  .bind .matrixAdd (.pair h2 h0) <| -- b
  .bind .uniformResidueSample .unit <| -- A
  .bind .gaussianSample .unit <| -- E
  .bind .matrixMul (.pair h8 h8) <| -- s²
  .bind .matrixMul (.pair h10 h0) <| -- P · 2^j · s²
  .bind .matrixMul (.pair h10 h3) <| -- sA
  .bind .matrixAdd (.pair h3 h3) <|
  .bind .matrixAdd (.pair h0 h4) <|
  .bind .matrixAdd (.pair h2 h0) <|
  .bind .matrixAdd (.pair h0 h4) <|
  .ret (.pair (.pair h14 h9) (.pair h15 (.pair h8 h0)))

/-- BGV `Enc`: sample ephemeral `u`, errors `e₁, e₂`, pack plaintext `m`, output
`(a*u + 3*e₁, b*u + 3*e₂ + m)` mod `Q`. -/
def encGraph : Body .enc :=
  .bind .gaussianSample .unit <|                       -- u
  .bind .gaussianSample .unit <|                       -- e1
  .bind .gaussianSample .unit <|                       -- e2
  .bind .packPolyCoeffs (.snd h3) <|                   -- m
  .bind .matrixMul (.pair (.fst (.fst h4)) h3) <|      -- a * u
  .bind .matrixAdd (.pair h3 h3) <|                    -- 2 * e1
  .bind .matrixAdd (.pair h0 h4) <|                    -- 3 * e1
  .bind .matrixAdd (.pair h2 h0) <|                    -- c0 = a * u + 3 * e1
  .bind .matrixMul (.pair (.snd (.fst h8)) h7) <|      -- b * u
  .bind .matrixAdd (.pair h6 h6) <|                    -- 2 * e2
  .bind .matrixAdd (.pair h0 h7) <|                    -- 3 * e2
  .bind .matrixAdd (.pair h2 h0) <|                    -- b * u + 3 * e2
  .bind .matrixAdd (.pair h0 h8) <|                    -- c1 = b * u + 3 * e2 + m
  .ret (.pair h5 h0)

/-- Gate predicates are (isAdd, isSub), with multiplication as the default. -/
def evalGraph : Body .eval :=
  .bind .matrixAdd (.pair (.fst (.fst (.snd (.snd h0)))) (.fst (.snd (.snd (.snd h0))))) <|
  .bind .matrixSub (.pair (.fst (.fst (.snd (.snd h1)))) (.fst (.snd (.snd (.snd h1))))) <|
  .bind .matrixAdd (.pair (.snd (.fst (.snd (.snd h2)))) (.snd (.snd (.snd (.snd h2))))) <|
  .bind .matrixSub (.pair (.snd (.fst (.snd (.snd h3)))) (.snd (.snd (.snd (.snd h3))))) <|
  .bind .matrixMul (.pair (.snd (.fst (.snd (.snd h4)))) (.fst (.snd (.snd (.snd h4))))) <|
  .bind .matrixMul (.pair (.fst (.fst (.snd (.snd h5)))) (.snd (.snd (.snd (.snd h5))))) <|
  .bind .matrixMul (.pair (.snd (.fst (.snd (.snd h6)))) (.snd (.snd (.snd (.snd h6))))) <|
  .bind .matrixMul (.pair (.fst (.fst (.snd (.snd h7)))) (.fst (.snd (.snd (.snd h7))))) <|
  .bind .gadgetDecompose h0 <|
  .bind .rnsModUp h0 <|
  .bind .rowDotProduct (.pair (.fst (.fst h10)) h0) <|
  .bind .rnsModDown h0 <|
  .bind .matrixAdd (.pair h7 h6) <| -- t0
  .bind .matrixAdd (.pair h0 h1) <| -- mul0
  .bind .rowDotProduct (.pair (.snd (.fst h14)) h4) <|
  .bind .rnsModDown h0 <|
  .bind .matrixAdd (.pair h9 h0) <| -- mul1
  .bind .select (.pair (.snd (.fst (.snd h17))) (.pair h15 h3)) <|
  .bind .select (.pair (.fst (.fst (.snd h18))) (.pair h17 h0)) <|
  .bind .blockModSwitch h0 <|
  .bind .select (.pair (.snd (.fst (.snd h20))) (.pair h16 h3)) <|
  .bind .select (.pair (.fst (.fst (.snd h21))) (.pair h18 h0)) <|
  .bind .blockModSwitch h0 <|
  .ret (.pair h3 h0)

/-- BGV `Dec`: phase `c₁ - s*c₀` mod `Q_low` followed by centered mod-3 `thresholdDecode`. -/
def decGraph : Body .dec :=
  .bind .matrixMul (.pair (.fst h0) (.fst (.snd h0))) <|
  .bind .matrixSub (.pair (.snd (.snd h1)) h0) <|
  .bind .thresholdDecode h0 <|
  .ret h0

/-- Complete BGV design over shared `LatticeIR.opSpec` (zero custom opcodes). -/
def design : Design opSpec stageIn stageOut
  | .keyGen => keyGenGraph
  | .enc    => encGraph
  | .eval   => evalGraph
  | .dec    => decGraph

/-- Emit a structural DAG preview (`sigaba-exec-graph-v1`, 1B/8B placeholder leaf widths,
empty artifact maps) for a BGV stage. Use `nativeEvalExecGraphJson` for concrete PTX-bound
ABI v1 GPU execution of the native `bgv-54` evaluation pipeline. -/
def stageExecGraphJson (s : Stage) : String :=
  let name := match s with
    | .keyGen => "KeyGen"
    | .enc    => "Enc"
    | .eval   => "Eval"
    | .dec    => "Dec"
  LatticeIR.stageExecGraphJson "LatticeIR" ("BGV." ++ name) (design s)

/-- Concrete native `bgv-54` GPU evaluation pipeline (`ct_mul -> rns_mod_up -> ks_mul ->
rns_mod_down (+add) -> rns_mod_down (modswitch)`): inputs `(lhs, rhs, tbl_relin)`,
`(rk, tbl_modsw, dummy_base)` produce level-1 ciphertext `out`. -/
def nativeEvalGraph :
    Graph opSpec [.mat ⊠ .mat ⊠ .mat, .mat ⊠ .mat ⊠ .mat] .mat :=
  .bind .bgvCtMul (.var .here) <|
  .bind .rnsModUpWithTables
    (.pair (.var .here) (.snd (.snd (.var (.prev .here))))) <|
  .bind .bgvKsMul
    (.pair (.var .here) (.pair (.fst (.var (.prev (.prev (.prev .here)))))
      (.snd (.snd (.var (.prev (.prev .here))))))) <|
  .bind .rnsModDownWithTables
    (.pair (.var .here) (.pair (.snd (.snd (.var (.prev (.prev (.prev .here))))))
      (.var (.prev (.prev .here))))) <|
  .bind .rnsModDownWithTables
    (.pair (.var .here)
      (.pair (.fst (.snd (.var (.prev (.prev (.prev (.prev (.prev .here))))))))
        (.snd (.snd (.var (.prev (.prev (.prev (.prev (.prev .here)))))))))) <|
  .ret (.var .here)

open AbiV1 in
/-- Concrete PTX-bound `sigaba-exec-graph-v1` JSON for native `bgv-54` evaluation
(`N = 8192`, 3×54-bit `Q`, 56-bit `P`, `t = 1032193`) with checked `LatticeIR.AbiV1`
buffer sizes, launch configurations, and `kernels.json` SHA-256 digests. -/
def nativeEvalExecGraphJson : Except String String :=
  PGraph.stageExecGraphJsonWith "LatticeIR" "BGV.NativeEval"
    (P := fun _ => OpExecAbi)
    ⟨nativeEvalGraph,
      bgvCtMul 3 4,
      rnsModUp 3 4,
      bgvKsMul 3 4,
      rnsModDown 3 true,
      rnsModDown 2 false,
      ()⟩
    [2 * row 3, 2 * row 3, tables 4, 2 * 3 * row 4, tables 3, 3 * row 2]
    (fun _ a => a) 256

#guard nativeEvalExecGraphJson.isOk

end MxxImplFHEBgv
