import LatticeIR
import MxxPrimitives.FHE

/-!
# BGV Protocol Design on Shared `LatticeIR`

Expresses all four stages of leveled RNS-BGV (`KeyGen`, `Enc`, `Eval`, `Dec`) using ONLY
the shared `LatticeIR.Op` opcode set (mirroring `crates/ir-core/src/node.rs`) — zero
BGV-specific opcodes are required.
-/

namespace MxxImplFHEBgv

open LatticeIR MxxPrimitives

/-- Protocol stages of leveled BGV. -/
inductive Stage where
  | keyGen | enc | eval | dec
  deriving Repr, DecidableEq

def stageIn : Stage → Ty
  | .keyGen => .unit
  | .enc    => (.mat ⊠ .mat) ⊠ .bits
  | .eval   => .mat ⊠ .scalar ⊠ (.mat ⊠ .mat) ⊠ (.mat ⊠ .mat)
  | .dec    => .mat ⊠ (.mat ⊠ .mat)

def stageOut : Stage → Ty
  | .keyGen => (.mat ⊠ .mat) ⊠ .mat ⊠ .mat
  | .enc    => .mat ⊠ .mat
  | .eval   => .mat
  | .dec    => .bits

abbrev Body (s : Stage) := Graph opSpec [stageIn s] (stageOut s)

private abbrev h0 {Γ a} : Expr (a :: Γ) a := .var .here
private abbrev h1 {Γ a b} : Expr (b :: a :: Γ) a := .var (.prev .here)
private abbrev h2 {Γ a b c} : Expr (c :: b :: a :: Γ) a := .var (.prev (.prev .here))
private abbrev h3 {Γ a b c d} : Expr (d :: c :: b :: a :: Γ) a := .var (.prev (.prev (.prev .here)))
private abbrev h4 {Γ a b c d e} : Expr (e :: d :: c :: b :: a :: Γ) a :=
  .var (.prev (.prev (.prev (.prev .here))))
private abbrev h5 {Γ a b c d e f} : Expr (f :: e :: d :: c :: b :: a :: Γ) a :=
  .var (.prev (.prev (.prev (.prev (.prev .here)))))
private abbrev h6 {Γ a b c d e f g} : Expr (g :: f :: e :: d :: c :: b :: a :: Γ) a :=
  .var (.prev (.prev (.prev (.prev (.prev (.prev .here))))))
private abbrev h7 {Γ a b c d e f g i} : Expr (i :: g :: f :: e :: d :: c :: b :: a :: Γ) a :=
  .var (.prev (.prev (.prev (.prev (.prev (.prev (.prev .here)))))))
private abbrev h8 {Γ a b c d e f g i j} : Expr (j :: i :: g :: f :: e :: d :: c :: b :: a :: Γ) a :=
  .var (.prev (.prev (.prev (.prev (.prev (.prev (.prev (.prev .here))))))))
private abbrev h9 {Γ a b c d e f g i j k} : Expr (k :: j :: i :: g :: f :: e :: d :: c :: b :: a :: Γ) a :=
  .var (.prev (.prev (.prev (.prev (.prev (.prev (.prev (.prev (.prev .here)))))))))
private abbrev h10 {Γ a b c d e f g i j k l} :
    Expr (l :: k :: j :: i :: g :: f :: e :: d :: c :: b :: a :: Γ) a :=
  .var (.prev (.prev (.prev (.prev (.prev (.prev (.prev (.prev (.prev (.prev .here))))))))))

/-- BGV `KeyGen`: sample ternary secret `s`, uniform `a`, CBD error `e`, form
`pk = (a, s*a + t*e)` mod `Q` and hybrid relinearization key `rk` over `R_{QP}`. -/
def keyGenGraph : Body .keyGen :=
  .bind .gaussianSample .unit <|        -- s (ternary CBD)
  .bind .uniformResidueSample .unit <|  -- a_pk
  .bind .gaussianSample .unit <|        -- e_pk
  .bind .matrixMul (.pair h2 h1) <|     -- s * a_pk
  .bind .matrixAdd (.pair h1 h1) <|     -- 2 * e_pk
  .bind .matrixAdd (.pair h0 h2) <|     -- 3 * e_pk
  .bind .matrixAdd (.pair h2 h0) <|     -- b_pk = s * a_pk + 3 * e_pk
  .bind .uniformResidueSample .unit <|  -- a_rk
  .bind .gaussianSample .unit <|        -- e_rk
  .bind .matrixMul (.pair h8 h8) <|     -- s^2
  .bind .matrixMul (.pair h2 h1) <|     -- rk rows over R_{QP}
  .ret (.pair (.pair h9 h4) (.pair h10 h0))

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

/-- BGV `Eval`: homomorphic `add`, `sub`, and `mul` (tensor → `gadgetDecompose` → `rnsModUp` →
`matrixMul` with `rk` → `rnsModDown` → `blockModSwitch`), selected by gate `C`. -/
def evalGraph : Body .eval :=
  -- Branch 1: add + blockModSwitch
  .bind .matrixAdd (.pair (.fst (.fst (.snd (.snd h0)))) (.fst (.snd (.snd (.snd h0))))) <|
  .bind .blockModSwitch h0 <|
  -- Branch 2: sub + blockModSwitch
  .bind .matrixSub (.pair (.fst (.fst (.snd (.snd h2)))) (.fst (.snd (.snd (.snd h2))))) <|
  .bind .blockModSwitch h0 <|
  -- Branch 3: mul + hybrid relinearization + blockModSwitch
  .bind .matrixMul (.pair (.fst (.fst (.snd (.snd h4)))) (.fst (.snd (.snd (.snd h4))))) <|
  .bind .gadgetDecompose h0 <|
  .bind .rnsModUp h0 <|
  .bind .matrixMul (.pair (.fst h7) h0) <|
  .bind .rnsModDown h0 <|
  .bind .blockModSwitch h0 <|
  -- Gate selection
  .bind .select (.pair (.fst (.snd h10)) (.pair h8 h6)) <|
  .bind .select (.pair (.fst (.snd (.var (.prev (.prev (.prev (.prev (.prev (.prev (.prev (.prev (.prev (.prev (.prev .here)))))))))))))) (.pair h0 h1)) <|
  .ret h0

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

/-- Emit `sigaba-exec-graph-v1` JSON for a BGV stage. -/
def stageExecGraphJson (s : Stage) : String :=
  let name := match s with
    | .keyGen => "KeyGen"
    | .enc    => "Enc"
    | .eval   => "Eval"
    | .dec    => "Dec"
  LatticeIR.stageExecGraphJson "LatticeIR" ("BGV." ++ name) (design s)

end MxxImplFHEBgv
