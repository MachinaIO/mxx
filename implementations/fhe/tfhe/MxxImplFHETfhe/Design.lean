import LatticeIR
import MxxPrimitives.FHE

/-!
# TFHE Protocol Design on Shared `LatticeIR` + Minimal `tfhe.blind_rotation` Extension

Expresses all four stages of bootstrapped CGGI TFHE (`KeyGen`, `Enc`, `Eval`, `Dec`) using
the shared `LatticeIR.Op` opcode set plus **only one** TFHE-local opcode:

- `tfhe.blind_rotation` (mirroring `BLIND_ROTATION_SUBGRAPH = "tfhe.blind_rotation"` in
  `crates/fhe/src/tfhe.rs` and the compiled CUDA kernel `cuda/ptx/tfhe_blind_rotation.ptx`).
-/

namespace MxxImplFHETfhe

open LatticeIR MxxPrimitives

/-- Minimal TFHE-specific opcode extension: ONLY the fused CMux blind-rotation subgraph. -/
inductive BlindRotateOp where
  | blindRotation
  deriving Repr, DecidableEq

def BlindRotateOp.opId : BlindRotateOp → String
  | .blindRotation => "tfhe.blind_rotation"

def blindRotateSpec : OpSpec BlindRotateOp where
  opId := BlindRotateOp.opId
  dom | .blindRotation => .mat ⊠ .mat ⊠ .mat
  cod | .blindRotation => .mat
  opId_injective := by intro a b _; cases a; cases b; rfl

/-- Composed opcode family for TFHE: shared `LatticeIR.Op` + `tfhe.blind_rotation`. -/
abbrev TfheOp := LatticeIR.Op ⊕ BlindRotateOp

def tfheOpSpec : OpSpec TfheOp :=
  LatticeIR.opSpec.extend blindRotateSpec (by
    intro x y h
    cases y
    cases x <;> simp [LatticeIR.opSpec, LatticeIR.Op.opId, blindRotateSpec, BlindRotateOp.opId] at h)

/-- Protocol stages of bootstrapped TFHE. -/
inductive Stage where
  | keyGen | enc | eval | dec
  deriving Repr, DecidableEq

def stageIn : Stage → Ty
  | .keyGen => .unit
  | .enc    => (.mat ⊠ .mat) ⊠ .bits
  | .eval   => (.mat ⊠ .mat) ⊠ .scalar ⊠ .mat ⊠ .mat
  | .dec    => (.mat ⊠ .mat) ⊠ .mat

def stageOut : Stage → Ty
  | .keyGen => (.mat ⊠ .mat) ⊠ (.mat ⊠ .mat)
  | .enc    => .mat
  | .eval   => .mat
  | .dec    => .bits

abbrev Body (s : Stage) := Graph tfheOpSpec [stageIn s] (stageOut s)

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

/-- TFHE `KeyGen`: binary LWE secret `s`, binary RLWE secret `S`, RGSW bootstrapping key `BK`,
and LWE key-switching key `KSK` — all from shared `LatticeIR.Op`. -/
def keyGenGraph : Body .keyGen :=
  .bind (.inl .uniformIntervalSample) .unit <|  -- s ∈ {0,1}^n
  .bind (.inl .uniformIntervalSample) .unit <|  -- S ∈ {0,1}^N
  .bind (.inl .uniformResidueSample) .unit <|   -- A_bk
  .bind (.inl .gaussianSample) .unit <|         -- e_bk
  .bind (.inl .matrixMul) (.pair h1 h2) <|      -- BK = RGSW_S(s_i)
  .bind (.inl .uniformResidueSample) .unit <|   -- A_ksk
  .bind (.inl .gaussianSample) .unit <|         -- e_ksk
  .bind (.inl .matrixMul) (.pair h1 h6) <|      -- KSK = LWE_s(2^k S_j)
  .ret (.pair (.pair h7 h6) (.pair h3 h0))

/-- TFHE `Enc`: LWE encryption `(a, ⟨a, s⟩ + e + (2μ-1)Δ)` — all from shared `LatticeIR.Op`. -/
def encGraph : Body .enc :=
  .bind (.inl .uniformResidueSample) .unit <|            -- a
  .bind (.inl .gaussianSample) .unit <|                  -- e
  .bind (.inl .packPolyCoeffs) (.snd h2) <|              -- (2μ - 1)Δ
  .bind (.inl .matrixMul) (.pair h2 (.fst (.fst h3))) <| -- ⟨a, s⟩
  .bind (.inl .matrixAdd) (.pair h0 h2) <|               -- ⟨a, s⟩ + e
  .bind (.inl .matrixAdd) (.pair h0 h2) <|               -- b = ⟨a, s⟩ + e + (2μ-1)Δ
  .bind (.inl .concat) (.pair h5 h0) <|                  -- (a, b)
  .ret h0

/-- TFHE `Eval` (bootstrapped NAND): uses shared `LatticeIR.Op` for NAND linear combination,
accumulator init, gadget decomposition, and key switching, plus the single local
`tfhe.blind_rotation` opcode for the CMux blind-rotation loop. -/
def evalGraph : Body .eval :=
  -- c_in = (0, 5Δ) - c1 - c2
  .bind (.inl .matrixAdd) (.pair (.fst (.snd (.snd h0))) (.snd (.snd (.snd h0)))) <|
  .bind (.inl .matrixNegate) h0 <|
  -- Blind rotation using BK (the sole TFHE-specific opcode)
  .bind (.inr .blindRotation) (.pair (.fst (.fst h2)) (.pair h0 h0)) <|
  -- Key switch extracted LWE ciphertext back to s via KSK
  .bind (.inl .gadgetDecompose) h0 <|
  .bind (.inl .matrixMul) (.pair (.snd (.fst h4)) h0) <|
  .ret h0

/-- TFHE `Dec`: LWE phase `b - ⟨a, s⟩` and sign threshold decode — all from shared `LatticeIR.Op`. -/
def decGraph : Body .dec :=
  .bind (.inl .matrixMul) (.pair (.fst (.fst h0)) (.snd h0)) <|
  .bind (.inl .matrixSub) (.pair (.snd h1) h0) <|
  .bind (.inl .thresholdDecode) h0 <|
  .ret h0

/-- Complete TFHE design over `LatticeIR.Op ⊕ BlindRotateOp`. -/
def design : Design tfheOpSpec stageIn stageOut
  | .keyGen => keyGenGraph
  | .enc    => encGraph
  | .eval   => evalGraph
  | .dec    => decGraph

/-- Emit `sigaba-exec-graph-v1` JSON for a TFHE stage. -/
def stageExecGraphJson (s : Stage) : String :=
  let name := match s with
    | .keyGen => "KeyGen"
    | .enc    => "Enc"
    | .eval   => "Eval"
    | .dec    => "Dec"
  LatticeIR.stageExecGraphJson "LatticeIR+tfhe.blind_rotation" ("TFHE." ++ name) (design s)

end MxxImplFHETfhe
