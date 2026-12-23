import LatticeIR
import Tfhe.Problem

/-!
# TFHE Protocol Design on Shared `LatticeIR` + Minimal `tfhe.blind_rotation` Extension

Expresses all four stages of bootstrapped CGGI TFHE (`KeyGen`, `Enc`, `Eval`, `Dec`) using
the shared `LatticeIR.Op` opcode set plus **only one** TFHE-local opcode:

- `tfhe.blind_rotation` (paired with the Lachesis-decodable ABI v1 CUDA kernel
  `schemes/fhe/tfhe/cuda/ptx/tfhe_blind_rotation_abi_v1.ptx`).
-/

namespace Tfhe

open LatticeIR FHE

/-- Closed opcode enumeration for hardware reflection. -/
inductive TfheOp where
  | matrixAdd
  | matrixSub
  | matrixMul
  | matrixNegate
  | matrixScale
  | ringAutomorphism
  | multiplyMonomial
  | modulusSwitch
  | modulusReduce
  | rnsModUp
  | rnsModDown
  | blockModSwitch
  | transpose
  | slice
  | concat
  | gadgetDecompose
  | extractCoefficient
  | liftToConstPoly
  | packPolyCoeffs
  | uniformResidueSample
  | uniformIntervalSample
  | gaussianSample
  | trapdoorSample
  | preimageSample
  | thresholdDecode
  | select
  | innerProduct
  | batchInnerProduct
  | rowDotProduct
  | rowSelectSum
  | bgvCtMul
  | bgvKsMul
  | tfheNandSetup
  | tfheExtractModswitch
  | tfheKeySwitch
  | rnsModUpWithTables
  | rnsModDownWithTables
  | blindRotation
  deriving Repr, DecidableEq

def ofLattice : LatticeIR.Op → TfheOp
  | .matrixAdd => .matrixAdd
  | .matrixSub => .matrixSub
  | .matrixMul => .matrixMul
  | .matrixNegate => .matrixNegate
  | .matrixScale => .matrixScale
  | .ringAutomorphism => .ringAutomorphism
  | .multiplyMonomial => .multiplyMonomial
  | .modulusSwitch => .modulusSwitch
  | .modulusReduce => .modulusReduce
  | .rnsModUp => .rnsModUp
  | .rnsModDown => .rnsModDown
  | .blockModSwitch => .blockModSwitch
  | .transpose => .transpose
  | .slice => .slice
  | .concat => .concat
  | .gadgetDecompose => .gadgetDecompose
  | .extractCoefficient => .extractCoefficient
  | .liftToConstPoly => .liftToConstPoly
  | .packPolyCoeffs => .packPolyCoeffs
  | .uniformResidueSample => .uniformResidueSample
  | .uniformIntervalSample => .uniformIntervalSample
  | .gaussianSample => .gaussianSample
  | .trapdoorSample => .trapdoorSample
  | .preimageSample => .preimageSample
  | .thresholdDecode => .thresholdDecode
  | .select => .select
  | .innerProduct => .innerProduct
  | .batchInnerProduct => .batchInnerProduct
  | .rowDotProduct => .rowDotProduct
  | .rowSelectSum => .rowSelectSum
  | .bgvCtMul => .bgvCtMul
  | .bgvKsMul => .bgvKsMul
  | .tfheNandSetup => .tfheNandSetup
  | .tfheExtractModswitch => .tfheExtractModswitch
  | .tfheKeySwitch => .tfheKeySwitch
  | .rnsModUpWithTables => .rnsModUpWithTables
  | .rnsModDownWithTables => .rnsModDownWithTables

private def shared : TfheOp → Option LatticeIR.Op
  | .matrixAdd => some .matrixAdd
  | .matrixSub => some .matrixSub
  | .matrixMul => some .matrixMul
  | .matrixNegate => some .matrixNegate
  | .matrixScale => some .matrixScale
  | .ringAutomorphism => some .ringAutomorphism
  | .multiplyMonomial => some .multiplyMonomial
  | .modulusSwitch => some .modulusSwitch
  | .modulusReduce => some .modulusReduce
  | .rnsModUp => some .rnsModUp
  | .rnsModDown => some .rnsModDown
  | .blockModSwitch => some .blockModSwitch
  | .transpose => some .transpose
  | .slice => some .slice
  | .concat => some .concat
  | .gadgetDecompose => some .gadgetDecompose
  | .extractCoefficient => some .extractCoefficient
  | .liftToConstPoly => some .liftToConstPoly
  | .packPolyCoeffs => some .packPolyCoeffs
  | .uniformResidueSample => some .uniformResidueSample
  | .uniformIntervalSample => some .uniformIntervalSample
  | .gaussianSample => some .gaussianSample
  | .trapdoorSample => some .trapdoorSample
  | .preimageSample => some .preimageSample
  | .thresholdDecode => some .thresholdDecode
  | .select => some .select
  | .innerProduct => some .innerProduct
  | .batchInnerProduct => some .batchInnerProduct
  | .rowDotProduct => some .rowDotProduct
  | .rowSelectSum => some .rowSelectSum
  | .bgvCtMul => some .bgvCtMul
  | .bgvKsMul => some .bgvKsMul
  | .tfheNandSetup => some .tfheNandSetup
  | .tfheExtractModswitch => some .tfheExtractModswitch
  | .tfheKeySwitch => some .tfheKeySwitch
  | .rnsModUpWithTables => some .rnsModUpWithTables
  | .rnsModDownWithTables => some .rnsModDownWithTables
  | .blindRotation => none

theorem ofLattice_injective : Function.Injective ofLattice :=
  Function.LeftInverse.injective (g := fun x => (shared x).getD .matrixAdd)
    (by intro x; cases x <;> rfl)

def TfheOp.opId (o : TfheOp) : String :=
  (shared o).elim "tfhe.blind_rotation" LatticeIR.Op.opId

theorem TfheOp.opId_injective : Function.Injective TfheOp.opId := by
  have inv : ∀ o, shared o = none → o = .blindRotation := by
    intro o; cases o <;> simp [shared]
  have back : ∀ o x, shared o = some x → o = ofLattice x := by
    intro o x; cases o <;> simp [shared] <;> rintro rfl <;> rfl
  have disj : ∀ x : LatticeIR.Op, x.opId ≠ "tfhe.blind_rotation" := by
    intro x; cases x <;> decide
  intro a b h
  unfold TfheOp.opId at h
  cases ha : shared a <;> cases hb : shared b <;> rw [ha, hb] at h
  · exact (inv a ha).trans (inv b hb).symm
  · exact False.elim (disj _ h.symm)
  · exact False.elim (disj _ h)
  · exact (back a _ ha).trans ((congrArg ofLattice (Op.opId_injective h)).trans (back b _ hb).symm)

abbrev keyPair : Ty := .mat ⊠ .mat
abbrev lwe : Ty := .mat ⊠ .scalar

/-- `blindRotation` carries the exact 6-view ABI v1 operand layout
`((init_a, init_b), mask, (bsk_a, bsk_b), ntt_tables) -> (out_a, out_b)`. -/
def tfheOpSpec : OpSpec TfheOp where
  opId := TfheOp.opId
  dom o := (shared o).elim (keyPair ⊠ .mat ⊠ keyPair ⊠ .mat) Op.dom
  cod o := (shared o).elim keyPair Op.cod
  opId_injective := TfheOp.opId_injective

theorem ofLattice_spec (o : Op) :
    tfheOpSpec.opId (ofLattice o) = o.opId ∧ tfheOpSpec.dom (ofLattice o) = o.dom ∧
    tfheOpSpec.cod (ofLattice o) = o.cod := by cases o <;> exact ⟨rfl, rfl, rfl⟩

/-- Protocol stages of bootstrapped TFHE. -/
inductive Stage where
  | keyGen | enc | eval | dec
  deriving Repr, DecidableEq

/-- Public profile operands are supplied explicitly. KeyGen receives gadget columns for
both BK sides and KSK and outputs `(pk, sk, evk)`. Enc receives `(index0, pk, msg)`.
Eval receives index zero, 5Δ, the constant test polynomial, and the NTT tables, followed
by the keys and ciphertexts. -/
def stageIn : Stage → Ty
  | .keyGen => keyPair ⊠ .mat
  | .enc => .scalar ⊠ keyPair ⊠ .bits
  | .eval => (.scalar ⊠ .mat ⊠ .mat ⊠ .mat) ⊠ (keyPair ⊠ keyPair) ⊠ lwe ⊠ lwe
  | .dec => .mat ⊠ lwe

def stageOut : Stage → Ty
  | .keyGen => keyPair ⊠ .mat ⊠ keyPair ⊠ keyPair
  | .enc | .eval => lwe
  | .dec => .bits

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
local notation "h11" => Expr.var v11
local notation "h12" => Expr.var v12
local notation "h14" => Expr.var v14
local notation "h15" => Expr.var v15
local notation "h17" => Expr.var v17
local notation "h18" => Expr.var v18
local notation "h19" => Expr.var v19
local notation "h20" => Expr.var v20
local notation "h22" => Expr.var v22

local notation "h13" => Expr.var v13
local notation "h16" => Expr.var v16
abbrev Body (s : Stage) := Graph tfheOpSpec [stageIn s] (stageOut s)


/-- The two BK columns select the constant and secret sides of the gadget; `pk` consists of
`m_pk` fresh LWE encryptions of `0` under `s`. -/
def keyGenGraph : Body .keyGen :=
  .bind .uniformIntervalSample .unit <| -- s
  .bind .uniformIntervalSample .unit <| -- S
  .bind .uniformResidueSample .unit <| -- A
  .bind .gaussianSample .unit <|
  .bind .matrixMul (.pair h1 h2) <|
  .bind .matrixAdd (.pair h0 h1) <|
  .bind .matrixMul (.pair (.fst (.fst h6)) h5) <|
  .bind .matrixMul (.pair h0 h5) <| -- s_i 2^k S on the secret side
  .bind .matrixMul (.pair (.snd (.fst h8)) h7) <| -- s_i 2^k on the constant side
  .bind .matrixSub (.pair h0 h1) <|
  .bind .matrixAdd (.pair h4 h0) <| -- BK body
  .bind .uniformResidueSample .unit <| -- KSK mask
  .bind .gaussianSample .unit <|
  .bind .batchInnerProduct (.pair h1 h12) <|
  .bind .matrixAdd (.pair h0 h1) <|
  .bind .matrixMul (.pair (.snd h15) h13) <|
  .bind .matrixAdd (.pair h1 h0) <| -- KSK body
  .bind .uniformResidueSample .unit <| -- PK mask
  .bind .gaussianSample .unit <|
  .bind .batchInnerProduct (.pair h1 h18) <|
  .bind .matrixAdd (.pair h0 h1) <| -- PK body
  .ret (.pair (.pair h3 h0) (.pair h20 (.pair (.pair h18 h10) (.pair h9 h4))))

def encGraph : Body .enc :=
  .bind .uniformIntervalSample .unit <| -- binary subset-sum coin r ∈ {0,1}^{m_pk}
  .bind .packPolyCoeffs (.snd (.snd h1)) <|
  .bind .rowSelectSum (.pair (.fst (.fst (.snd h2))) h1) <| -- a = r^T · pkA
  .bind .rowSelectSum (.pair (.snd (.fst (.snd h3))) h2) <| -- b₀ = r^T · pkB
  .bind .matrixAdd (.pair h0 h2) <|
  .bind .extractCoefficient (.pair (.fst h5) h0) <|
  .ret (.pair h3 h0)

/-- The accumulator exponent is the switched negative body. Transposition of the
negacyclic multiplication matrix followed by the first column gives the extracted mask. -/
def evalGraph : Body .eval :=
  .bind .matrixAdd (.pair (.fst (.fst (.snd (.snd h0)))) (.fst (.snd (.snd (.snd h0))))) <|
  .bind .matrixNegate h0 <|
  .bind .modulusSwitch h0 <| -- switched mask
  .bind .liftToConstPoly (.snd (.fst (.snd (.snd h3)))) <|
  .bind .liftToConstPoly (.snd (.snd (.snd (.snd h4)))) <|
  .bind .matrixSub (.pair (.fst (.snd (.fst h5))) h1) <|
  .bind .matrixSub (.pair h0 h1) <|
  .bind .modulusSwitch h0 <|
  .bind .matrixNegate h0 <|
  .bind .extractCoefficient (.pair (.fst (.fst h9)) h0) <|
  .bind .multiplyMonomial (.pair h0 (.fst (.snd (.snd (.fst h10))))) <|
  .bind .matrixSub (.pair h0 h0) <|
  .bind .blindRotation
    (.pair (.pair h0 h1)
      (.pair h9 (.pair (.fst (.fst (.snd h12))) (.snd (.snd (.snd (.fst h12))))))) <|
  .bind .transpose (.fst h0) <|
  .bind .slice h0 <| -- extracted mask
  .bind .extractCoefficient (.pair (.fst (.fst h15)) (.snd h2)) <|
  .bind .gadgetDecompose h1 <|
  .bind .rowSelectSum (.pair (.fst (.snd (.fst (.snd h17)))) h0) <|
  .bind .matrixNegate h0 <|
  .bind .rowSelectSum (.pair (.snd (.snd (.fst (.snd h19)))) h2) <|
  .bind .liftToConstPoly h4 <|
  .bind .matrixSub (.pair h0 h1) <|
  .bind .extractCoefficient (.pair (.fst (.fst h22)) h0) <|
  .ret (.pair h4 h0)

def decGraph : Body .dec :=
  .bind .innerProduct (.pair (.fst (.snd h0)) (.fst h0)) <|
  .bind .liftToConstPoly h0 <|
  .bind .liftToConstPoly (.snd (.snd h2)) <|
  .bind .matrixSub (.pair h0 h1) <|
  .bind .thresholdDecode h0 <|
  .ret h0

/-- Complete TFHE design over `TfheOp`. -/
def design : Design tfheOpSpec stageIn stageOut
  | .keyGen => keyGenGraph
  | .enc    => encGraph
  | .eval   => evalGraph
  | .dec    => decGraph

/-- Emit a structural DAG preview (`sigaba-exec-graph-v1`, 1B/8B placeholder leaf widths,
empty artifact maps) for a TFHE stage. Use `nativeNandExecGraphJson` for concrete PTX-bound
ABI v1 GPU execution of the native `TFHE_LIB_PARAMETERS` NAND pipeline. -/
def stageExecGraphJson (s : Stage) : String :=
  let name := match s with
    | .keyGen => "KeyGen"
    | .enc    => "Enc"
    | .eval   => "Eval"
    | .dec    => "Dec"
  LatticeIR.stageExecGraphJson "LatticeIR+tfhe.blind_rotation" ("TFHE." ++ name) (design s)

/-- Concrete native `TFHE_LIB_PARAMETERS` NAND GPU pipeline
(`tfhe_nand_setup -> tfhe.blind_rotation -> tfhe_extract_modswitch -> tfhe_key_switch`):
inputs `(left, right, ntt_tables)`, `((bsk_a, bsk_b), (ksk_a, ksk_b))` produce refreshed LWE `out`. -/
def nativeNandGraph :
    Graph tfheOpSpec [.mat ⊠ .mat ⊠ .mat, keyPair ⊠ keyPair] .mat :=
  .bind .tfheNandSetup (.var .here) <|
  .bind .blindRotation
    (.pair (.pair (.fst (.snd (.var .here))) (.snd (.snd (.var .here))))
      (.pair (.fst (.var .here))
        (.pair (.fst (.var (.prev (.prev .here))))
          (.snd (.snd (.var (.prev .here))))))) <|
  .bind .tfheExtractModswitch
    (.pair (.fst (.var .here))
      (.pair (.snd (.var .here)) (.snd (.snd (.var (.prev (.prev .here))))))) <|
  .bind .tfheKeySwitch
    (.pair (.var .here) (.snd (.var (.prev (.prev (.prev (.prev .here))))))) <|
  .ret (.var .here)

/-- Native `TFHE_LIB_PARAMETERS` CRT primes (`q0 = 65537`, `q1 = 79873`). -/
abbrev nativeQ0 : ℕ := 65537
abbrev nativeQ1 : ℕ := 79873
abbrev nativeTestPolyQ0 : ℕ := (nativeQ0 * nativeQ1 / 8) % nativeQ0
abbrev nativeTestPolyQ1 : ℕ := (nativeQ0 * nativeQ1 / 8) % nativeQ1
abbrev nativeInvQ0ModQ1 : ℕ := 11416

theorem nativeTestPolyQ0_val : nativeTestPolyQ0 = 8192 := by decide
theorem nativeTestPolyQ1_val : nativeTestPolyQ1 = 9984 := by decide
theorem nativeInvQ0ModQ1_spec : (nativeQ0 * nativeInvQ0ModQ1) % nativeQ1 = 1 := by decide

open AbiV1 in
/-- Concrete PTX-bound `sigaba-exec-graph-v1` JSON for native `TFHE_LIB_PARAMETERS` NAND
(`n = 630`, `N = 1024`, `Q = [65537, 79873]`) with checked `LatticeIR.AbiV1` buffer sizes,
derived CRT/test-polynomial parameters, launch configurations, and `kernels.json` SHA-256 digests. -/
def nativeNandExecGraphJson : Except String String :=
  PGraph.stageExecGraphJsonWith "LatticeIR+tfhe.blind_rotation" "TFHE.NativeNand"
    (P := fun _ => OpExecAbi)
    ⟨nativeNandGraph,
      tfheNandSetup nativeTestPolyQ0 nativeTestPolyQ1,
      tfheBlindRotation,
      tfheExtractModswitch nativeInvQ0ModQ1,
      tfheKeySwitch,
      ()⟩
    [2524, 2524, tfheTables,
      630 * 12 * 8192, 630 * 12 * 8192,
      1024 * 8 * 630 * 4, 1024 * 8 * 4]
    (fun _ a => a) 256

#guard nativeNandExecGraphJson.isOk

end Tfhe
