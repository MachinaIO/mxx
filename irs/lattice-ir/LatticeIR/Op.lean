import LatticeIR.Graph

/-!
# Shared Lattice Opcodes (`LatticeIR.Op`)

Mirrors the shared executable node vocabulary of `mxx`'s `crates/ir-core/src/node.rs`
in pure Lean 4, covering ExpLUT PE, leveled RNS-BGV, and CGGI TFHE with a single common
opcode set:

- **Matrix & ring arithmetic**: `matrixAdd`, `matrixSub`, `matrixMul`, `matrixNegate`,
  `matrixScale`, `ringAutomorphism`, `multiplyMonomial`
- **Ring & modulus conversion**: `modulusSwitch`, `modulusReduce`, `rnsModUp`, `rnsModDown`,
  `blockModSwitch`
- **Shape, decomposition & coefficients**: `transpose`, `slice`, `concat`, `gadgetDecompose`,
  `extractCoefficient`, `liftToConstPoly`, `packPolyCoeffs`
- **Samplers**: `uniformResidueSample`, `uniformIntervalSample`, `gaussianSample`,
  `trapdoorSample`, `preimageSample`
- **Decoding & control**: `thresholdDecode`, `select`

-/

namespace LatticeIR

/-- Closed nullary set of shared lattice opcodes aligned with `crates/ir-core/src/node.rs`. -/
inductive Op where
  -- Matrix & ring arithmetic
  | matrixAdd
  | matrixSub
  | matrixMul
  | matrixNegate
  | matrixScale
  | ringAutomorphism
  | multiplyMonomial
  -- Ring & modulus conversion
  | modulusSwitch
  | modulusReduce
  | rnsModUp
  | rnsModDown
  | blockModSwitch
  -- Shape, decomposition & coefficients
  | transpose
  | slice
  | concat
  | gadgetDecompose
  | extractCoefficient
  | liftToConstPoly
  | packPolyCoeffs
  -- Samplers
  | uniformResidueSample
  | uniformIntervalSample
  | gaussianSample
  | trapdoorSample
  | preimageSample
  -- Decoding & control
  | thresholdDecode
  | select
  | innerProduct
  | batchInnerProduct
  | rowDotProduct
  | rowSelectSum
  | bgvCtMul | bgvKsMul | tfheNandSetup | tfheExtractModswitch | tfheKeySwitch
  | rnsModUpWithTables | rnsModDownWithTables
  deriving Repr, DecidableEq

/-- Canonical runtime `op_id` strings (prefixed `mxx.`). -/
def Op.opId : Op → String
  | .bgvCtMul => "mxx.bgv_ct_mul"
  | .bgvKsMul => "mxx.bgv_ks_mul"
  | .tfheNandSetup => "mxx.tfhe_nand_setup"
  | .tfheExtractModswitch => "mxx.tfhe_extract_modswitch"
  | .tfheKeySwitch => "mxx.tfhe_key_switch"
  | .rnsModUpWithTables => "mxx.rns_mod_up"
  | .rnsModDownWithTables => "mxx.rns_mod_down"
  | .matrixAdd             => "mxx.matrix_add"
  | .matrixSub             => "mxx.matrix_sub"
  | .matrixMul             => "mxx.matrix_mul"
  | .matrixNegate          => "mxx.matrix_neg"
  | .matrixScale           => "mxx.matrix_scale"
  | .ringAutomorphism      => "mxx.ring_automorphism"
  | .multiplyMonomial      => "mxx.multiply_monomial"
  | .modulusSwitch         => "mxx.modulus_switch"
  | .modulusReduce         => "mxx.modulus_reduce"
  | .rnsModUp              => "mxx.rns_mod_up_unary"
  | .rnsModDown            => "mxx.rns_mod_down_unary"
  | .blockModSwitch        => "mxx.block_mod_switch"
  | .transpose             => "mxx.transpose"
  | .slice                 => "mxx.slice"
  | .concat                => "mxx.concat"
  | .gadgetDecompose       => "mxx.gadget_decompose"
  | .extractCoefficient    => "mxx.extract_coefficient"
  | .liftToConstPoly       => "mxx.lift_to_const_poly"
  | .packPolyCoeffs        => "mxx.pack_poly_coeffs"
  | .uniformResidueSample  => "mxx.uniform_residue_sample"
  | .uniformIntervalSample => "mxx.uniform_interval_sample"
  | .gaussianSample        => "mxx.gaussian_sample"
  | .trapdoorSample        => "mxx.trapdoor_sample"
  | .preimageSample        => "mxx.preimage_sample"
  | .thresholdDecode       => "mxx.threshold_decode"
  | .select                => "mxx.select"
  | .innerProduct          => "mxx.inner_product"
  | .batchInnerProduct     => "mxx.batch_inner_product"
  | .rowDotProduct         => "mxx.row_dot_product"
  | .rowSelectSum          => "mxx.row_select_sum"

theorem Op.opId_injective : Function.Injective Op.opId := by
  intro a b h
  cases a <;> cases b <;> first | rfl | (simp [Op.opId] at h)

def Op.dom : Op → Ty
  | .bgvCtMul | .bgvKsMul | .tfheNandSetup | .tfheExtractModswitch | .tfheKeySwitch
  | .rnsModDownWithTables => .mat ⊠ .mat ⊠ .mat
  | .rnsModUpWithTables => .mat ⊠ .mat
  | .matrixAdd | .matrixSub | .matrixMul | .concat | .innerProduct | .batchInnerProduct
  | .rowDotProduct | .rowSelectSum => .mat ⊠ .mat
  | .matrixNegate | .modulusSwitch | .modulusReduce | .rnsModUp | .rnsModDown
  | .blockModSwitch | .transpose | .slice | .gadgetDecompose => .mat
  | .matrixScale | .ringAutomorphism | .multiplyMonomial | .extractCoefficient => .scalar ⊠ .mat
  | .liftToConstPoly => .scalar
  | .packPolyCoeffs => .bits
  | .uniformResidueSample | .uniformIntervalSample | .gaussianSample | .trapdoorSample => .unit
  | .preimageSample => .mat ⊠ .mat
  | .thresholdDecode => .mat
  | .select => .scalar ⊠ .mat ⊠ .mat

def Op.cod : Op → Ty
  | .tfheNandSetup => .mat ⊠ .mat ⊠ .mat
  | .extractCoefficient | .innerProduct => .scalar
  | .thresholdDecode => .bits
  | _ => .mat

/-- `OpSpec` for the shared lattice opcode set. -/
def opSpec : OpSpec Op where
  opId := Op.opId
  dom := Op.dom
  cod := Op.cod
  opId_injective := Op.opId_injective

end LatticeIR
