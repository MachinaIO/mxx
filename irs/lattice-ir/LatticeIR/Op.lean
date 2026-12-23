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

BGV and ExpLUT PE require zero implementation-specific opcodes. TFHE adds only the single
fused subgraph kernel `tfhe.blind_rotation` locally inside `implementations/fhe/tfhe/`
(mirroring `BLIND_ROTATION_SUBGRAPH` in `crates/fhe/src/tfhe.rs`).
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
  deriving Repr, DecidableEq

/-- Canonical runtime `op_id` strings (prefixed `mxx.`). -/
def Op.opId : Op → String
  | .matrixAdd             => "mxx.matrix_add"
  | .matrixSub             => "mxx.matrix_sub"
  | .matrixMul             => "mxx.matrix_mul"
  | .matrixNegate          => "mxx.matrix_negate"
  | .matrixScale           => "mxx.matrix_scale"
  | .ringAutomorphism      => "mxx.ring_automorphism"
  | .multiplyMonomial      => "mxx.multiply_monomial"
  | .modulusSwitch         => "mxx.modulus_switch"
  | .modulusReduce         => "mxx.modulus_reduce"
  | .rnsModUp              => "mxx.rns_mod_up"
  | .rnsModDown            => "mxx.rns_mod_down"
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

theorem Op.opId_injective : Function.Injective Op.opId := by
  intro a b h
  cases a <;> cases b <;> first | rfl | (simp [Op.opId] at h)

def Op.dom : Op → Ty
  | .matrixAdd | .matrixSub | .matrixMul | .concat => .mat ⊠ .mat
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
  | .extractCoefficient => .scalar
  | .thresholdDecode => .bits
  | _ => .mat

/-- `OpSpec` for the shared lattice opcode set. -/
def opSpec : OpSpec Op where
  opId := Op.opId
  dom := Op.dom
  cod := Op.cod
  opId_injective := Op.opId_injective

end LatticeIR
