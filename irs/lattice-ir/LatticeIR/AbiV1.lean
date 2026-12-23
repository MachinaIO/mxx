import LatticeIR.ExecGraph
import LatticeIR.Op

/-! Layouts for the checked-in ABI v1 PTX payloads. Digests identify the entire PTX file.
Regenerate these constants when rebuilding the corresponding CUDA artifacts. -/
namespace LatticeIR.AbiV1

def latticeDigest := "5bdfe339b0485e03d33e4ee5d1d4e59fd372a1cad72aa0b4a373c9fdef2dc085"
def rotationDigest := "d144b5f6ff89206a5f316e9ef149f69d2b8e04fd0ba7a72aa343bba14e137816"

private def kernel (symbol : String) (xs ys params : List ℕ) (blocks : ℕ)
    (shared scratch : ℕ := 0) (coop : Bool := false) (digest := latticeDigest) : OpExecAbi :=
  { inputBytes := xs, outputBytes := ys, scalarParams := params, scratchBytes := scratch
    artifacts := [⟨"ptx", symbol, digest, some ⟨(blocks, 1, 1), (256, 1, 1), shared, coop⟩⟩] }

def row (limbs : ℕ) := 8 * 8192 * limbs
def tables (limbs : ℕ) := 8 * 49168 * limbs

def bgvCtMul (l e : ℕ) := kernel "mxx_bgv_ct_mul_rns64"
  [2 * row l, 2 * row l, tables e] [3 * row l] [l, 8192] (32 * l)

def rnsModUp (l e : ℕ) := kernel "mxx_rns_mod_up_64"
  [3 * row l, tables e] [l * row e] [l, e] (4 * l * e) 16896 (row l) true

def bgvKsMul (d e : ℕ) := kernel "mxx_bgv_ks_mul_rns64"
  [d * row e, 2 * d * row e, tables e] [2 * row e] [d, e, 8192] (32 * e)

/-- The base quad port remains allocated even when addition is disabled. -/
def rnsModDown (l : ℕ) (add : Bool) := kernel "mxx_rns_mod_down_64"
  [2 * row (l + 1), tables (l + 1), 3 * row l] [2 * row l] [l, add.toNat]
  (8 * l) 16896 (row 2) true

def tfheTables := 2 * 6152 * 4

def tfheNandSetup (v₀ v₁ : ℕ) := kernel "mxx_tfhe_nand_setup"
  [2524, 2524, tfheTables] [2520, 8192, 8192] [630, 2, v₀, v₁] 2 8192

def tfheBlindRotation := kernel "mxx_tfhe_blind_rotation_abi_v1"
  [8192, 8192, 2520, 630 * 12 * 8192, 630 * 12 * 8192, tfheTables]
  [8192, 8192] [630, 32, 2, 6, 3, 2] 24 36864 49152 true rotationDigest

def tfheExtractModswitch (inv : ℕ) := kernel "mxx_tfhe_extract_modswitch"
  [8192, 8192, tfheTables] [4100] [inv] 1 16384

def tfheKeySwitch := kernel "mxx_tfhe_key_switch"
  [4100, 1024 * 8 * 630 * 4, 1024 * 8 * 4] [2524] [1024, 630, 2, 8] 3 8192

end LatticeIR.AbiV1
