import LatticeIR.ExecGraph
import LatticeIR.Op

/-! Layouts for the checked-in ABI v1 PTX payloads. Digests identify the entire PTX file.
Regenerate these constants when rebuilding the corresponding CUDA artifacts. -/
namespace LatticeIR.AbiV1

def latticeDigest := "d612a09a46b032a28bcb9038a476af2ea4e30672d45187d4eeaec90b3b261cba"
def rotationDigest := "565f4d4203256353d74f224a5c2bc4d58ea185f85d9dae43c7ee98eb399574d3"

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

def matrixAddRns64 (l deg polys : ℕ) := kernel "mxx_matrix_add_rns64"
  [8 * l * deg * polys, 8 * l * deg * polys, tables l] [8 * l * deg * polys]
  [l, deg, polys] ((l * deg * polys + 255) / 256)

def matrixSubRns64 (l deg polys : ℕ) := kernel "mxx_matrix_sub_rns64"
  [8 * l * deg * polys, 8 * l * deg * polys, tables l] [8 * l * deg * polys]
  [l, deg, polys] ((l * deg * polys + 255) / 256)

def matrixNegRns64 (l deg polys : ℕ) := kernel "mxx_matrix_neg_rns64"
  [8 * l * deg * polys, tables l] [8 * l * deg * polys]
  [l, deg, polys] ((l * deg * polys + 255) / 256)

/-- The caller supplies `fInv = q2 % t` matching `MxxImplFHEBgv.NativeProfile.drop_phase`
    to cancel the level-drop scaling factor introduced by `mxx_rns_mod_down_64`. -/
def bgvDecryptPhase (t fInv invQ0ModQ1 : ℕ) := kernel "mxx_bgv_decrypt_phase_rns64"
  [2 * row 2, row 2, tables 2] [row 1] [t, fInv, invQ0ModQ1] 1 16896 131072

def tfheDecryptLwe (n : ℕ) := kernel "mxx_tfhe_decrypt_lwe"
  [4 * (n + 1), 4 * n] [4] [n] 1

end LatticeIR.AbiV1
