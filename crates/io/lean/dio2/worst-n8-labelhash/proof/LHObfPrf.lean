import LHObfLast
import LHLastInput

/-!
# The obfuscation's PRF selector ciphertexts

Each PRF stage of chunk `x` publishes, per bucket slot `i`, a selector ciphertext
(`parallel_parallel_generatedRoot_23_16` for stage one, `_20` for stage two): the top row sampled
from the RHS hash key, the bottom row `sel (t, 1) G - t top` for the slot's selector bit
`sel = table[offset + i]`, so `t top + bot = sel (t, 1) G` (`prf_rhs1`, `prf_rhs2`).
-/

set_option maxHeartbeats 4000000
set_option autoImplicit false

namespace Stage_obfuscate

open Mxx.Primitives MxxRuntime MxxExponentLut LHProof

theorem prf_rhs_core {t : ExactMatrix modulus_0 8 1 1} {sel : Int}
    {w1 w2 w4 w5 o3 o4 : ExactMatrix modulus_0 8 1 25}
    (hreb : centeredRebaseRuns w4 w5)
    (h3 : o3 = matrixMulScalarRight (matrixMulScalarLeft t w5) (liftInteger sel) -
      matrixMulScalarLeft t w1 + 0)
    (h4 : o4 = matrixMulScalarRight w5 (liftInteger sel) - matrixMulScalarLeft t w2 + 0) :
    ∀ j : Fin 2, t 0 0 • ![w1, w2] j + ![o3, o4] j =
      (((sel : ExactPoly modulus_0 8)) * unitPair (t 0 0) j) • w4 := by
  have hG' : w5 = w4 := by
    rw [centeredRebaseRuns_reduce hreb]
    funext r c
    exact reducePoly_centeredIntLift (by norm_num [modulus_0]) (by norm_num) _
  intro j
  subst h3 h4 hG'
  fin_cases j
  · funext r c
    simp only [matrixMulScalarLeft, matrixMulScalarRight, liftInteger, unitPair, Matrix.sub_apply,
      Matrix.add_apply, Matrix.zero_apply, Matrix.smul_apply, smul_eq_mul, Fin.zero_eta,
      Matrix.cons_val_zero, Fin.isValue]
    ring
  · funext r c
    simp only [matrixMulScalarLeft, matrixMulScalarRight, liftInteger, unitPair, Matrix.sub_apply,
      Matrix.add_apply, Matrix.zero_apply, Matrix.smul_apply, smul_eq_mul, Fin.mk_one,
      Matrix.cons_val_one, Matrix.cons_val_fin_one, Fin.isValue]
    ring

/-- **A stage-one PRF selector ciphertext**: `t top + bot = table[off + i] (t, 1) G`. -/
theorem prf_rhs1 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 : Nat}
    {inputs : ByteArray × ExactMatrix modulus_0 8 1 1 × (Fin 32 → Int) × Int × Unit}
    {outputs : ExactMatrix modulus_0 8 1 25 × ExactMatrix modulus_0 8 1 25 ×
      ExactMatrix modulus_0 8 1 25 × ExactMatrix modulus_0 8 1 25 × Unit}
    (h : parallel_parallel_generatedRoot_58_16 backend hashModel params i_0 i_1 inputs outputs) :
    ∃ G : ExactMatrix modulus_0 8 1 25, gadgetMatrixRuns backend 4096 25 G ∧
      ∀ j : Fin 2, inputs.2.1 0 0 • ![outputs.1, outputs.2.1] j + ![outputs.2.2.1, outputs.2.2.2.1] j =
        (((familyAtInt inputs.2.2.1 (inputs.2.2.2.1 + Int.ofNat i_1) : Int) : ExactPoly modulus_0 8) *
          unitPair (inputs.2.1 0 0) j) • G := by
  obtain ⟨w1, w2, w4, w5, v, -, -, hG, hreb, -, -, hv, hout⟩ := h
  refine ⟨w4, hG, ?_⟩
  rw [← familyGetDynamic_at hv, hout]
  exact prf_rhs_core hreb rfl rfl

/-- **A stage-two PRF selector ciphertext**: `t top + bot = table[off + i] (t, 1) G`. -/
theorem prf_rhs2 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 : Nat}
    {inputs : ByteArray × ExactMatrix modulus_0 8 1 1 × (Fin 32 → Int) × Int × Unit}
    {outputs : ExactMatrix modulus_0 8 1 25 × ExactMatrix modulus_0 8 1 25 ×
      ExactMatrix modulus_0 8 1 25 × ExactMatrix modulus_0 8 1 25 × Unit}
    (h : parallel_parallel_generatedRoot_58_20 backend hashModel params i_0 i_1 inputs outputs) :
    ∃ G : ExactMatrix modulus_0 8 1 25, gadgetMatrixRuns backend 4096 25 G ∧
      ∀ j : Fin 2, inputs.2.1 0 0 • ![outputs.1, outputs.2.1] j + ![outputs.2.2.1, outputs.2.2.2.1] j =
        (((familyAtInt inputs.2.2.1 (inputs.2.2.2.1 + Int.ofNat i_1) : Int) : ExactPoly modulus_0 8) *
          unitPair (inputs.2.1 0 0) j) • G := by
  obtain ⟨w1, w2, w4, w5, v, -, -, hG, hreb, -, -, hv, hout⟩ := h
  refine ⟨w4, hG, ?_⟩
  rw [← familyGetDynamic_at hv, hout]
  exact prf_rhs_core hreb rfl rfl

/-- The top row `k` of a PRF selector ciphertext of slot `member` of chunk `x`, with RHS tag
`tag`, sampled from the hash key `seed`. -/
noncomputable def prfTop (tag : Blob) (hashModel : HashModel) (seed : ByteArray) (x member k : Int) :
    ExactMatrix modulus_0 8 1 25 :=
  hashModel.sample modulus_0 8 1 25 seed (MxxRuntime.completeHashTag tag ([.bytes [112, 97, 114, 97, 109, 101, 116, 101, 114, 115], .decimal (113107624228963781594181033493101362863303517002274961336238933002853352749086), .bytes [112, 114, 111, 103, 114, 97, 109], .decimal (69651077346313943864396058020757492305254423511695592355057284522313460167605), .bytes [109, 101, 109, 98, 101, 114], .integer member, .bytes [100, 111, 109, 97, 105, 110], .u64Le (1), .u64Le x, .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le k]))

/-- `rns-bgg/rhs/RhsId(1)/0/1` -/
def tagRhs1 : Blob := [114, 110, 115, 45, 98, 103, 103, 47, 114, 104, 115, 47, 82, 104, 115, 73, 100, 40, 49, 41, 47, 48, 47, 49]

/-- `rns-bgg/rhs/RhsId(2)/1/2` -/
def tagRhs2 : Blob := [114, 110, 115, 45, 98, 103, 103, 47, 114, 104, 115, 47, 82, 104, 115, 73, 100, 40, 50, 41, 47, 49, 47, 50]

/-- **The stage-one selector ciphertexts of chunk `x`**: slot `i` of the chunk publishes the
bottom rows `w_16_2 i`, `w_16_3 i` with `t top + bot = table[16 x + i] (t, 1) G`. -/
theorem prf_chunk1 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {x : Fin 2} (c : parallel_generatedRoot_58.Ctx backend hashModel params x)
    {outs : parallel_generatedRoot_58.OutputType}
    (hc : parallel_generatedRoot_58.body backend hashModel params x c.inputs outs c.witness)
    (i : Fin 16) : ∃ G : ExactMatrix modulus_0 8 1 25, gadgetMatrixRuns backend 4096 25 G ∧
      ∀ j : Fin 2, parallel_generatedRoot_58.w_1_0 c 0 0 •
          ![prfTop tagRhs1 hashModel (parallel_generatedRoot_58.w_0_0 c) (x : Nat) (i : Nat) 0,
            prfTop tagRhs1 hashModel (parallel_generatedRoot_58.w_0_0 c) (x : Nat) (i : Nat) 1] j +
        ![parallel_generatedRoot_58.w_16_2 c i, parallel_generatedRoot_58.w_16_3 c i] j =
        (((familyAtInt (parallel_generatedRoot_58.w_12_0 c) (16 * (x : Nat) + (i : Nat)) : Int) :
          ExactPoly modulus_0 8) * unitPair (parallel_generatedRoot_58.w_1_0 c 0 0) j) • G := by
  have h := (parallel_generatedRoot_58.facts c hc).c0.h16_3 i
  obtain ⟨w1, w2, w4, w5, v, h1, h2, hG, hreb, -, -, hv, hout⟩ := h
  simp only [Prod.mk.injEq] at hout
  obtain ⟨o1, o2, o3, o4, -⟩ := hout
  refine ⟨w4, hG, ?_⟩
  have e1 : prfTop tagRhs1 hashModel (parallel_generatedRoot_58.w_0_0 c) (x : Nat) (i : Nat) 0 = w1 := by
    rw [LHProof.hashSample_eq h1]
    rfl
  have e2 : prfTop tagRhs1 hashModel (parallel_generatedRoot_58.w_0_0 c) (x : Nat) (i : Nat) 1 = w2 := by
    rw [LHProof.hashSample_eq h2]
    rfl
  have ev : (16 * (x : Nat) + (i : Nat) : Int) = parallel_generatedRoot_58.w_15_0 c + Int.ofNat i := by
    show _ = (Int.ofNat x) * 16 + _
    simp
    ring
  rw [e1, e2, o3, o4, ev, ← familyGetDynamic_at hv]
  exact prf_rhs_core hreb rfl rfl

/-- **The stage-two selector ciphertexts of chunk `x`** (`w_20_2 i`, `w_20_3 i`). -/
theorem prf_chunk2 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {x : Fin 2} (c : parallel_generatedRoot_58.Ctx backend hashModel params x)
    {outs : parallel_generatedRoot_58.OutputType}
    (hc : parallel_generatedRoot_58.body backend hashModel params x c.inputs outs c.witness)
    (i : Fin 16) : ∃ G : ExactMatrix modulus_0 8 1 25, gadgetMatrixRuns backend 4096 25 G ∧
      ∀ j : Fin 2, parallel_generatedRoot_58.w_1_0 c 0 0 •
          ![prfTop tagRhs2 hashModel (parallel_generatedRoot_58.w_0_0 c) (x : Nat) (i : Nat) 0,
            prfTop tagRhs2 hashModel (parallel_generatedRoot_58.w_0_0 c) (x : Nat) (i : Nat) 1] j +
        ![parallel_generatedRoot_58.w_20_2 c i, parallel_generatedRoot_58.w_20_3 c i] j =
        (((familyAtInt (parallel_generatedRoot_58.w_17_0 c) (16 * (x : Nat) + (i : Nat)) : Int) :
          ExactPoly modulus_0 8) * unitPair (parallel_generatedRoot_58.w_1_0 c 0 0) j) • G := by
  have h := (parallel_generatedRoot_58.facts c hc).c0.h20_3 i
  obtain ⟨w1, w2, w4, w5, v, h1, h2, hG, hreb, -, -, hv, hout⟩ := h
  simp only [Prod.mk.injEq] at hout
  obtain ⟨o1, o2, o3, o4, -⟩ := hout
  refine ⟨w4, hG, ?_⟩
  have e1 : prfTop tagRhs2 hashModel (parallel_generatedRoot_58.w_0_0 c) (x : Nat) (i : Nat) 0 = w1 := by
    rw [LHProof.hashSample_eq h1]
    rfl
  have e2 : prfTop tagRhs2 hashModel (parallel_generatedRoot_58.w_0_0 c) (x : Nat) (i : Nat) 1 = w2 := by
    rw [LHProof.hashSample_eq h2]
    rfl
  have ev : (16 * (x : Nat) + (i : Nat) : Int) = parallel_generatedRoot_58.w_19_0 c + Int.ofNat i := by
    show _ = (Int.ofNat x) * 16 + _
    simp
    ring
  rw [e1, e2, o3, o4, ev, ← familyGetDynamic_at hv]
  exact prf_rhs_core hreb rfl rfl

end Stage_obfuscate
