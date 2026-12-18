import LHMatrixDigits
import Stage_obfuscate_Facts

/-! Generated normalized label decoder source keys. -/
set_option autoImplicit false
set_option maxHeartbeats 4000000
namespace Stage_obfuscate
open Mxx.Primitives MxxRuntime MxxExponentLut LHProof
/-- Actual hashSourceRaw187 source key entries. -/
noncomputable def hashSourceRaw187 {backend : BackendContext} {model : HashModel} {params : Params}
    {x lane : Nat} (c : parallel_parallel_generatedRoot_100_187.Ctx backend model params x lane) :
    Fin 2 → Fin 2 → ExactMatrix modulus_0 8 1 25 := ![![parallel_parallel_generatedRoot_100_187.w_44_0 c, parallel_parallel_generatedRoot_100_187.w_49_0 c], ![parallel_parallel_generatedRoot_100_187.w_271_0 c, parallel_parallel_generatedRoot_100_187.w_274_0 c]]

/-- Actual hashSourceRight187 source key entries. -/
noncomputable def hashSourceRight187 {backend : BackendContext} {model : HashModel} {params : Params}
    {x lane : Nat} (c : parallel_parallel_generatedRoot_100_187.Ctx backend model params x lane) :
    Fin 2 → Fin 2 → ExactMatrix modulus_0 8 1 25 := ![![parallel_parallel_generatedRoot_100_187.w_4_0 c, parallel_parallel_generatedRoot_100_187.w_6_0 c], ![parallel_parallel_generatedRoot_100_187.w_50_0 c, parallel_parallel_generatedRoot_100_187.w_58_0 c]]

/-- The actual decoder source selection is its normalized raw-hash column action. -/
theorem hash_source_key187 {backend : BackendContext} {model : HashModel} {params : Params}
    {x lane : Nat} (c : parallel_parallel_generatedRoot_100_187.Ctx backend model params x lane) {out : _}
    (hb : parallel_parallel_generatedRoot_100_187.body backend model params x lane c.inputs out c.witness)
    {L : RegularLayout modulus_0} (hL : backend.regularLayout modulus_0 8 = some L)
    (hexact : L.droppedModuli = 0) (hm : 1 * L.digitCount = 25)
    (b : Fin 2) (hi : parallel_parallel_generatedRoot_100_187.w_18_0 c = Int.ofNat b) :
    ![parallel_parallel_generatedRoot_100_187.w_63_0 c, parallel_parallel_generatedRoot_100_187.w_280_0 c] =
      fun k ↦ MxxExponentLut.pairMul (hashSourceRaw187 c k)
        (stackDigits (decOf L hm)
          ((219089036031829445592811799854487743320524387605977847215365204910691587089 : ExactPoly modulus_0 8) • hashSourceRight187 c 0 b)
          ((219089036031829445592811799854487743320524387605977847215365204910691587089 : ExactPoly modulus_0 8) • hashSourceRight187 c 1 b)) := by
  have F := parallel_parallel_generatedRoot_100_187.facts c hb
  have h46 := decompose_columns_eq hL hexact hm F.c1.h46_0
  have h52 := decompose_columns_eq hL hexact hm F.c1.h52_0
  have h56 := decompose_columns_eq hL hexact hm F.c1.h56_0
  have h60 := decompose_columns_eq hL hexact hm F.c1.h60_0
  have h63 := F.c2.h63_0
  have h280 := F.c21.h280_0
  rw [hi] at h63 h280
  have hb0 : (0 : Int) ≤ Int.ofNat b := by simp only [Int.ofNat_eq_natCast]; omega
  have hb1 : Int.ofNat b < 2 := by have hb := b.isLt; simp only [Int.ofNat_eq_natCast]; omega
  have s0 := select_two hb0 hb1 h63
  have s1 := select_two hb0 hb1 h280
  have scale_matrix (X : ExactMatrix modulus_0 8 1 25) :
      matrixScale 219089036031829445592811799854487743320524387605977847215365204910691587089 X = (219089036031829445592811799854487743320524387605977847215365204910691587089 : ExactPoly modulus_0 8) • X := by
    funext r k
    simp [matrixScale, smul_eq_mul]
  funext k
  fin_cases k <;> fin_cases b <;>
    (norm_num [Matrix.cons_val_zero, Matrix.cons_val_one] at s0 s1 ⊢
     simp only [s0, s1]
     simp only [parallel_parallel_generatedRoot_100_187.w_54_0, parallel_parallel_generatedRoot_100_187.w_62_0,
       parallel_parallel_generatedRoot_100_187.w_276_0, parallel_parallel_generatedRoot_100_187.w_279_0,
       parallel_parallel_generatedRoot_100_187.w_47_0, parallel_parallel_generatedRoot_100_187.w_53_0, parallel_parallel_generatedRoot_100_187.w_57_0, parallel_parallel_generatedRoot_100_187.w_61_0,
       parallel_parallel_generatedRoot_100_187.w_272_0, parallel_parallel_generatedRoot_100_187.w_275_0, parallel_parallel_generatedRoot_100_187.w_277_0, parallel_parallel_generatedRoot_100_187.w_278_0,
       h46, h52, h56, h60,
       parallel_parallel_generatedRoot_100_187.w_45_0, parallel_parallel_generatedRoot_100_187.w_51_0, parallel_parallel_generatedRoot_100_187.w_55_0, parallel_parallel_generatedRoot_100_187.w_59_0,
       hashSourceRaw187, hashSourceRight187, Matrix.cons_val_zero, Matrix.cons_val_one,
       MxxExponentLut.pairMul, topRows_stackDigits, bottomRows_stackDigits,
       matrixMul, matrixAdd, scale_matrix])
end Stage_obfuscate
