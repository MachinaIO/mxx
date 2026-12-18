import LHLabelSourceModel
import LHDecStep99
import LHHashRelAlgebra

/-! Generated actual label decoder source-row transport. -/
set_option autoImplicit false
set_option maxHeartbeats 4000000
set_option maxRecDepth 200000
namespace Stage_evaluate
open Mxx.Primitives MxxRuntime MxxExponentLut LHProof

/-- Every actual decoder source is the same parent expression and component. -/
theorem label_source_wire {backend : BackendContext} {model : HashModel} {params : Params}
    (cS : sequential_generatedRoot_79.Ctx backend model params 0)
    (jk jcol : Nat) (hjk : jk < 2)
    (w1 : parallel_sequential_generatedRoot_79_707.Witness) (w2 : scope_306.Witness)
    (w3 : scope_107.Witness) {out : _}
    (hb : scope_107.body backend model params 0 0 jk jcol (dctx_99_3 (i := jcol) (dctx_99_2 (i := jk) (dctx_99_1 (i := 0) cS w1) w2) w3).inputs out w3)
    {L : RegularLayout modulus_0} (hL : backend.regularLayout modulus_0 8 = some L)
    (hexact : L.droppedModuli = 0) (hm : 1 * L.digitCount = 25)
    (hseed : sequential_generatedRoot_79.w_41_0 cS = sequential_generatedRoot_79.w_345_0 cS)
    {ν : ErrorPoly 8}
    (HP : sequential_generatedRoot_79.w_706_6 cS 0 =
      fun _ _ ↦ reducePoly modulus_0 8 (256 * ν)) :
    scope_107.w_57_0 (dctx_99_3 (i := jcol) (dctx_99_2 (i := jk) (dctx_99_1 (i := 0) cS w1) w2) w3) = labelSourceRows cS L hm ν ⟨jk, hjk⟩ := by
  let c := (dctx_99_3 (i := jcol) (dctx_99_2 (i := jk) (dctx_99_1 (i := 0) cS w1) w2) w3)
  have F := scope_107.facts c hb
  have h27 : scope_107.w_27_0 c = 0 := by
    have h0 := F.c0.h27_0
    have h1 := F.c0.h27_0_1
    omega
  have h28 := hash_family_at F.c0.h28_0 (0 : Fin 1) (by simpa using h27.symm)
  have h34 := hash_family_at F.c1.h34_0 (0 : Fin 1) (by simpa using h27.symm)
  have h41 := hash_family_at F.c1.h41_0 (0 : Fin 1) (by simpa using h27.symm)
  have h46 : scope_107.w_46_0 c = rootKey model
      (sequential_generatedRoot_79.w_345_0 cS) tagLabel [.bytes wMember, .integer 1] 0 0 1 := by
    rw [(F.c1.h46_0).2.2]
    simp only [c, dctx_99_3_w_8_0, dctx_99_2_w_15_0, dctx_99_1_w_4_0, dctx_99_3_w_9_0, dctx_99_2_w_16_0, dctx_99_1_w_5_0, scope_107.w_14_0, scope_107.w_12_0, dctx_99_3_w_10_0, scope_306.w_9_0, scope_306.w_7_0, scope_306.w_5_0, dctx_99_2_w_3_0, parallel_sequential_generatedRoot_79_707.w_3_0, scope_306.w_4_0, scope_306.w_6_0, scope_306.w_8_0, scope_107.w_11_0, scope_107.w_13_0, dctx_99_3_w_25_0, dctx_99_2_w_18_0, dctx_99_1_w_7_0, dctx_99_3_w_29_0, dctx_99_2_w_19_0, dctx_99_1_w_8_0, dctx_99_3_w_33_0, dctx_99_2_w_20_0, dctx_99_1_w_9_0, dctx_99_3_w_35_0, dctx_99_2_w_21_0, dctx_99_1_w_10_0, dctx_99_3_w_40_0, dctx_99_2_w_22_0, dctx_99_1_w_11_0, dctx_99_3_w_45_0, dctx_99_2_w_23_0, dctx_99_1_w_12_0]
    rw [hseed]
    rfl
  have h50 : scope_107.w_50_0 c = rootKey model
      (sequential_generatedRoot_79.w_345_0 cS) tagLabel [.bytes wMember, .integer 1] 0 1 1 := by
    rw [(F.c1.h50_0).2.2]
    simp only [c, dctx_99_3_w_8_0, dctx_99_2_w_15_0, dctx_99_1_w_4_0, dctx_99_3_w_9_0, dctx_99_2_w_16_0, dctx_99_1_w_5_0, scope_107.w_14_0, scope_107.w_12_0, dctx_99_3_w_10_0, scope_306.w_9_0, scope_306.w_7_0, scope_306.w_5_0, dctx_99_2_w_3_0, parallel_sequential_generatedRoot_79_707.w_3_0, scope_306.w_4_0, scope_306.w_6_0, scope_306.w_8_0, scope_107.w_11_0, scope_107.w_13_0, dctx_99_3_w_25_0, dctx_99_2_w_18_0, dctx_99_1_w_7_0, dctx_99_3_w_29_0, dctx_99_2_w_19_0, dctx_99_1_w_8_0, dctx_99_3_w_33_0, dctx_99_2_w_20_0, dctx_99_1_w_9_0, dctx_99_3_w_35_0, dctx_99_2_w_21_0, dctx_99_1_w_10_0, dctx_99_3_w_40_0, dctx_99_2_w_22_0, dctx_99_1_w_11_0, dctx_99_3_w_45_0, dctx_99_2_w_23_0, dctx_99_1_w_12_0]
    rw [hseed]
    rfl
  have h42 : scope_107.w_42_0 c = fun _ _ ↦ reducePoly modulus_0 8 ν := by
    rw [scope_107.w_42_0, h41]
    simp only [c, dctx_99_3_w_8_0, dctx_99_2_w_15_0, dctx_99_1_w_4_0, dctx_99_3_w_9_0, dctx_99_2_w_16_0, dctx_99_1_w_5_0, scope_107.w_14_0, scope_107.w_12_0, dctx_99_3_w_10_0, scope_306.w_9_0, scope_306.w_7_0, scope_306.w_5_0, dctx_99_2_w_3_0, parallel_sequential_generatedRoot_79_707.w_3_0, scope_306.w_4_0, scope_306.w_6_0, scope_306.w_8_0, scope_107.w_11_0, scope_107.w_13_0, dctx_99_3_w_25_0, dctx_99_2_w_18_0, dctx_99_1_w_7_0, dctx_99_3_w_29_0, dctx_99_2_w_19_0, dctx_99_1_w_8_0, dctx_99_3_w_33_0, dctx_99_2_w_20_0, dctx_99_1_w_9_0, dctx_99_3_w_35_0, dctx_99_2_w_21_0, dctx_99_1_w_10_0, dctx_99_3_w_40_0, dctx_99_2_w_22_0, dctx_99_1_w_11_0, dctx_99_3_w_45_0, dctx_99_2_w_23_0, dctx_99_1_w_12_0]
    rw [HP]
    have h := scaled_nat_message (q := modulus_0) 256 219089036031829445592811799854487743320524387605977847215365204910691587089 31 (by decide) ν
    funext r k
    simpa only [matrixScale, smul_eq_mul, mul_comm] using h
  have h31 := decompose_columns_eq hL hexact hm F.c0.h31_0
  have h37 := decompose_columns_eq hL hexact hm F.c1.h37_0
  have h48 := decompose_columns_eq hL hexact hm F.c1.h48_0
  have h52 := decompose_columns_eq hL hexact hm F.c1.h52_0
  have scale_matrix (X : ExactMatrix modulus_0 8 1 25) :
      matrixScale 219089036031829445592811799854487743320524387605977847215365204910691587089 X = (219089036031829445592811799854487743320524387605977847215365204910691587089 : ExactPoly modulus_0 8) • X := by
    funext r k
    simp [matrixScale, smul_eq_mul]
  have hi : scope_107.w_14_0 c = Int.ofNat jk := by
    simp only [c, dctx_99_3_w_8_0, dctx_99_2_w_15_0, dctx_99_1_w_4_0, dctx_99_3_w_9_0, dctx_99_2_w_16_0, dctx_99_1_w_5_0, scope_107.w_14_0, scope_107.w_12_0, dctx_99_3_w_10_0, scope_306.w_9_0, scope_306.w_7_0, scope_306.w_5_0, dctx_99_2_w_3_0, parallel_sequential_generatedRoot_79_707.w_3_0, scope_306.w_4_0, scope_306.w_6_0, scope_306.w_8_0, scope_107.w_11_0, scope_107.w_13_0, dctx_99_3_w_25_0, dctx_99_2_w_18_0, dctx_99_1_w_7_0, dctx_99_3_w_29_0, dctx_99_2_w_19_0, dctx_99_1_w_8_0, dctx_99_3_w_33_0, dctx_99_2_w_20_0, dctx_99_1_w_9_0, dctx_99_3_w_35_0, dctx_99_2_w_21_0, dctx_99_1_w_10_0, dctx_99_3_w_40_0, dctx_99_2_w_22_0, dctx_99_1_w_11_0, dctx_99_3_w_45_0, dctx_99_2_w_23_0, dctx_99_1_w_12_0, Int.ofNat_eq_natCast]
    omega
  have hs := F.c1.h57_0
  rw [hi] at hs
  have hsel := select_two (b := Int.ofNat jk)
    (by simp only [Int.ofNat_eq_natCast]; omega)
    (by simp only [Int.ofNat_eq_natCast]; omega) hs
  change scope_107.w_57_0 c = _
  rw [hsel]
  interval_cases jk <;>
    (norm_num [Matrix.cons_val_zero, Matrix.cons_val_one]
     simp only [scope_107.w_44_0, scope_107.w_56_0, scope_107.w_39_0, scope_107.w_54_0,
       scope_107.w_32_0, scope_107.w_38_0, scope_107.w_49_0, scope_107.w_53_0,
       scope_107.w_43_0, scope_107.w_55_0, h42, h28, h34, h31, h37, h48, h52,
       scope_107.w_30_0, scope_107.w_36_0, scope_107.w_47_0, scope_107.w_51_0, h46, h50,
       scale_matrix, labelSourceRows, labelSourceRight, c, dctx_99_3_w_8_0, dctx_99_2_w_15_0, dctx_99_1_w_4_0, dctx_99_3_w_9_0, dctx_99_2_w_16_0, dctx_99_1_w_5_0, scope_107.w_14_0, scope_107.w_12_0, dctx_99_3_w_10_0, scope_306.w_9_0, scope_306.w_7_0, scope_306.w_5_0, dctx_99_2_w_3_0, parallel_sequential_generatedRoot_79_707.w_3_0, scope_306.w_4_0, scope_306.w_6_0, scope_306.w_8_0, scope_107.w_11_0, scope_107.w_13_0, dctx_99_3_w_25_0, dctx_99_2_w_18_0, dctx_99_1_w_7_0, dctx_99_3_w_29_0, dctx_99_2_w_19_0, dctx_99_1_w_8_0, dctx_99_3_w_33_0, dctx_99_2_w_20_0, dctx_99_1_w_9_0, dctx_99_3_w_35_0, dctx_99_2_w_21_0, dctx_99_1_w_10_0, dctx_99_3_w_40_0, dctx_99_2_w_22_0, dctx_99_1_w_11_0, dctx_99_3_w_45_0, dctx_99_2_w_23_0, dctx_99_1_w_12_0,
       MxxExponentLut.pairMul, topRows_stackDigits, bottomRows_stackDigits,
       Matrix.cons_val_zero, Matrix.cons_val_one, matrixAdd, matrixMul]
     funext r k
     rw [Subsingleton.elim r 0]
     simp [matrixMulScalarLeft, matrixMulScalarRight, Matrix.add_apply, Matrix.mul_apply, mul_comm])
end Stage_evaluate
