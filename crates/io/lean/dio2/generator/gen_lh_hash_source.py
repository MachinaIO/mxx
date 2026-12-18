#!/usr/bin/env python3
"""Prove inverse-256 multiplication for the actual label decoder source, scope 107.

Use whole-row decomposition Facts and retain both actual source rows. The new
key is stated canonically until transport to the matching obfuscation lane.
The modular inverse scales right keys and the clear payload, never an error.
Usage: gen_lh_hash_source.py
"""
from lh_nest import P
inv=219089036031829445592811799854487743320524387605977847215365204910691587089
text=f'''import LHMatrixDigits
import LHScaledPublic
import Stage_evaluate_Facts

/-! Generated actual inverse-256 label decoder source multiplication. -/
set_option autoImplicit false
set_option maxHeartbeats 4000000
namespace Stage_evaluate
open Mxx.Primitives MxxRuntime MxxExponentLut LHProof

/-- The actual right keys combine the sampler's second column and the public-one column. -/
noncomputable def hashSourceRight {{backend : BackendContext}} {{model : HashModel}}
    {{params : Params}} {{step member component column : Nat}}
    (c : scope_107.Ctx backend model params step member component column) :
    Fin 2 → Fin 2 → ExactMatrix modulus_0 8 1 25 :=
  ![![scope_107.w_29_0 c, scope_107.w_46_0 c],
    ![scope_107.w_35_0 c, scope_107.w_50_0 c]]

/-- Canonical keys for the normalized actual source multiplication. -/
noncomputable def hashSourceKey {{backend : BackendContext}} {{model : HashModel}}
    {{params : Params}} {{step member component column : Nat}}
    (c : scope_107.Ctx backend model params step member component column)
    (L : RegularLayout modulus_0) (hm : 1 * L.digitCount = 25)
    (Aa : Fin 2 → Fin 2 → ExactMatrix modulus_0 8 1 25) :
    Fin 2 → Fin 2 → ExactMatrix modulus_0 8 1 25 :=
  fun k j ↦ MxxExponentLut.pairMul (Aa k) (stackDigits (decOf L hm)
    (({inv} : ExactPoly modulus_0 8) • hashSourceRight c 0 j)
    (({inv} : ExactPoly modulus_0 8) • hashSourceRight c 1 j))

/-- The actual normalized rows retain the left digit-action error and the unscaled right error. -/
theorem hash_source107 {{backend : BackendContext}} {{model : HashModel}} {{params : Params}}
    {{step member component column : Nat}}
    (c : scope_107.Ctx backend model params step member component column) {{out : _}}
    (hb : scope_107.body backend model params step member component column c.inputs out c.witness)
    {{L : RegularLayout modulus_0}} (hL : backend.regularLayout modulus_0 8 = some L)
    (hexact : L.droppedModuli = 0) (hm : 1 * L.digitCount = 25)
    {{G : ExactMatrix modulus_0 8 1 25}} (hG : gadgetMatrixRuns backend 4096 25 G)
    {{sm ν : ErrorPoly 8}} {{K Ba Bs : Nat}} (hν : SmulGain ν K)
    {{Aa : Fin 2 → Fin 2 → ExactMatrix modulus_0 8 1 25}}
    (HA : Rel sm Aa (fun j ↦ reducePoly modulus_0 8 ((256 * ν) * unitPair sm j) • G)
      ![scope_107.w_28_0 c, scope_107.w_34_0 c] Ba)
    {{ts : Fin 2 → ExactMatrix modulus_0 8 1 25}}
    (HS : Rel sm (hashSourceRight c) ts ![scope_107.w_8_0 c, scope_107.w_9_0 c] Bs)
    (HP : scope_107.w_41_0 c = fun _ _ ↦ reducePoly modulus_0 8 (256 * ν)) :
    Rel sm (hashSourceKey c L hm Aa) (fun j ↦ reducePoly modulus_0 8 ν • ts j)
      ![scope_107.w_44_0 c, scope_107.w_56_0 c]
      ((25+25)*8*Ba*(L.base/2)+K*Bs) := by
  have F := scope_107.facts c hb
  have hscale := scaled_nat_message (q := modulus_0) 256 {inv} 31 (by decide) ν
  have hp : scope_107.w_42_0 c = fun _ _ ↦ reducePoly modulus_0 8 ν := by
    rw [scope_107.w_42_0, HP]
    funext r k
    simpa only [matrixScale, smul_eq_mul, mul_comm] using hscale
  apply mul_public_scaled_cols (by norm_num : 0 < 8) (by decide : 1 < modulus_0)
    L hL hexact hm hG hscale hν HA HS hp (fun _ _ ↦ rfl)
  intro j
  have h31 := decompose_columns_eq hL hexact hm F.c0.h31_0
  have h37 := decompose_columns_eq hL hexact hm F.c1.h37_0
  have h48 := decompose_columns_eq hL hexact hm F.c1.h48_0
  have h52 := decompose_columns_eq hL hexact hm F.c1.h52_0
  have scale_matrix (X : ExactMatrix modulus_0 8 1 25) :
      matrixScale {inv} X = ({inv} : ExactPoly modulus_0 8) • X := by
    funext r k
    simp [matrixScale, smul_eq_mul]
  fin_cases j <;> simp only [Matrix.cons_val_zero, Matrix.cons_val_one,
    scope_107.w_44_0, scope_107.w_56_0, scope_107.w_39_0, scope_107.w_54_0,
    scope_107.w_32_0, scope_107.w_38_0, scope_107.w_49_0, scope_107.w_53_0,
    scope_107.w_43_0, scope_107.w_55_0, h31, h37, h48, h52,
    scope_107.w_30_0, scope_107.w_36_0, scope_107.w_47_0, scope_107.w_51_0,
    hashSourceRight, MxxExponentLut.pairMul, topRows_stackDigits, bottomRows_stackDigits,
    matrixAdd, matrixMul, scale_matrix]
  all_goals
    funext r k
    rw [Subsingleton.elim r 0]
    norm_num [matrixScale, matrixMulScalarLeft, matrixMulScalarRight, Matrix.mul_apply,
      Matrix.add_apply, Matrix.smul_apply, smul_eq_mul, mul_comm]
end Stage_evaluate
'''
(P/'proof/LHHashSource.lean').write_text(text)
print('Generated actual normalized source 107')
