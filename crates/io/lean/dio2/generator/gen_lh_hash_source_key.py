#!/usr/bin/env python3
"""Canonicalize actual inverse-256 source keys of decoder obfuscation lane 187.

Extract the actual whole-row decompositions and two selectors. Keep the actual
raw hash reads and sampler/public-one right keys explicit for run-level transport.
Usage: gen_lh_hash_source_key.py
"""
from lh_nest import P
sc='parallel_parallel_generatedRoot_100_187'
inv=219089036031829445592811799854487743320524387605977847215365204910691587089
text='''import LHMatrixDigits
import Stage_obfuscate_Facts

/-! Generated normalized label decoder source keys. -/
set_option autoImplicit false
set_option maxHeartbeats 4000000
namespace Stage_obfuscate
open Mxx.Primitives MxxRuntime MxxExponentLut LHProof
'''
for name,ws in [('hashSourceRaw187',[44,49,271,274]),('hashSourceRight187',[4,6,50,58])]:
 mat='![!['+', '.join(sc+f'.w_{w}_0 c' for w in ws[:2])+'], !['+', '.join(sc+f'.w_{w}_0 c' for w in ws[2:])+']]'
 text+=f'''/-- Actual {name} source key entries. -/
noncomputable def {name} {{backend : BackendContext}} {{model : HashModel}} {{params : Params}}
    {{x lane : Nat}} (c : {sc}.Ctx backend model params x lane) :
    Fin 2 → Fin 2 → ExactMatrix modulus_0 8 1 25 := {mat}

'''
text+=f'''/-- The actual decoder source selection is its normalized raw-hash column action. -/
theorem hash_source_key187 {{backend : BackendContext}} {{model : HashModel}} {{params : Params}}
    {{x lane : Nat}} (c : {sc}.Ctx backend model params x lane) {{out : _}}
    (hb : {sc}.body backend model params x lane c.inputs out c.witness)
    {{L : RegularLayout modulus_0}} (hL : backend.regularLayout modulus_0 8 = some L)
    (hexact : L.droppedModuli = 0) (hm : 1 * L.digitCount = 25)
    (b : Fin 2) (hi : {sc}.w_18_0 c = Int.ofNat b) :
    ![{sc}.w_63_0 c, {sc}.w_280_0 c] =
      fun k ↦ MxxExponentLut.pairMul (hashSourceRaw187 c k)
        (stackDigits (decOf L hm)
          (({inv} : ExactPoly modulus_0 8) • hashSourceRight187 c 0 b)
          (({inv} : ExactPoly modulus_0 8) • hashSourceRight187 c 1 b)) := by
  have F := {sc}.facts c hb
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
      matrixScale {inv} X = ({inv} : ExactPoly modulus_0 8) • X := by
    funext r k
    simp [matrixScale, smul_eq_mul]
  funext k
  fin_cases k <;> fin_cases b <;>
    (norm_num [Matrix.cons_val_zero, Matrix.cons_val_one] at s0 s1 ⊢
     rw [s0, s1]
     simp only [{sc}.w_54_0, {sc}.w_62_0,
       {sc}.w_276_0, {sc}.w_279_0,
       {sc}.w_47_0, {sc}.w_53_0, {sc}.w_57_0, {sc}.w_61_0,
       {sc}.w_272_0, {sc}.w_275_0, {sc}.w_277_0, {sc}.w_278_0,
       h46, h52, h56, h60,
       {sc}.w_45_0, {sc}.w_51_0, {sc}.w_55_0, {sc}.w_59_0,
       hashSourceRaw187, hashSourceRight187, Matrix.cons_val_zero, Matrix.cons_val_one,
       MxxExponentLut.pairMul, topRows_stackDigits, bottomRows_stackDigits,
       matrixMul, matrixAdd, scale_matrix])
end Stage_obfuscate
'''
# Only the selected row entry appears in each branch.
text=text.replace('rw [s0, s1]','simp only [s0, s1]')
(P/'proof/LHHashSourceKey.lean').write_text(text)
print('Generated actual normalized obfuscation source key')
