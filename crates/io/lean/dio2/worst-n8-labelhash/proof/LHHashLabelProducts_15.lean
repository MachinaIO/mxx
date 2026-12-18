import LHHashLabelOperands

/-! Generated actual eleven-factor label parity products. -/
set_option autoImplicit false
set_option maxHeartbeats 4000000
set_option maxRecDepth 200000
namespace Stage_evaluate
open Mxx.Primitives MxxRuntime MxxExponentLut LHProof
/-- Actual parity product 15, with eleven normalized signed factors. -/
theorem hash_label_product_15 {backend : BackendContext} {model : HashModel} {params : Params}
    {step member : Nat} (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step member) {out : _}
    (hb : parallel_sequential_generatedRoot_79_706.body backend model params step member c.inputs out c.witness)
    {sm : ErrorPoly 8} {G : ExactMatrix modulus_0 8 1 25} {B : Nat}
    (μ : Fin 1600 → ErrorPoly 8)
    (hstate : ∀ i, Rel sm
      ![![parallel_sequential_generatedRoot_79_706.w_46_0 c i, parallel_sequential_generatedRoot_79_706.w_95_0 c i],
        ![parallel_sequential_generatedRoot_79_706.w_107_0 c i, parallel_sequential_generatedRoot_79_706.w_109_0 c i]]
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      ![parallel_sequential_generatedRoot_79_706.w_111_0 c i, parallel_sequential_generatedRoot_79_706.w_113_0 c i] B)
    (hclear : ∀ i, parallel_sequential_generatedRoot_79_706.w_4991_0 c i = fun _ _ ↦ reducePoly modulus_0 8 (2 * μ i))
    (hμ : ∀ i, μ i = 1 ∨ μ i = -1)
    {L : RegularLayout modulus_0} (hL : backend.regularLayout modulus_0 8 = some L)
    (hexact : L.droppedModuli = 0) (hm : 1 * L.digitCount = 25)
    (hG : gadgetMatrixRuns backend 4096 25 G)
    {ν : ErrorPoly 8} {I : Nat}
    (hinput : Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5868.sourceKey c)
      (fun j ↦ reducePoly modulus_0 8 (ν * unitPair sm j) • G) (scaled_site_parallel_sequential_generatedRoot_79_706_5868.cs c) I)
    (hpinput : parallel_sequential_generatedRoot_79_706.w_6779_0 c = fun _ _ ↦ reducePoly modulus_0 8 ν) :
    ∃ ρ : ErrorPoly 8, Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5908.key c)
      (fun j ↦ reducePoly modulus_0 8 (ρ * unitPair sm j) • G) (scaled_site_parallel_sequential_generatedRoot_79_706_5908.row c)
      (11 * ((25+25)*8*B*(L.base/2)) + I) ∧
      parallel_sequential_generatedRoot_79_706.w_6804_0 c = fun _ _ ↦ reducePoly modulus_0 8 ρ := by
  let ν0 := ν
  have H0 := hinput
  have P0 := hpinput
  obtain ⟨i1, HA1, PA1⟩ := hash_label_operand_155 c hb μ hstate hclear
  let ν1 : ErrorPoly 8 := μ i1 * ν0
  have H1 : Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5868.key c)
      (fun j ↦ reducePoly modulus_0 8 (ν1 * unitPair sm j) • G) (scaled_site_parallel_sequential_generatedRoot_79_706_5868.row c)
      ((25+25)*8*B*(L.base/2) + 1*I) := (scaled_site_parallel_sequential_generatedRoot_79_706_5868 c hb hL hexact hm hG
    (hash_sign_gain (hμ i1)) HA1 H0 PA1).target_eq (by
      funext j r column
      simp only [ν1, Matrix.smul_apply, smul_eq_mul, map_mul]
      ring)
  have P1 : parallel_sequential_generatedRoot_79_706.w_6794_0 c = fun _ _ ↦ reducePoly modulus_0 8 ν1 := by
    change parallel_sequential_generatedRoot_79_706.w_6794_0 c = _
    simp only [scaled_site_parallel_sequential_generatedRoot_79_706_5868.payload] at PA1
    rw [parallel_sequential_generatedRoot_79_706.w_6794_0, PA1, P0]
    funext r column
    simp only [ν1, ν0, matrixMulScalarLeft, map_mul]
  obtain ⟨i2, HA2, PA2⟩ := hash_label_operand_157 c hb μ hstate hclear
  let ν2 : ErrorPoly 8 := μ i2 * ν1
  have H2 : Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5872.key c)
      (fun j ↦ reducePoly modulus_0 8 (ν2 * unitPair sm j) • G) (scaled_site_parallel_sequential_generatedRoot_79_706_5872.row c)
      ((25+25)*8*B*(L.base/2) + 1*((25+25)*8*B*(L.base/2) + 1*I)) := (scaled_site_parallel_sequential_generatedRoot_79_706_5872 c hb hL hexact hm hG
    (hash_sign_gain (hμ i2)) HA2 H1 PA2).target_eq (by
      funext j r column
      simp only [ν2, Matrix.smul_apply, smul_eq_mul, map_mul]
      ring)
  have P2 : parallel_sequential_generatedRoot_79_706.w_6795_0 c = fun _ _ ↦ reducePoly modulus_0 8 ν2 := by
    change parallel_sequential_generatedRoot_79_706.w_6795_0 c = _
    simp only [scaled_site_parallel_sequential_generatedRoot_79_706_5872.payload] at PA2
    rw [parallel_sequential_generatedRoot_79_706.w_6795_0, PA2, P1]
    funext r column
    simp only [ν2, ν0, matrixMulScalarLeft, map_mul]
  obtain ⟨i3, HA3, PA3⟩ := hash_label_operand_159 c hb μ hstate hclear
  let ν3 : ErrorPoly 8 := μ i3 * ν2
  have H3 : Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5876.key c)
      (fun j ↦ reducePoly modulus_0 8 (ν3 * unitPair sm j) • G) (scaled_site_parallel_sequential_generatedRoot_79_706_5876.row c)
      ((25+25)*8*B*(L.base/2) + 1*((25+25)*8*B*(L.base/2) + 1*((25+25)*8*B*(L.base/2) + 1*I))) := (scaled_site_parallel_sequential_generatedRoot_79_706_5876 c hb hL hexact hm hG
    (hash_sign_gain (hμ i3)) HA3 H2 PA3).target_eq (by
      funext j r column
      simp only [ν3, Matrix.smul_apply, smul_eq_mul, map_mul]
      ring)
  have P3 : parallel_sequential_generatedRoot_79_706.w_6796_0 c = fun _ _ ↦ reducePoly modulus_0 8 ν3 := by
    change parallel_sequential_generatedRoot_79_706.w_6796_0 c = _
    simp only [scaled_site_parallel_sequential_generatedRoot_79_706_5876.payload] at PA3
    rw [parallel_sequential_generatedRoot_79_706.w_6796_0, PA3, P2]
    funext r column
    simp only [ν3, ν0, matrixMulScalarLeft, map_mul]
  obtain ⟨i4, HA4, PA4⟩ := hash_label_operand_161 c hb μ hstate hclear
  let ν4 : ErrorPoly 8 := μ i4 * ν3
  have H4 : Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5880.key c)
      (fun j ↦ reducePoly modulus_0 8 (ν4 * unitPair sm j) • G) (scaled_site_parallel_sequential_generatedRoot_79_706_5880.row c)
      ((25+25)*8*B*(L.base/2) + 1*((25+25)*8*B*(L.base/2) + 1*((25+25)*8*B*(L.base/2) + 1*((25+25)*8*B*(L.base/2) + 1*I)))) := (scaled_site_parallel_sequential_generatedRoot_79_706_5880 c hb hL hexact hm hG
    (hash_sign_gain (hμ i4)) HA4 H3 PA4).target_eq (by
      funext j r column
      simp only [ν4, Matrix.smul_apply, smul_eq_mul, map_mul]
      ring)
  have P4 : parallel_sequential_generatedRoot_79_706.w_6797_0 c = fun _ _ ↦ reducePoly modulus_0 8 ν4 := by
    change parallel_sequential_generatedRoot_79_706.w_6797_0 c = _
    simp only [scaled_site_parallel_sequential_generatedRoot_79_706_5880.payload] at PA4
    rw [parallel_sequential_generatedRoot_79_706.w_6797_0, PA4, P3]
    funext r column
    simp only [ν4, ν0, matrixMulScalarLeft, map_mul]
  obtain ⟨i5, HA5, PA5⟩ := hash_label_operand_163 c hb μ hstate hclear
  let ν5 : ErrorPoly 8 := μ i5 * ν4
  have H5 : Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5884.key c)
      (fun j ↦ reducePoly modulus_0 8 (ν5 * unitPair sm j) • G) (scaled_site_parallel_sequential_generatedRoot_79_706_5884.row c)
      ((25+25)*8*B*(L.base/2) + 1*((25+25)*8*B*(L.base/2) + 1*((25+25)*8*B*(L.base/2) + 1*((25+25)*8*B*(L.base/2) + 1*((25+25)*8*B*(L.base/2) + 1*I))))) := (scaled_site_parallel_sequential_generatedRoot_79_706_5884 c hb hL hexact hm hG
    (hash_sign_gain (hμ i5)) HA5 H4 PA5).target_eq (by
      funext j r column
      simp only [ν5, Matrix.smul_apply, smul_eq_mul, map_mul]
      ring)
  have P5 : parallel_sequential_generatedRoot_79_706.w_6798_0 c = fun _ _ ↦ reducePoly modulus_0 8 ν5 := by
    change parallel_sequential_generatedRoot_79_706.w_6798_0 c = _
    simp only [scaled_site_parallel_sequential_generatedRoot_79_706_5884.payload] at PA5
    rw [parallel_sequential_generatedRoot_79_706.w_6798_0, PA5, P4]
    funext r column
    simp only [ν5, ν0, matrixMulScalarLeft, map_mul]
  obtain ⟨i6, HA6, PA6⟩ := hash_label_operand_165 c hb μ hstate hclear
  let ν6 : ErrorPoly 8 := μ i6 * ν5
  have H6 : Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5888.key c)
      (fun j ↦ reducePoly modulus_0 8 (ν6 * unitPair sm j) • G) (scaled_site_parallel_sequential_generatedRoot_79_706_5888.row c)
      ((25+25)*8*B*(L.base/2) + 1*((25+25)*8*B*(L.base/2) + 1*((25+25)*8*B*(L.base/2) + 1*((25+25)*8*B*(L.base/2) + 1*((25+25)*8*B*(L.base/2) + 1*((25+25)*8*B*(L.base/2) + 1*I)))))) := (scaled_site_parallel_sequential_generatedRoot_79_706_5888 c hb hL hexact hm hG
    (hash_sign_gain (hμ i6)) HA6 H5 PA6).target_eq (by
      funext j r column
      simp only [ν6, Matrix.smul_apply, smul_eq_mul, map_mul]
      ring)
  have P6 : parallel_sequential_generatedRoot_79_706.w_6799_0 c = fun _ _ ↦ reducePoly modulus_0 8 ν6 := by
    change parallel_sequential_generatedRoot_79_706.w_6799_0 c = _
    simp only [scaled_site_parallel_sequential_generatedRoot_79_706_5888.payload] at PA6
    rw [parallel_sequential_generatedRoot_79_706.w_6799_0, PA6, P5]
    funext r column
    simp only [ν6, ν0, matrixMulScalarLeft, map_mul]
  obtain ⟨i7, HA7, PA7⟩ := hash_label_operand_167 c hb μ hstate hclear
  let ν7 : ErrorPoly 8 := μ i7 * ν6
  have H7 : Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5892.key c)
      (fun j ↦ reducePoly modulus_0 8 (ν7 * unitPair sm j) • G) (scaled_site_parallel_sequential_generatedRoot_79_706_5892.row c)
      ((25+25)*8*B*(L.base/2) + 1*((25+25)*8*B*(L.base/2) + 1*((25+25)*8*B*(L.base/2) + 1*((25+25)*8*B*(L.base/2) + 1*((25+25)*8*B*(L.base/2) + 1*((25+25)*8*B*(L.base/2) + 1*((25+25)*8*B*(L.base/2) + 1*I))))))) := (scaled_site_parallel_sequential_generatedRoot_79_706_5892 c hb hL hexact hm hG
    (hash_sign_gain (hμ i7)) HA7 H6 PA7).target_eq (by
      funext j r column
      simp only [ν7, Matrix.smul_apply, smul_eq_mul, map_mul]
      ring)
  have P7 : parallel_sequential_generatedRoot_79_706.w_6800_0 c = fun _ _ ↦ reducePoly modulus_0 8 ν7 := by
    change parallel_sequential_generatedRoot_79_706.w_6800_0 c = _
    simp only [scaled_site_parallel_sequential_generatedRoot_79_706_5892.payload] at PA7
    rw [parallel_sequential_generatedRoot_79_706.w_6800_0, PA7, P6]
    funext r column
    simp only [ν7, ν0, matrixMulScalarLeft, map_mul]
  obtain ⟨i8, HA8, PA8⟩ := hash_label_operand_169 c hb μ hstate hclear
  let ν8 : ErrorPoly 8 := μ i8 * ν7
  have H8 : Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5896.key c)
      (fun j ↦ reducePoly modulus_0 8 (ν8 * unitPair sm j) • G) (scaled_site_parallel_sequential_generatedRoot_79_706_5896.row c)
      ((25+25)*8*B*(L.base/2) + 1*((25+25)*8*B*(L.base/2) + 1*((25+25)*8*B*(L.base/2) + 1*((25+25)*8*B*(L.base/2) + 1*((25+25)*8*B*(L.base/2) + 1*((25+25)*8*B*(L.base/2) + 1*((25+25)*8*B*(L.base/2) + 1*((25+25)*8*B*(L.base/2) + 1*I)))))))) := (scaled_site_parallel_sequential_generatedRoot_79_706_5896 c hb hL hexact hm hG
    (hash_sign_gain (hμ i8)) HA8 H7 PA8).target_eq (by
      funext j r column
      simp only [ν8, Matrix.smul_apply, smul_eq_mul, map_mul]
      ring)
  have P8 : parallel_sequential_generatedRoot_79_706.w_6801_0 c = fun _ _ ↦ reducePoly modulus_0 8 ν8 := by
    change parallel_sequential_generatedRoot_79_706.w_6801_0 c = _
    simp only [scaled_site_parallel_sequential_generatedRoot_79_706_5896.payload] at PA8
    rw [parallel_sequential_generatedRoot_79_706.w_6801_0, PA8, P7]
    funext r column
    simp only [ν8, ν0, matrixMulScalarLeft, map_mul]
  obtain ⟨i9, HA9, PA9⟩ := hash_label_operand_171 c hb μ hstate hclear
  let ν9 : ErrorPoly 8 := μ i9 * ν8
  have H9 : Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5900.key c)
      (fun j ↦ reducePoly modulus_0 8 (ν9 * unitPair sm j) • G) (scaled_site_parallel_sequential_generatedRoot_79_706_5900.row c)
      ((25+25)*8*B*(L.base/2) + 1*((25+25)*8*B*(L.base/2) + 1*((25+25)*8*B*(L.base/2) + 1*((25+25)*8*B*(L.base/2) + 1*((25+25)*8*B*(L.base/2) + 1*((25+25)*8*B*(L.base/2) + 1*((25+25)*8*B*(L.base/2) + 1*((25+25)*8*B*(L.base/2) + 1*((25+25)*8*B*(L.base/2) + 1*I))))))))) := (scaled_site_parallel_sequential_generatedRoot_79_706_5900 c hb hL hexact hm hG
    (hash_sign_gain (hμ i9)) HA9 H8 PA9).target_eq (by
      funext j r column
      simp only [ν9, Matrix.smul_apply, smul_eq_mul, map_mul]
      ring)
  have P9 : parallel_sequential_generatedRoot_79_706.w_6802_0 c = fun _ _ ↦ reducePoly modulus_0 8 ν9 := by
    change parallel_sequential_generatedRoot_79_706.w_6802_0 c = _
    simp only [scaled_site_parallel_sequential_generatedRoot_79_706_5900.payload] at PA9
    rw [parallel_sequential_generatedRoot_79_706.w_6802_0, PA9, P8]
    funext r column
    simp only [ν9, ν0, matrixMulScalarLeft, map_mul]
  obtain ⟨i10, HA10, PA10⟩ := hash_label_operand_173 c hb μ hstate hclear
  let ν10 : ErrorPoly 8 := μ i10 * ν9
  have H10 : Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5904.key c)
      (fun j ↦ reducePoly modulus_0 8 (ν10 * unitPair sm j) • G) (scaled_site_parallel_sequential_generatedRoot_79_706_5904.row c)
      ((25+25)*8*B*(L.base/2) + 1*((25+25)*8*B*(L.base/2) + 1*((25+25)*8*B*(L.base/2) + 1*((25+25)*8*B*(L.base/2) + 1*((25+25)*8*B*(L.base/2) + 1*((25+25)*8*B*(L.base/2) + 1*((25+25)*8*B*(L.base/2) + 1*((25+25)*8*B*(L.base/2) + 1*((25+25)*8*B*(L.base/2) + 1*((25+25)*8*B*(L.base/2) + 1*I)))))))))) := (scaled_site_parallel_sequential_generatedRoot_79_706_5904 c hb hL hexact hm hG
    (hash_sign_gain (hμ i10)) HA10 H9 PA10).target_eq (by
      funext j r column
      simp only [ν10, Matrix.smul_apply, smul_eq_mul, map_mul]
      ring)
  have P10 : parallel_sequential_generatedRoot_79_706.w_6803_0 c = fun _ _ ↦ reducePoly modulus_0 8 ν10 := by
    change parallel_sequential_generatedRoot_79_706.w_6803_0 c = _
    simp only [scaled_site_parallel_sequential_generatedRoot_79_706_5904.payload] at PA10
    rw [parallel_sequential_generatedRoot_79_706.w_6803_0, PA10, P9]
    funext r column
    simp only [ν10, ν0, matrixMulScalarLeft, map_mul]
  obtain ⟨i11, HA11, PA11⟩ := hash_label_operand_175 c hb μ hstate hclear
  let ν11 : ErrorPoly 8 := μ i11 * ν10
  have H11 : Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5908.key c)
      (fun j ↦ reducePoly modulus_0 8 (ν11 * unitPair sm j) • G) (scaled_site_parallel_sequential_generatedRoot_79_706_5908.row c)
      ((25+25)*8*B*(L.base/2) + 1*((25+25)*8*B*(L.base/2) + 1*((25+25)*8*B*(L.base/2) + 1*((25+25)*8*B*(L.base/2) + 1*((25+25)*8*B*(L.base/2) + 1*((25+25)*8*B*(L.base/2) + 1*((25+25)*8*B*(L.base/2) + 1*((25+25)*8*B*(L.base/2) + 1*((25+25)*8*B*(L.base/2) + 1*((25+25)*8*B*(L.base/2) + 1*((25+25)*8*B*(L.base/2) + 1*I))))))))))) := (scaled_site_parallel_sequential_generatedRoot_79_706_5908 c hb hL hexact hm hG
    (hash_sign_gain (hμ i11)) HA11 H10 PA11).target_eq (by
      funext j r column
      simp only [ν11, Matrix.smul_apply, smul_eq_mul, map_mul]
      ring)
  have P11 : parallel_sequential_generatedRoot_79_706.w_6804_0 c = fun _ _ ↦ reducePoly modulus_0 8 ν11 := by
    change parallel_sequential_generatedRoot_79_706.w_6804_0 c = _
    simp only [scaled_site_parallel_sequential_generatedRoot_79_706_5908.payload] at PA11
    rw [parallel_sequential_generatedRoot_79_706.w_6804_0, PA11, P10]
    funext r column
    simp only [ν11, ν0, matrixMulScalarLeft, map_mul]
  refine ⟨ν11, H11.mono ?_, P11⟩
  omega
end Stage_evaluate
