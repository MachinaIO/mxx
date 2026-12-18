import LHSmudgeLast
import Stage_evaluate_Facts

/-! The smudge outputs of the refresh decoders (`smudge_out` of the last step, per decoder scope). -/

set_option autoImplicit false
set_option maxHeartbeats 4000000

namespace Stage_evaluate

open Mxx.Primitives MxxRuntime MxxExponentLut LHProof Mxx.ExponentLut.Refresh
open scoped BigOperators

/-- **The decoder smudge's output.** An encoding of the smudge `σ = Σ_m δ_m X^m` in the member
loop's outputs gives the decoder's smudge term and its distance to the public constant. -/
theorem smudgeout_97 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 i_2 i_3 i_4 : Nat}
    (ctx : scope_97.Ctx backend hashModel params i_0 i_1 i_2 i_3 i_4) {outputs : ExactMatrix modulus_0 8 1 1}
    (hbody : scope_97.body backend hashModel params i_0 i_1 i_2 i_3 i_4 ctx.inputs outputs ctx.witness)
    {L : MxxRuntime.RegularLayout modulus_0} (hL : backend.regularLayout modulus_0 8 = some L)
    (hexact : L.droppedModuli = 0) (hm : 1 * L.digitCount = 25)
    {G : ExactMatrix modulus_0 8 1 25} (hG : gadgetMatrixRuns backend 4096 25 G)
    {sm tp : ErrorPoly 8} (δ : Fin 8 → Int) (hodd : ∀ m, Odd (δ m)) (hδ : ∀ m, |δ m| ≤ 7) {Bs : Nat}
    (hrel : Rel sm ![![scope_97.w_544_0 ctx, scope_97.w_544_1 ctx],
        ![scope_97.w_544_2 ctx, scope_97.w_544_3 ctx]]
      (fun j ↦ reducePoly modulus_0 8 (smudgePoly δ * unitPair tp j) • G)
      ![scope_97.w_544_4 ctx, scope_97.w_544_5 ctx] Bs) :
    ∃ (T : ExactMatrix modulus_0 8 1 1) (es : ErrorMatrix 8 1 1) (M : ErrorMatrix 8 1 1),
      scope_97.w_550_0 ctx = maskPart (reducePoly modulus_0 8 sm)
        (fun a ↦ ![![scope_97.w_544_0 ctx, scope_97.w_544_1 ctx],
          ![scope_97.w_544_2 ctx, scope_97.w_544_3 ctx]] a 1 * scope_97.w_549_0 ctx) -
        T + reduceMatrix modulus_0 8 1 1 es ∧ CoeffBound es (25 * 8 * Bs * (L.base / 2)) ∧
      T - scope_97.w_553_0 ctx = reduceMatrix modulus_0 8 1 1 M ∧ CoeffBound M 4 := by
  have F := scope_97.facts ctx hbody
  obtain ⟨e, he, hx⟩ := output_action (by norm_num) (by norm_num [modulus_0]) L hL hexact hm hG hrel
    F.c35.h547_0 F.c36.h548_0 F.c36.h549_0
  refine ⟨reducePoly modulus_0 8 (smudgePoly δ) • scope_97.w_546_0 ctx, e,
    fun _ _ ↦ ∑ m : Fin 8, (((δ m - 1) / 2 : Int) : ErrorPoly 8) * Xe m, ?_, he, ?_, ?_⟩
  · rw [scope_97.w_550_0]
    exact hx
  · funext r c
    simp only [Matrix.sub_apply, Matrix.smul_apply, scope_97.w_546_0, scope_97.w_545_0,
      scope_97.w_553_0, matrixScale, liftInteger, allCoefficients, polynomialOfCoefficients,
      reduceMatrix, smudgePoly, map_sum, map_mul, reducePoly_Xe, map_intCast, smul_eq_mul]
    simp only [show Int.toNat 0 = 0 from rfl, pow_zero, Int.cast_one, Nat.cast_one, mul_one]
    rw [Finset.sum_mul, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl (fun m _ ↦ ?_)
    obtain ⟨k, hk⟩ := hodd m
    rw [hk, show (2 * k + 1 - 1) / 2 = k by omega]
    have h2 := two_half
    simp only [X] at h2 ⊢
    push_cast
    linear_combination ((k : ExactPoly modulus_0 8) *
      AdjoinRoot.root (negacyclicModulus 8 (ZMod modulus_0)) ^ (m : Nat)) * h2
  · intro r c i
    rw [Negacyclic.coeff_sum]
    have hterm : ∀ m : Fin 8, Negacyclic.coeff ((((δ m - 1) / 2 : Int) : ErrorPoly 8) * Xe m) i =
        if i.val = m.val then (δ m - 1) / 2 else 0 := by
      intro m
      rw [show ((((δ m - 1) / 2 : Int) : ErrorPoly 8)) =
        algebraMap ℤ (ErrorPoly 8) ((δ m - 1) / 2) from (eq_intCast _ _).symm,
        Negacyclic.coeff_smul, Xe, coeff_root_pow_lt (by norm_num) m.isLt]
      split_ifs <;> simp
    rw [Finset.sum_congr rfl (fun m _ ↦ hterm m)]
    simp only [Fin.val_inj, Finset.sum_ite_eq, Finset.mem_univ, if_true]
    have h2 := abs_le.mp (hδ i)
    omega

/-- **The decoder smudge's output.** An encoding of the smudge `σ = Σ_m δ_m X^m` in the member
loop's outputs gives the decoder's smudge term and its distance to the public constant. -/
theorem smudgeout_98 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 i_2 i_3 i_4 : Nat}
    (ctx : scope_98.Ctx backend hashModel params i_0 i_1 i_2 i_3 i_4) {outputs : ExactMatrix modulus_0 8 1 1}
    (hbody : scope_98.body backend hashModel params i_0 i_1 i_2 i_3 i_4 ctx.inputs outputs ctx.witness)
    {L : MxxRuntime.RegularLayout modulus_0} (hL : backend.regularLayout modulus_0 8 = some L)
    (hexact : L.droppedModuli = 0) (hm : 1 * L.digitCount = 25)
    {G : ExactMatrix modulus_0 8 1 25} (hG : gadgetMatrixRuns backend 4096 25 G)
    {sm tp : ErrorPoly 8} (δ : Fin 8 → Int) (hodd : ∀ m, Odd (δ m)) (hδ : ∀ m, |δ m| ≤ 7) {Bs : Nat}
    (hrel : Rel sm ![![scope_98.w_544_0 ctx, scope_98.w_544_1 ctx],
        ![scope_98.w_544_2 ctx, scope_98.w_544_3 ctx]]
      (fun j ↦ reducePoly modulus_0 8 (smudgePoly δ * unitPair tp j) • G)
      ![scope_98.w_544_4 ctx, scope_98.w_544_5 ctx] Bs) :
    ∃ (T : ExactMatrix modulus_0 8 1 1) (es : ErrorMatrix 8 1 1) (M : ErrorMatrix 8 1 1),
      scope_98.w_550_0 ctx = maskPart (reducePoly modulus_0 8 sm)
        (fun a ↦ ![![scope_98.w_544_0 ctx, scope_98.w_544_1 ctx],
          ![scope_98.w_544_2 ctx, scope_98.w_544_3 ctx]] a 1 * scope_98.w_549_0 ctx) -
        T + reduceMatrix modulus_0 8 1 1 es ∧ CoeffBound es (25 * 8 * Bs * (L.base / 2)) ∧
      T - scope_98.w_553_0 ctx = reduceMatrix modulus_0 8 1 1 M ∧ CoeffBound M 4 := by
  have F := scope_98.facts ctx hbody
  obtain ⟨e, he, hx⟩ := output_action (by norm_num) (by norm_num [modulus_0]) L hL hexact hm hG hrel
    F.c36.h547_0 F.c36.h548_0 F.c36.h549_0
  refine ⟨reducePoly modulus_0 8 (smudgePoly δ) • scope_98.w_546_0 ctx, e,
    fun _ _ ↦ ∑ m : Fin 8, (((δ m - 1) / 2 : Int) : ErrorPoly 8) * Xe m, ?_, he, ?_, ?_⟩
  · rw [scope_98.w_550_0]
    exact hx
  · funext r c
    simp only [Matrix.sub_apply, Matrix.smul_apply, scope_98.w_546_0, scope_98.w_545_0,
      scope_98.w_553_0, matrixScale, liftInteger, allCoefficients, polynomialOfCoefficients,
      reduceMatrix, smudgePoly, map_sum, map_mul, reducePoly_Xe, map_intCast, smul_eq_mul]
    simp only [show Int.toNat 0 = 0 from rfl, pow_zero, Int.cast_one, Nat.cast_one, mul_one]
    rw [Finset.sum_mul, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl (fun m _ ↦ ?_)
    obtain ⟨k, hk⟩ := hodd m
    rw [hk, show (2 * k + 1 - 1) / 2 = k by omega]
    have h2 := two_half
    simp only [X] at h2 ⊢
    push_cast
    linear_combination ((k : ExactPoly modulus_0 8) *
      AdjoinRoot.root (negacyclicModulus 8 (ZMod modulus_0)) ^ (m : Nat)) * h2
  · intro r c i
    rw [Negacyclic.coeff_sum]
    have hterm : ∀ m : Fin 8, Negacyclic.coeff ((((δ m - 1) / 2 : Int) : ErrorPoly 8) * Xe m) i =
        if i.val = m.val then (δ m - 1) / 2 else 0 := by
      intro m
      rw [show ((((δ m - 1) / 2 : Int) : ErrorPoly 8)) =
        algebraMap ℤ (ErrorPoly 8) ((δ m - 1) / 2) from (eq_intCast _ _).symm,
        Negacyclic.coeff_smul, Xe, coeff_root_pow_lt (by norm_num) m.isLt]
      split_ifs <;> simp
    rw [Finset.sum_congr rfl (fun m _ ↦ hterm m)]
    simp only [Fin.val_inj, Finset.sum_ite_eq, Finset.mem_univ, if_true]
    have h2 := abs_le.mp (hδ i)
    omega

/-- **The decoder smudge's output.** An encoding of the smudge `σ = Σ_m δ_m X^m` in the member
loop's outputs gives the decoder's smudge term and its distance to the public constant. -/
theorem smudgeout_99 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 i_2 i_3 i_4 : Nat}
    (ctx : scope_99.Ctx backend hashModel params i_0 i_1 i_2 i_3 i_4) {outputs : ExactMatrix modulus_0 8 1 1}
    (hbody : scope_99.body backend hashModel params i_0 i_1 i_2 i_3 i_4 ctx.inputs outputs ctx.witness)
    {L : MxxRuntime.RegularLayout modulus_0} (hL : backend.regularLayout modulus_0 8 = some L)
    (hexact : L.droppedModuli = 0) (hm : 1 * L.digitCount = 25)
    {G : ExactMatrix modulus_0 8 1 25} (hG : gadgetMatrixRuns backend 4096 25 G)
    {sm tp : ErrorPoly 8} (δ : Fin 8 → Int) (hodd : ∀ m, Odd (δ m)) (hδ : ∀ m, |δ m| ≤ 7) {Bs : Nat}
    (hrel : Rel sm ![![scope_99.w_544_0 ctx, scope_99.w_544_1 ctx],
        ![scope_99.w_544_2 ctx, scope_99.w_544_3 ctx]]
      (fun j ↦ reducePoly modulus_0 8 (smudgePoly δ * unitPair tp j) • G)
      ![scope_99.w_544_4 ctx, scope_99.w_544_5 ctx] Bs) :
    ∃ (T : ExactMatrix modulus_0 8 1 1) (es : ErrorMatrix 8 1 1) (M : ErrorMatrix 8 1 1),
      scope_99.w_550_0 ctx = maskPart (reducePoly modulus_0 8 sm)
        (fun a ↦ ![![scope_99.w_544_0 ctx, scope_99.w_544_1 ctx],
          ![scope_99.w_544_2 ctx, scope_99.w_544_3 ctx]] a 1 * scope_99.w_549_0 ctx) -
        T + reduceMatrix modulus_0 8 1 1 es ∧ CoeffBound es (25 * 8 * Bs * (L.base / 2)) ∧
      T - scope_99.w_553_0 ctx = reduceMatrix modulus_0 8 1 1 M ∧ CoeffBound M 4 := by
  have F := scope_99.facts ctx hbody
  obtain ⟨e, he, hx⟩ := output_action (by norm_num) (by norm_num [modulus_0]) L hL hexact hm hG hrel
    F.c36.h547_0 F.c36.h548_0 F.c36.h549_0
  refine ⟨reducePoly modulus_0 8 (smudgePoly δ) • scope_99.w_546_0 ctx, e,
    fun _ _ ↦ ∑ m : Fin 8, (((δ m - 1) / 2 : Int) : ErrorPoly 8) * Xe m, ?_, he, ?_, ?_⟩
  · rw [scope_99.w_550_0]
    exact hx
  · funext r c
    simp only [Matrix.sub_apply, Matrix.smul_apply, scope_99.w_546_0, scope_99.w_545_0,
      scope_99.w_553_0, matrixScale, liftInteger, allCoefficients, polynomialOfCoefficients,
      reduceMatrix, smudgePoly, map_sum, map_mul, reducePoly_Xe, map_intCast, smul_eq_mul]
    simp only [show Int.toNat 0 = 0 from rfl, pow_zero, Int.cast_one, Nat.cast_one, mul_one]
    rw [Finset.sum_mul, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl (fun m _ ↦ ?_)
    obtain ⟨k, hk⟩ := hodd m
    rw [hk, show (2 * k + 1 - 1) / 2 = k by omega]
    have h2 := two_half
    simp only [X] at h2 ⊢
    push_cast
    linear_combination ((k : ExactPoly modulus_0 8) *
      AdjoinRoot.root (negacyclicModulus 8 (ZMod modulus_0)) ^ (m : Nat)) * h2
  · intro r c i
    rw [Negacyclic.coeff_sum]
    have hterm : ∀ m : Fin 8, Negacyclic.coeff ((((δ m - 1) / 2 : Int) : ErrorPoly 8) * Xe m) i =
        if i.val = m.val then (δ m - 1) / 2 else 0 := by
      intro m
      rw [show ((((δ m - 1) / 2 : Int) : ErrorPoly 8)) =
        algebraMap ℤ (ErrorPoly 8) ((δ m - 1) / 2) from (eq_intCast _ _).symm,
        Negacyclic.coeff_smul, Xe, coeff_root_pow_lt (by norm_num) m.isLt]
      split_ifs <;> simp
    rw [Finset.sum_congr rfl (fun m _ ↦ hterm m)]
    simp only [Fin.val_inj, Finset.sum_ite_eq, Finset.mem_univ, if_true]
    have h2 := abs_le.mp (hδ i)
    omega

/-- **The decoder smudge's output.** An encoding of the smudge `σ = Σ_m δ_m X^m` in the member
loop's outputs gives the decoder's smudge term and its distance to the public constant. -/
theorem smudgeout_100 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 i_2 i_3 i_4 : Nat}
    (ctx : scope_100.Ctx backend hashModel params i_0 i_1 i_2 i_3 i_4) {outputs : ExactMatrix modulus_0 8 1 1}
    (hbody : scope_100.body backend hashModel params i_0 i_1 i_2 i_3 i_4 ctx.inputs outputs ctx.witness)
    {L : MxxRuntime.RegularLayout modulus_0} (hL : backend.regularLayout modulus_0 8 = some L)
    (hexact : L.droppedModuli = 0) (hm : 1 * L.digitCount = 25)
    {G : ExactMatrix modulus_0 8 1 25} (hG : gadgetMatrixRuns backend 4096 25 G)
    {sm tp : ErrorPoly 8} (δ : Fin 8 → Int) (hodd : ∀ m, Odd (δ m)) (hδ : ∀ m, |δ m| ≤ 7) {Bs : Nat}
    (hrel : Rel sm ![![scope_100.w_544_0 ctx, scope_100.w_544_1 ctx],
        ![scope_100.w_544_2 ctx, scope_100.w_544_3 ctx]]
      (fun j ↦ reducePoly modulus_0 8 (smudgePoly δ * unitPair tp j) • G)
      ![scope_100.w_544_4 ctx, scope_100.w_544_5 ctx] Bs) :
    ∃ (T : ExactMatrix modulus_0 8 1 1) (es : ErrorMatrix 8 1 1) (M : ErrorMatrix 8 1 1),
      scope_100.w_550_0 ctx = maskPart (reducePoly modulus_0 8 sm)
        (fun a ↦ ![![scope_100.w_544_0 ctx, scope_100.w_544_1 ctx],
          ![scope_100.w_544_2 ctx, scope_100.w_544_3 ctx]] a 1 * scope_100.w_549_0 ctx) -
        T + reduceMatrix modulus_0 8 1 1 es ∧ CoeffBound es (25 * 8 * Bs * (L.base / 2)) ∧
      T - scope_100.w_553_0 ctx = reduceMatrix modulus_0 8 1 1 M ∧ CoeffBound M 4 := by
  have F := scope_100.facts ctx hbody
  obtain ⟨e, he, hx⟩ := output_action (by norm_num) (by norm_num [modulus_0]) L hL hexact hm hG hrel
    F.c36.h547_0 F.c36.h548_0 F.c36.h549_0
  refine ⟨reducePoly modulus_0 8 (smudgePoly δ) • scope_100.w_546_0 ctx, e,
    fun _ _ ↦ ∑ m : Fin 8, (((δ m - 1) / 2 : Int) : ErrorPoly 8) * Xe m, ?_, he, ?_, ?_⟩
  · rw [scope_100.w_550_0]
    exact hx
  · funext r c
    simp only [Matrix.sub_apply, Matrix.smul_apply, scope_100.w_546_0, scope_100.w_545_0,
      scope_100.w_553_0, matrixScale, liftInteger, allCoefficients, polynomialOfCoefficients,
      reduceMatrix, smudgePoly, map_sum, map_mul, reducePoly_Xe, map_intCast, smul_eq_mul]
    simp only [show Int.toNat 0 = 0 from rfl, pow_zero, Int.cast_one, Nat.cast_one, mul_one]
    rw [Finset.sum_mul, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl (fun m _ ↦ ?_)
    obtain ⟨k, hk⟩ := hodd m
    rw [hk, show (2 * k + 1 - 1) / 2 = k by omega]
    have h2 := two_half
    simp only [X] at h2 ⊢
    push_cast
    linear_combination ((k : ExactPoly modulus_0 8) *
      AdjoinRoot.root (negacyclicModulus 8 (ZMod modulus_0)) ^ (m : Nat)) * h2
  · intro r c i
    rw [Negacyclic.coeff_sum]
    have hterm : ∀ m : Fin 8, Negacyclic.coeff ((((δ m - 1) / 2 : Int) : ErrorPoly 8) * Xe m) i =
        if i.val = m.val then (δ m - 1) / 2 else 0 := by
      intro m
      rw [show ((((δ m - 1) / 2 : Int) : ErrorPoly 8)) =
        algebraMap ℤ (ErrorPoly 8) ((δ m - 1) / 2) from (eq_intCast _ _).symm,
        Negacyclic.coeff_smul, Xe, coeff_root_pow_lt (by norm_num) m.isLt]
      split_ifs <;> simp
    rw [Finset.sum_congr rfl (fun m _ ↦ hterm m)]
    simp only [Fin.val_inj, Finset.sum_ite_eq, Finset.mem_univ, if_true]
    have h2 := abs_le.mp (hδ i)
    omega

/-- **The decoder smudge's output.** An encoding of the smudge `σ = Σ_m δ_m X^m` in the member
loop's outputs gives the decoder's smudge term and its distance to the public constant. -/
theorem smudgeout_103 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 i_2 i_3 i_4 : Nat}
    (ctx : scope_103.Ctx backend hashModel params i_0 i_1 i_2 i_3 i_4) {outputs : ExactMatrix modulus_0 8 1 1}
    (hbody : scope_103.body backend hashModel params i_0 i_1 i_2 i_3 i_4 ctx.inputs outputs ctx.witness)
    {L : MxxRuntime.RegularLayout modulus_0} (hL : backend.regularLayout modulus_0 8 = some L)
    (hexact : L.droppedModuli = 0) (hm : 1 * L.digitCount = 25)
    {G : ExactMatrix modulus_0 8 1 25} (hG : gadgetMatrixRuns backend 4096 25 G)
    {sm tp : ErrorPoly 8} (δ : Fin 8 → Int) (hodd : ∀ m, Odd (δ m)) (hδ : ∀ m, |δ m| ≤ 7) {Bs : Nat}
    (hrel : Rel sm ![![scope_103.w_544_0 ctx, scope_103.w_544_1 ctx],
        ![scope_103.w_544_2 ctx, scope_103.w_544_3 ctx]]
      (fun j ↦ reducePoly modulus_0 8 (smudgePoly δ * unitPair tp j) • G)
      ![scope_103.w_544_4 ctx, scope_103.w_544_5 ctx] Bs) :
    ∃ (T : ExactMatrix modulus_0 8 1 1) (es : ErrorMatrix 8 1 1) (M : ErrorMatrix 8 1 1),
      scope_103.w_550_0 ctx = maskPart (reducePoly modulus_0 8 sm)
        (fun a ↦ ![![scope_103.w_544_0 ctx, scope_103.w_544_1 ctx],
          ![scope_103.w_544_2 ctx, scope_103.w_544_3 ctx]] a 1 * scope_103.w_549_0 ctx) -
        T + reduceMatrix modulus_0 8 1 1 es ∧ CoeffBound es (25 * 8 * Bs * (L.base / 2)) ∧
      T - scope_103.w_553_0 ctx = reduceMatrix modulus_0 8 1 1 M ∧ CoeffBound M 4 := by
  have F := scope_103.facts ctx hbody
  obtain ⟨e, he, hx⟩ := output_action (by norm_num) (by norm_num [modulus_0]) L hL hexact hm hG hrel
    F.c36.h547_0 F.c36.h548_0 F.c36.h549_0
  refine ⟨reducePoly modulus_0 8 (smudgePoly δ) • scope_103.w_546_0 ctx, e,
    fun _ _ ↦ ∑ m : Fin 8, (((δ m - 1) / 2 : Int) : ErrorPoly 8) * Xe m, ?_, he, ?_, ?_⟩
  · rw [scope_103.w_550_0]
    exact hx
  · funext r c
    simp only [Matrix.sub_apply, Matrix.smul_apply, scope_103.w_546_0, scope_103.w_545_0,
      scope_103.w_553_0, matrixScale, liftInteger, allCoefficients, polynomialOfCoefficients,
      reduceMatrix, smudgePoly, map_sum, map_mul, reducePoly_Xe, map_intCast, smul_eq_mul]
    simp only [show Int.toNat 0 = 0 from rfl, pow_zero, Int.cast_one, Nat.cast_one, mul_one]
    rw [Finset.sum_mul, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl (fun m _ ↦ ?_)
    obtain ⟨k, hk⟩ := hodd m
    rw [hk, show (2 * k + 1 - 1) / 2 = k by omega]
    have h2 := two_half
    simp only [X] at h2 ⊢
    push_cast
    linear_combination ((k : ExactPoly modulus_0 8) *
      AdjoinRoot.root (negacyclicModulus 8 (ZMod modulus_0)) ^ (m : Nat)) * h2
  · intro r c i
    rw [Negacyclic.coeff_sum]
    have hterm : ∀ m : Fin 8, Negacyclic.coeff ((((δ m - 1) / 2 : Int) : ErrorPoly 8) * Xe m) i =
        if i.val = m.val then (δ m - 1) / 2 else 0 := by
      intro m
      rw [show ((((δ m - 1) / 2 : Int) : ErrorPoly 8)) =
        algebraMap ℤ (ErrorPoly 8) ((δ m - 1) / 2) from (eq_intCast _ _).symm,
        Negacyclic.coeff_smul, Xe, coeff_root_pow_lt (by norm_num) m.isLt]
      split_ifs <;> simp
    rw [Finset.sum_congr rfl (fun m _ ↦ hterm m)]
    simp only [Fin.val_inj, Finset.sum_ite_eq, Finset.mem_univ, if_true]
    have h2 := abs_le.mp (hδ i)
    omega

/-- **The decoder smudge's output.** An encoding of the smudge `σ = Σ_m δ_m X^m` in the member
loop's outputs gives the decoder's smudge term and its distance to the public constant. -/
theorem smudgeout_104 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 i_2 i_3 i_4 : Nat}
    (ctx : scope_104.Ctx backend hashModel params i_0 i_1 i_2 i_3 i_4) {outputs : ExactMatrix modulus_0 8 1 1}
    (hbody : scope_104.body backend hashModel params i_0 i_1 i_2 i_3 i_4 ctx.inputs outputs ctx.witness)
    {L : MxxRuntime.RegularLayout modulus_0} (hL : backend.regularLayout modulus_0 8 = some L)
    (hexact : L.droppedModuli = 0) (hm : 1 * L.digitCount = 25)
    {G : ExactMatrix modulus_0 8 1 25} (hG : gadgetMatrixRuns backend 4096 25 G)
    {sm tp : ErrorPoly 8} (δ : Fin 8 → Int) (hodd : ∀ m, Odd (δ m)) (hδ : ∀ m, |δ m| ≤ 7) {Bs : Nat}
    (hrel : Rel sm ![![scope_104.w_544_0 ctx, scope_104.w_544_1 ctx],
        ![scope_104.w_544_2 ctx, scope_104.w_544_3 ctx]]
      (fun j ↦ reducePoly modulus_0 8 (smudgePoly δ * unitPair tp j) • G)
      ![scope_104.w_544_4 ctx, scope_104.w_544_5 ctx] Bs) :
    ∃ (T : ExactMatrix modulus_0 8 1 1) (es : ErrorMatrix 8 1 1) (M : ErrorMatrix 8 1 1),
      scope_104.w_550_0 ctx = maskPart (reducePoly modulus_0 8 sm)
        (fun a ↦ ![![scope_104.w_544_0 ctx, scope_104.w_544_1 ctx],
          ![scope_104.w_544_2 ctx, scope_104.w_544_3 ctx]] a 1 * scope_104.w_549_0 ctx) -
        T + reduceMatrix modulus_0 8 1 1 es ∧ CoeffBound es (25 * 8 * Bs * (L.base / 2)) ∧
      T - scope_104.w_553_0 ctx = reduceMatrix modulus_0 8 1 1 M ∧ CoeffBound M 4 := by
  have F := scope_104.facts ctx hbody
  obtain ⟨e, he, hx⟩ := output_action (by norm_num) (by norm_num [modulus_0]) L hL hexact hm hG hrel
    F.c36.h547_0 F.c36.h548_0 F.c36.h549_0
  refine ⟨reducePoly modulus_0 8 (smudgePoly δ) • scope_104.w_546_0 ctx, e,
    fun _ _ ↦ ∑ m : Fin 8, (((δ m - 1) / 2 : Int) : ErrorPoly 8) * Xe m, ?_, he, ?_, ?_⟩
  · rw [scope_104.w_550_0]
    exact hx
  · funext r c
    simp only [Matrix.sub_apply, Matrix.smul_apply, scope_104.w_546_0, scope_104.w_545_0,
      scope_104.w_553_0, matrixScale, liftInteger, allCoefficients, polynomialOfCoefficients,
      reduceMatrix, smudgePoly, map_sum, map_mul, reducePoly_Xe, map_intCast, smul_eq_mul]
    simp only [show Int.toNat 0 = 0 from rfl, pow_zero, Int.cast_one, Nat.cast_one, mul_one]
    rw [Finset.sum_mul, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl (fun m _ ↦ ?_)
    obtain ⟨k, hk⟩ := hodd m
    rw [hk, show (2 * k + 1 - 1) / 2 = k by omega]
    have h2 := two_half
    simp only [X] at h2 ⊢
    push_cast
    linear_combination ((k : ExactPoly modulus_0 8) *
      AdjoinRoot.root (negacyclicModulus 8 (ZMod modulus_0)) ^ (m : Nat)) * h2
  · intro r c i
    rw [Negacyclic.coeff_sum]
    have hterm : ∀ m : Fin 8, Negacyclic.coeff ((((δ m - 1) / 2 : Int) : ErrorPoly 8) * Xe m) i =
        if i.val = m.val then (δ m - 1) / 2 else 0 := by
      intro m
      rw [show ((((δ m - 1) / 2 : Int) : ErrorPoly 8)) =
        algebraMap ℤ (ErrorPoly 8) ((δ m - 1) / 2) from (eq_intCast _ _).symm,
        Negacyclic.coeff_smul, Xe, coeff_root_pow_lt (by norm_num) m.isLt]
      split_ifs <;> simp
    rw [Finset.sum_congr rfl (fun m _ ↦ hterm m)]
    simp only [Fin.val_inj, Finset.sum_ite_eq, Finset.mem_univ, if_true]
    have h2 := abs_le.mp (hδ i)
    omega

/-- **The decoder smudge's output.** An encoding of the smudge `σ = Σ_m δ_m X^m` in the member
loop's outputs gives the decoder's smudge term and its distance to the public constant. -/
theorem smudgeout_353 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 i_2 : Nat}
    (ctx : scope_353.Ctx backend hashModel params i_0 i_1 i_2) {outputs : ExactMatrix modulus_0 8 1 1}
    (hbody : scope_353.body backend hashModel params i_0 i_1 i_2 ctx.inputs outputs ctx.witness)
    {L : MxxRuntime.RegularLayout modulus_0} (hL : backend.regularLayout modulus_0 8 = some L)
    (hexact : L.droppedModuli = 0) (hm : 1 * L.digitCount = 25)
    {G : ExactMatrix modulus_0 8 1 25} (hG : gadgetMatrixRuns backend 4096 25 G)
    {sm tp : ErrorPoly 8} (δ : Fin 8 → Int) (hodd : ∀ m, Odd (δ m)) (hδ : ∀ m, |δ m| ≤ 7) {Bs : Nat}
    (hrel : Rel sm ![![scope_353.w_544_0 ctx, scope_353.w_544_1 ctx],
        ![scope_353.w_544_2 ctx, scope_353.w_544_3 ctx]]
      (fun j ↦ reducePoly modulus_0 8 (smudgePoly δ * unitPair tp j) • G)
      ![scope_353.w_544_4 ctx, scope_353.w_544_5 ctx] Bs) :
    ∃ (T : ExactMatrix modulus_0 8 1 1) (es : ErrorMatrix 8 1 1) (M : ErrorMatrix 8 1 1),
      scope_353.w_550_0 ctx = maskPart (reducePoly modulus_0 8 sm)
        (fun a ↦ ![![scope_353.w_544_0 ctx, scope_353.w_544_1 ctx],
          ![scope_353.w_544_2 ctx, scope_353.w_544_3 ctx]] a 1 * scope_353.w_549_0 ctx) -
        T + reduceMatrix modulus_0 8 1 1 es ∧ CoeffBound es (25 * 8 * Bs * (L.base / 2)) ∧
      T - scope_353.w_553_0 ctx = reduceMatrix modulus_0 8 1 1 M ∧ CoeffBound M 4 := by
  have F := scope_353.facts ctx hbody
  obtain ⟨e, he, hx⟩ := output_action (by norm_num) (by norm_num [modulus_0]) L hL hexact hm hG hrel
    F.c37.h547_0 F.c37.h548_0 F.c37.h549_0
  refine ⟨reducePoly modulus_0 8 (smudgePoly δ) • scope_353.w_546_0 ctx, e,
    fun _ _ ↦ ∑ m : Fin 8, (((δ m - 1) / 2 : Int) : ErrorPoly 8) * Xe m, ?_, he, ?_, ?_⟩
  · rw [scope_353.w_550_0]
    exact hx
  · funext r c
    simp only [Matrix.sub_apply, Matrix.smul_apply, scope_353.w_546_0, scope_353.w_545_0,
      scope_353.w_553_0, matrixScale, liftInteger, allCoefficients, polynomialOfCoefficients,
      reduceMatrix, smudgePoly, map_sum, map_mul, reducePoly_Xe, map_intCast, smul_eq_mul]
    simp only [show Int.toNat 0 = 0 from rfl, pow_zero, Int.cast_one, Nat.cast_one, mul_one]
    rw [Finset.sum_mul, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl (fun m _ ↦ ?_)
    obtain ⟨k, hk⟩ := hodd m
    rw [hk, show (2 * k + 1 - 1) / 2 = k by omega]
    have h2 := two_half
    simp only [X] at h2 ⊢
    push_cast
    linear_combination ((k : ExactPoly modulus_0 8) *
      AdjoinRoot.root (negacyclicModulus 8 (ZMod modulus_0)) ^ (m : Nat)) * h2
  · intro r c i
    rw [Negacyclic.coeff_sum]
    have hterm : ∀ m : Fin 8, Negacyclic.coeff ((((δ m - 1) / 2 : Int) : ErrorPoly 8) * Xe m) i =
        if i.val = m.val then (δ m - 1) / 2 else 0 := by
      intro m
      rw [show ((((δ m - 1) / 2 : Int) : ErrorPoly 8)) =
        algebraMap ℤ (ErrorPoly 8) ((δ m - 1) / 2) from (eq_intCast _ _).symm,
        Negacyclic.coeff_smul, Xe, coeff_root_pow_lt (by norm_num) m.isLt]
      split_ifs <;> simp
    rw [Finset.sum_congr rfl (fun m _ ↦ hterm m)]
    simp only [Fin.val_inj, Finset.sum_ite_eq, Finset.mem_univ, if_true]
    have h2 := abs_le.mp (hδ i)
    omega

end Stage_evaluate
