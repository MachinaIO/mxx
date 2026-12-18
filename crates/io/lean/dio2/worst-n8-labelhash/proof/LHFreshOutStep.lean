import LHFreshOut
import LHDecoderStep

/-! The fresh-noise outputs of the refresh decoders. -/

set_option autoImplicit false
set_option maxHeartbeats 4000000

namespace Stage_evaluate

open Mxx.Primitives MxxRuntime MxxExponentLut LHProof Mxx.ExponentLut.Refresh

/-- The fresh-noise output of decoder `scope_97`: `w_326 = s K_f - Q_q E + e_f` for the CBD sum's
fresh error `σ`. -/
theorem freshout_97 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 i_2 i_3 i_4 : Nat}
    (ctx : scope_97.Ctx backend hashModel params i_0 i_1 i_2 i_3 i_4) {outputs : ExactMatrix modulus_0 8 1 1}
    (hbody : scope_97.body backend hashModel params i_0 i_1 i_2 i_3 i_4 ctx.inputs outputs ctx.witness)
    (hp : i_4 < 5)
    {L : MxxRuntime.RegularLayout modulus_0} (hL : backend.regularLayout modulus_0 8 = some L)
    (hexact : L.droppedModuli = 0) {G : ExactMatrix modulus_0 8 1 25} (hG : gadgetMatrixRuns backend 4096 25 G)
    {sm tp σ : ErrorPoly 8} {B : Nat}
    (hrel : Rel sm ![![scope_97.w_317_0 ctx, scope_97.w_317_1 ctx], ![scope_97.w_317_2 ctx, scope_97.w_317_3 ctx]]
      (fun j ↦ reducePoly modulus_0 8 (σ * unitPair tp j) • G) ![scope_97.w_317_4 ctx, scope_97.w_317_5 ctx] B) :
    ∃ e : ErrorMatrix 8 1 1, CoeffBound e (25 * 8 * (25 * 8 * B * 2048) * 2048) ∧
      scope_97.w_326_0 ctx = maskPart (reducePoly modulus_0 8 sm)
        (fun k ↦ ![![scope_97.w_317_0 ctx, scope_97.w_317_1 ctx], ![scope_97.w_317_2 ctx, scope_97.w_317_3 ctx]] k 1 *
          scope_97.w_321_0 ctx * scope_97.w_325_0 ctx) -
        (((stepQq i_4 : Nat) : Int) : ExactPoly modulus_0 8) • reduceMatrix modulus_0 8 1 1 (fun _ _ ↦ σ) +
        reduceMatrix modulus_0 8 1 1 e := by
  have F := scope_97.facts ctx hbody
  obtain ⟨-, -, -, -, -, -, hQqI⟩ := step_consts hp
  have h324 := F.c20.h324_0
  have e323 : scope_97.w_323_0 ctx = (matrixPolynomial [((stepQq i_4 : Nat) : Int)] : ExactMatrix modulus_0 8 1 1) := by
    rw [hQqI]; rfl
  rw [e323] at h324
  have hG' : gadgetMatrixRuns backend 4096 25 (scope_97.w_318_0 ctx) := F.c20.h318_0
  have h319 := F.c20.h319_0
  rw [MxxExponentLut.gadgetMatrixRuns_unique hG' hG] at h319
  exact fresh_out_gen (by norm_num) (by norm_num [modulus_0]) L hL hexact hG hrel h319
    F.c20.h320_0 F.c20.h321_0 h324 F.c20.h325_0

/-- The fresh-noise output of decoder `scope_98`: `w_326 = s K_f - Q_q E + e_f` for the CBD sum's
fresh error `σ`. -/
theorem freshout_98 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 i_2 i_3 i_4 : Nat}
    (ctx : scope_98.Ctx backend hashModel params i_0 i_1 i_2 i_3 i_4) {outputs : ExactMatrix modulus_0 8 1 1}
    (hbody : scope_98.body backend hashModel params i_0 i_1 i_2 i_3 i_4 ctx.inputs outputs ctx.witness)
    (hp : i_4 < 5)
    {L : MxxRuntime.RegularLayout modulus_0} (hL : backend.regularLayout modulus_0 8 = some L)
    (hexact : L.droppedModuli = 0) {G : ExactMatrix modulus_0 8 1 25} (hG : gadgetMatrixRuns backend 4096 25 G)
    {sm tp σ : ErrorPoly 8} {B : Nat}
    (hrel : Rel sm ![![scope_98.w_317_0 ctx, scope_98.w_317_1 ctx], ![scope_98.w_317_2 ctx, scope_98.w_317_3 ctx]]
      (fun j ↦ reducePoly modulus_0 8 (σ * unitPair tp j) • G) ![scope_98.w_317_4 ctx, scope_98.w_317_5 ctx] B) :
    ∃ e : ErrorMatrix 8 1 1, CoeffBound e (25 * 8 * (25 * 8 * B * 2048) * 2048) ∧
      scope_98.w_326_0 ctx = maskPart (reducePoly modulus_0 8 sm)
        (fun k ↦ ![![scope_98.w_317_0 ctx, scope_98.w_317_1 ctx], ![scope_98.w_317_2 ctx, scope_98.w_317_3 ctx]] k 1 *
          scope_98.w_321_0 ctx * scope_98.w_325_0 ctx) -
        (((stepQq i_4 : Nat) : Int) : ExactPoly modulus_0 8) • reduceMatrix modulus_0 8 1 1 (fun _ _ ↦ σ) +
        reduceMatrix modulus_0 8 1 1 e := by
  have F := scope_98.facts ctx hbody
  obtain ⟨-, -, -, -, -, -, hQqI⟩ := step_consts hp
  have h324 := F.c20.h324_0
  have e323 : scope_98.w_323_0 ctx = (matrixPolynomial [((stepQq i_4 : Nat) : Int)] : ExactMatrix modulus_0 8 1 1) := by
    rw [hQqI]; rfl
  rw [e323] at h324
  have hG' : gadgetMatrixRuns backend 4096 25 (scope_98.w_318_0 ctx) := F.c20.h318_0
  have h319 := F.c20.h319_0
  rw [MxxExponentLut.gadgetMatrixRuns_unique hG' hG] at h319
  exact fresh_out_gen (by norm_num) (by norm_num [modulus_0]) L hL hexact hG hrel h319
    F.c20.h320_0 F.c20.h321_0 h324 F.c20.h325_0

/-- The fresh-noise output of decoder `scope_99`: `w_326 = s K_f - Q_q E + e_f` for the CBD sum's
fresh error `σ`. -/
theorem freshout_99 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 i_2 i_3 i_4 : Nat}
    (ctx : scope_99.Ctx backend hashModel params i_0 i_1 i_2 i_3 i_4) {outputs : ExactMatrix modulus_0 8 1 1}
    (hbody : scope_99.body backend hashModel params i_0 i_1 i_2 i_3 i_4 ctx.inputs outputs ctx.witness)
    (hp : i_4 < 5)
    {L : MxxRuntime.RegularLayout modulus_0} (hL : backend.regularLayout modulus_0 8 = some L)
    (hexact : L.droppedModuli = 0) {G : ExactMatrix modulus_0 8 1 25} (hG : gadgetMatrixRuns backend 4096 25 G)
    {sm tp σ : ErrorPoly 8} {B : Nat}
    (hrel : Rel sm ![![scope_99.w_317_0 ctx, scope_99.w_317_1 ctx], ![scope_99.w_317_2 ctx, scope_99.w_317_3 ctx]]
      (fun j ↦ reducePoly modulus_0 8 (σ * unitPair tp j) • G) ![scope_99.w_317_4 ctx, scope_99.w_317_5 ctx] B) :
    ∃ e : ErrorMatrix 8 1 1, CoeffBound e (25 * 8 * (25 * 8 * B * 2048) * 2048) ∧
      scope_99.w_326_0 ctx = maskPart (reducePoly modulus_0 8 sm)
        (fun k ↦ ![![scope_99.w_317_0 ctx, scope_99.w_317_1 ctx], ![scope_99.w_317_2 ctx, scope_99.w_317_3 ctx]] k 1 *
          scope_99.w_321_0 ctx * scope_99.w_325_0 ctx) -
        (((stepQq i_4 : Nat) : Int) : ExactPoly modulus_0 8) • reduceMatrix modulus_0 8 1 1 (fun _ _ ↦ σ) +
        reduceMatrix modulus_0 8 1 1 e := by
  have F := scope_99.facts ctx hbody
  obtain ⟨-, -, -, -, -, -, hQqI⟩ := step_consts hp
  have h324 := F.c20.h324_0
  have e323 : scope_99.w_323_0 ctx = (matrixPolynomial [((stepQq i_4 : Nat) : Int)] : ExactMatrix modulus_0 8 1 1) := by
    rw [hQqI]; rfl
  rw [e323] at h324
  have hG' : gadgetMatrixRuns backend 4096 25 (scope_99.w_318_0 ctx) := F.c20.h318_0
  have h319 := F.c20.h319_0
  rw [MxxExponentLut.gadgetMatrixRuns_unique hG' hG] at h319
  exact fresh_out_gen (by norm_num) (by norm_num [modulus_0]) L hL hexact hG hrel h319
    F.c20.h320_0 F.c20.h321_0 h324 F.c20.h325_0

/-- The fresh-noise output of decoder `scope_100`: `w_326 = s K_f - Q_q E + e_f` for the CBD sum's
fresh error `σ`. -/
theorem freshout_100 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 i_2 i_3 i_4 : Nat}
    (ctx : scope_100.Ctx backend hashModel params i_0 i_1 i_2 i_3 i_4) {outputs : ExactMatrix modulus_0 8 1 1}
    (hbody : scope_100.body backend hashModel params i_0 i_1 i_2 i_3 i_4 ctx.inputs outputs ctx.witness)
    (hp : i_4 < 5)
    {L : MxxRuntime.RegularLayout modulus_0} (hL : backend.regularLayout modulus_0 8 = some L)
    (hexact : L.droppedModuli = 0) {G : ExactMatrix modulus_0 8 1 25} (hG : gadgetMatrixRuns backend 4096 25 G)
    {sm tp σ : ErrorPoly 8} {B : Nat}
    (hrel : Rel sm ![![scope_100.w_317_0 ctx, scope_100.w_317_1 ctx], ![scope_100.w_317_2 ctx, scope_100.w_317_3 ctx]]
      (fun j ↦ reducePoly modulus_0 8 (σ * unitPair tp j) • G) ![scope_100.w_317_4 ctx, scope_100.w_317_5 ctx] B) :
    ∃ e : ErrorMatrix 8 1 1, CoeffBound e (25 * 8 * (25 * 8 * B * 2048) * 2048) ∧
      scope_100.w_326_0 ctx = maskPart (reducePoly modulus_0 8 sm)
        (fun k ↦ ![![scope_100.w_317_0 ctx, scope_100.w_317_1 ctx], ![scope_100.w_317_2 ctx, scope_100.w_317_3 ctx]] k 1 *
          scope_100.w_321_0 ctx * scope_100.w_325_0 ctx) -
        (((stepQq i_4 : Nat) : Int) : ExactPoly modulus_0 8) • reduceMatrix modulus_0 8 1 1 (fun _ _ ↦ σ) +
        reduceMatrix modulus_0 8 1 1 e := by
  have F := scope_100.facts ctx hbody
  obtain ⟨-, -, -, -, -, -, hQqI⟩ := step_consts hp
  have h324 := F.c20.h324_0
  have e323 : scope_100.w_323_0 ctx = (matrixPolynomial [((stepQq i_4 : Nat) : Int)] : ExactMatrix modulus_0 8 1 1) := by
    rw [hQqI]; rfl
  rw [e323] at h324
  have hG' : gadgetMatrixRuns backend 4096 25 (scope_100.w_318_0 ctx) := F.c20.h318_0
  have h319 := F.c20.h319_0
  rw [MxxExponentLut.gadgetMatrixRuns_unique hG' hG] at h319
  exact fresh_out_gen (by norm_num) (by norm_num [modulus_0]) L hL hexact hG hrel h319
    F.c20.h320_0 F.c20.h321_0 h324 F.c20.h325_0

/-- The fresh-noise output of decoder `scope_103`: `w_326 = s K_f - Q_q E + e_f` for the CBD sum's
fresh error `σ`. -/
theorem freshout_103 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 i_2 i_3 i_4 : Nat}
    (ctx : scope_103.Ctx backend hashModel params i_0 i_1 i_2 i_3 i_4) {outputs : ExactMatrix modulus_0 8 1 1}
    (hbody : scope_103.body backend hashModel params i_0 i_1 i_2 i_3 i_4 ctx.inputs outputs ctx.witness)
    (hp : i_4 < 5)
    {L : MxxRuntime.RegularLayout modulus_0} (hL : backend.regularLayout modulus_0 8 = some L)
    (hexact : L.droppedModuli = 0) {G : ExactMatrix modulus_0 8 1 25} (hG : gadgetMatrixRuns backend 4096 25 G)
    {sm tp σ : ErrorPoly 8} {B : Nat}
    (hrel : Rel sm ![![scope_103.w_317_0 ctx, scope_103.w_317_1 ctx], ![scope_103.w_317_2 ctx, scope_103.w_317_3 ctx]]
      (fun j ↦ reducePoly modulus_0 8 (σ * unitPair tp j) • G) ![scope_103.w_317_4 ctx, scope_103.w_317_5 ctx] B) :
    ∃ e : ErrorMatrix 8 1 1, CoeffBound e (25 * 8 * (25 * 8 * B * 2048) * 2048) ∧
      scope_103.w_326_0 ctx = maskPart (reducePoly modulus_0 8 sm)
        (fun k ↦ ![![scope_103.w_317_0 ctx, scope_103.w_317_1 ctx], ![scope_103.w_317_2 ctx, scope_103.w_317_3 ctx]] k 1 *
          scope_103.w_321_0 ctx * scope_103.w_325_0 ctx) -
        (((stepQq i_4 : Nat) : Int) : ExactPoly modulus_0 8) • reduceMatrix modulus_0 8 1 1 (fun _ _ ↦ σ) +
        reduceMatrix modulus_0 8 1 1 e := by
  have F := scope_103.facts ctx hbody
  obtain ⟨-, -, -, -, -, -, hQqI⟩ := step_consts hp
  have h324 := F.c20.h324_0
  have e323 : scope_103.w_323_0 ctx = (matrixPolynomial [((stepQq i_4 : Nat) : Int)] : ExactMatrix modulus_0 8 1 1) := by
    rw [hQqI]; rfl
  rw [e323] at h324
  have hG' : gadgetMatrixRuns backend 4096 25 (scope_103.w_318_0 ctx) := F.c20.h318_0
  have h319 := F.c20.h319_0
  rw [MxxExponentLut.gadgetMatrixRuns_unique hG' hG] at h319
  exact fresh_out_gen (by norm_num) (by norm_num [modulus_0]) L hL hexact hG hrel h319
    F.c20.h320_0 F.c20.h321_0 h324 F.c20.h325_0

/-- The fresh-noise output of decoder `scope_104`: `w_326 = s K_f - Q_q E + e_f` for the CBD sum's
fresh error `σ`. -/
theorem freshout_104 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 i_2 i_3 i_4 : Nat}
    (ctx : scope_104.Ctx backend hashModel params i_0 i_1 i_2 i_3 i_4) {outputs : ExactMatrix modulus_0 8 1 1}
    (hbody : scope_104.body backend hashModel params i_0 i_1 i_2 i_3 i_4 ctx.inputs outputs ctx.witness)
    (hp : i_4 < 5)
    {L : MxxRuntime.RegularLayout modulus_0} (hL : backend.regularLayout modulus_0 8 = some L)
    (hexact : L.droppedModuli = 0) {G : ExactMatrix modulus_0 8 1 25} (hG : gadgetMatrixRuns backend 4096 25 G)
    {sm tp σ : ErrorPoly 8} {B : Nat}
    (hrel : Rel sm ![![scope_104.w_317_0 ctx, scope_104.w_317_1 ctx], ![scope_104.w_317_2 ctx, scope_104.w_317_3 ctx]]
      (fun j ↦ reducePoly modulus_0 8 (σ * unitPair tp j) • G) ![scope_104.w_317_4 ctx, scope_104.w_317_5 ctx] B) :
    ∃ e : ErrorMatrix 8 1 1, CoeffBound e (25 * 8 * (25 * 8 * B * 2048) * 2048) ∧
      scope_104.w_326_0 ctx = maskPart (reducePoly modulus_0 8 sm)
        (fun k ↦ ![![scope_104.w_317_0 ctx, scope_104.w_317_1 ctx], ![scope_104.w_317_2 ctx, scope_104.w_317_3 ctx]] k 1 *
          scope_104.w_321_0 ctx * scope_104.w_325_0 ctx) -
        (((stepQq i_4 : Nat) : Int) : ExactPoly modulus_0 8) • reduceMatrix modulus_0 8 1 1 (fun _ _ ↦ σ) +
        reduceMatrix modulus_0 8 1 1 e := by
  have F := scope_104.facts ctx hbody
  obtain ⟨-, -, -, -, -, -, hQqI⟩ := step_consts hp
  have h324 := F.c20.h324_0
  have e323 : scope_104.w_323_0 ctx = (matrixPolynomial [((stepQq i_4 : Nat) : Int)] : ExactMatrix modulus_0 8 1 1) := by
    rw [hQqI]; rfl
  rw [e323] at h324
  have hG' : gadgetMatrixRuns backend 4096 25 (scope_104.w_318_0 ctx) := F.c20.h318_0
  have h319 := F.c20.h319_0
  rw [MxxExponentLut.gadgetMatrixRuns_unique hG' hG] at h319
  exact fresh_out_gen (by norm_num) (by norm_num [modulus_0]) L hL hexact hG hrel h319
    F.c20.h320_0 F.c20.h321_0 h324 F.c20.h325_0

/-- The fresh-noise output of decoder `scope_353`: `w_326 = s K_f - Q_q E + e_f` for the CBD sum's
fresh error `σ`. -/
theorem freshout_353 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 i_2 : Nat}
    (ctx : scope_353.Ctx backend hashModel params i_0 i_1 i_2) {outputs : ExactMatrix modulus_0 8 1 1}
    (hbody : scope_353.body backend hashModel params i_0 i_1 i_2 ctx.inputs outputs ctx.witness)
    (hp : i_2 < 5)
    {L : MxxRuntime.RegularLayout modulus_0} (hL : backend.regularLayout modulus_0 8 = some L)
    (hexact : L.droppedModuli = 0) {G : ExactMatrix modulus_0 8 1 25} (hG : gadgetMatrixRuns backend 4096 25 G)
    {sm tp σ : ErrorPoly 8} {B : Nat}
    (hrel : Rel sm ![![scope_353.w_317_0 ctx, scope_353.w_317_1 ctx], ![scope_353.w_317_2 ctx, scope_353.w_317_3 ctx]]
      (fun j ↦ reducePoly modulus_0 8 (σ * unitPair tp j) • G) ![scope_353.w_317_4 ctx, scope_353.w_317_5 ctx] B) :
    ∃ e : ErrorMatrix 8 1 1, CoeffBound e (25 * 8 * (25 * 8 * B * 2048) * 2048) ∧
      scope_353.w_326_0 ctx = maskPart (reducePoly modulus_0 8 sm)
        (fun k ↦ ![![scope_353.w_317_0 ctx, scope_353.w_317_1 ctx], ![scope_353.w_317_2 ctx, scope_353.w_317_3 ctx]] k 1 *
          scope_353.w_321_0 ctx * scope_353.w_325_0 ctx) -
        (((stepQq i_2 : Nat) : Int) : ExactPoly modulus_0 8) • reduceMatrix modulus_0 8 1 1 (fun _ _ ↦ σ) +
        reduceMatrix modulus_0 8 1 1 e := by
  have F := scope_353.facts ctx hbody
  obtain ⟨-, -, -, -, -, -, hQqI⟩ := step_consts hp
  have h324 := F.c21.h324_0
  have e323 : scope_353.w_323_0 ctx = (matrixPolynomial [((stepQq i_2 : Nat) : Int)] : ExactMatrix modulus_0 8 1 1) := by
    rw [hQqI]; rfl
  rw [e323] at h324
  have hG' : gadgetMatrixRuns backend 4096 25 (scope_353.w_318_0 ctx) := F.c21.h318_0
  have h319 := F.c21.h319_0
  rw [MxxExponentLut.gadgetMatrixRuns_unique hG' hG] at h319
  exact fresh_out_gen (by norm_num) (by norm_num [modulus_0]) L hL hexact hG hrel h319
    F.c21.h320_0 F.c21.h321_0 h324 F.c21.h325_0

end Stage_evaluate
