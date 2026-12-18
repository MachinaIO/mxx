import LHNoiseTarget
import LHSmudgeOutStep
import LHFreshOutStep

/-!
# The noise terms of a refresh-step decoder from its PRF chains

The smudge chain (`chain_<D>_544`) ends in the readout digits' smudge, which `smudgeout_<D>` turns
into the decoder's smudge term; the fresh-noise chain (`cbdchain_<D>_317`) ends in
`σ = Σ_k lutVal T (z_k) X^k`, which `freshout_<D>` turns into the fresh-noise term.
-/

set_option autoImplicit false
set_option maxHeartbeats 4000000

namespace Stage_evaluate

open Mxx.Primitives MxxRuntime MxxExponentLut LHProof Mxx.ExponentLut.Refresh
open scoped BigOperators

/-- The smudge term of decoder `scope_97` from its smudge chain. -/
theorem smudgenoise_97 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 i_2 i_3 i_4 : Nat}
    (ctx : scope_97.Ctx backend hashModel params i_0 i_1 i_2 i_3 i_4) {outputs : ExactMatrix modulus_0 8 1 1}
    (hbody : scope_97.body backend hashModel params i_0 i_1 i_2 i_3 i_4 ctx.inputs outputs ctx.witness)
    {L : MxxRuntime.RegularLayout modulus_0} (hL : backend.regularLayout modulus_0 8 = some L)
    (hexact : L.droppedModuli = 0) (hm : 1 * L.digitCount = 25)
    {G : ExactMatrix modulus_0 8 1 25} (hG : gadgetMatrixRuns backend 4096 25 G)
    {sm tp : ErrorPoly 8} {Bs : Nat}
    (hchain : ∃ δ : Fin 8 → Nat, Rel sm ![![scope_97.w_544_0 ctx, scope_97.w_544_1 ctx],
        ![scope_97.w_544_2 ctx, scope_97.w_544_3 ctx]]
      (∑ m : Fin 8, fun j ↦ reducePoly modulus_0 8 (lutVal readoutT (δ m) * Xe (m : Nat) * unitPair tp j) • G)
      ![scope_97.w_544_4 ctx, scope_97.w_544_5 ctx] Bs) :
    ∃ (T : ExactMatrix modulus_0 8 1 1) (es : ErrorMatrix 8 1 1) (M : ErrorMatrix 8 1 1),
      scope_97.w_550_0 ctx = maskPart (reducePoly modulus_0 8 sm)
        (fun a ↦ ![![scope_97.w_544_0 ctx, scope_97.w_544_1 ctx],
          ![scope_97.w_544_2 ctx, scope_97.w_544_3 ctx]] a 1 * scope_97.w_549_0 ctx) -
        T + reduceMatrix modulus_0 8 1 1 es ∧ CoeffBound es (25 * 8 * Bs * (L.base / 2)) ∧
      T - scope_97.w_553_0 ctx = reduceMatrix modulus_0 8 1 1 M ∧ CoeffBound M 4 := by
  obtain ⟨δ, hR⟩ := hchain
  rw [smudge_target] at hR
  exact smudgeout_97 ctx hbody hL hexact hm hG _ (readout_digits δ).1 (readout_digits δ).2 hR

/-- The fresh-noise term of decoder `scope_97` from its fresh-noise chain. -/
theorem freshnoise_97 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 i_2 i_3 i_4 : Nat}
    (ctx : scope_97.Ctx backend hashModel params i_0 i_1 i_2 i_3 i_4) {outputs : ExactMatrix modulus_0 8 1 1}
    (hbody : scope_97.body backend hashModel params i_0 i_1 i_2 i_3 i_4 ctx.inputs outputs ctx.witness)
    (hp : i_4 < 5)
    {L : MxxRuntime.RegularLayout modulus_0} (hL : backend.regularLayout modulus_0 8 = some L)
    (hexact : L.droppedModuli = 0) {G : ExactMatrix modulus_0 8 1 25} (hG : gadgetMatrixRuns backend 4096 25 G)
    (T : Fin 8 → ErrorPoly 8) {sm tp : ErrorPoly 8} {B : Nat}
    (hchain : ∃ z : Fin 8 → Nat, Rel sm ![![scope_97.w_317_0 ctx, scope_97.w_317_1 ctx],
        ![scope_97.w_317_2 ctx, scope_97.w_317_3 ctx]]
      (∑ m : Fin 8, fun j ↦ reducePoly modulus_0 8 (lutVal T (z m) * Xe (m : Nat) * unitPair tp j) • G)
      ![scope_97.w_317_4 ctx, scope_97.w_317_5 ctx] B) :
    ∃ z : Fin 8 → Nat, ∃ e : ErrorMatrix 8 1 1, CoeffBound e (25 * 8 * (25 * 8 * B * 2048) * 2048) ∧
      scope_97.w_326_0 ctx = maskPart (reducePoly modulus_0 8 sm)
        (fun k ↦ ![![scope_97.w_317_0 ctx, scope_97.w_317_1 ctx], ![scope_97.w_317_2 ctx, scope_97.w_317_3 ctx]] k 1 *
          scope_97.w_321_0 ctx * scope_97.w_325_0 ctx) -
        (((stepQq i_4 : Nat) : Int) : ExactPoly modulus_0 8) •
          reduceMatrix modulus_0 8 1 1 (fun _ _ ↦ ∑ m : Fin 8, lutVal T (z m) * Xe (m : Nat)) +
        reduceMatrix modulus_0 8 1 1 e := by
  obtain ⟨z, hR⟩ := hchain
  rw [fresh_target] at hR
  exact ⟨z, freshout_97 ctx hbody hp hL hexact hG hR⟩

/-- The smudge term of decoder `scope_98` from its smudge chain. -/
theorem smudgenoise_98 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 i_2 i_3 i_4 : Nat}
    (ctx : scope_98.Ctx backend hashModel params i_0 i_1 i_2 i_3 i_4) {outputs : ExactMatrix modulus_0 8 1 1}
    (hbody : scope_98.body backend hashModel params i_0 i_1 i_2 i_3 i_4 ctx.inputs outputs ctx.witness)
    {L : MxxRuntime.RegularLayout modulus_0} (hL : backend.regularLayout modulus_0 8 = some L)
    (hexact : L.droppedModuli = 0) (hm : 1 * L.digitCount = 25)
    {G : ExactMatrix modulus_0 8 1 25} (hG : gadgetMatrixRuns backend 4096 25 G)
    {sm tp : ErrorPoly 8} {Bs : Nat}
    (hchain : ∃ δ : Fin 8 → Nat, Rel sm ![![scope_98.w_544_0 ctx, scope_98.w_544_1 ctx],
        ![scope_98.w_544_2 ctx, scope_98.w_544_3 ctx]]
      (∑ m : Fin 8, fun j ↦ reducePoly modulus_0 8 (lutVal readoutT (δ m) * Xe (m : Nat) * unitPair tp j) • G)
      ![scope_98.w_544_4 ctx, scope_98.w_544_5 ctx] Bs) :
    ∃ (T : ExactMatrix modulus_0 8 1 1) (es : ErrorMatrix 8 1 1) (M : ErrorMatrix 8 1 1),
      scope_98.w_550_0 ctx = maskPart (reducePoly modulus_0 8 sm)
        (fun a ↦ ![![scope_98.w_544_0 ctx, scope_98.w_544_1 ctx],
          ![scope_98.w_544_2 ctx, scope_98.w_544_3 ctx]] a 1 * scope_98.w_549_0 ctx) -
        T + reduceMatrix modulus_0 8 1 1 es ∧ CoeffBound es (25 * 8 * Bs * (L.base / 2)) ∧
      T - scope_98.w_553_0 ctx = reduceMatrix modulus_0 8 1 1 M ∧ CoeffBound M 4 := by
  obtain ⟨δ, hR⟩ := hchain
  rw [smudge_target] at hR
  exact smudgeout_98 ctx hbody hL hexact hm hG _ (readout_digits δ).1 (readout_digits δ).2 hR

/-- The fresh-noise term of decoder `scope_98` from its fresh-noise chain. -/
theorem freshnoise_98 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 i_2 i_3 i_4 : Nat}
    (ctx : scope_98.Ctx backend hashModel params i_0 i_1 i_2 i_3 i_4) {outputs : ExactMatrix modulus_0 8 1 1}
    (hbody : scope_98.body backend hashModel params i_0 i_1 i_2 i_3 i_4 ctx.inputs outputs ctx.witness)
    (hp : i_4 < 5)
    {L : MxxRuntime.RegularLayout modulus_0} (hL : backend.regularLayout modulus_0 8 = some L)
    (hexact : L.droppedModuli = 0) {G : ExactMatrix modulus_0 8 1 25} (hG : gadgetMatrixRuns backend 4096 25 G)
    (T : Fin 8 → ErrorPoly 8) {sm tp : ErrorPoly 8} {B : Nat}
    (hchain : ∃ z : Fin 8 → Nat, Rel sm ![![scope_98.w_317_0 ctx, scope_98.w_317_1 ctx],
        ![scope_98.w_317_2 ctx, scope_98.w_317_3 ctx]]
      (∑ m : Fin 8, fun j ↦ reducePoly modulus_0 8 (lutVal T (z m) * Xe (m : Nat) * unitPair tp j) • G)
      ![scope_98.w_317_4 ctx, scope_98.w_317_5 ctx] B) :
    ∃ z : Fin 8 → Nat, ∃ e : ErrorMatrix 8 1 1, CoeffBound e (25 * 8 * (25 * 8 * B * 2048) * 2048) ∧
      scope_98.w_326_0 ctx = maskPart (reducePoly modulus_0 8 sm)
        (fun k ↦ ![![scope_98.w_317_0 ctx, scope_98.w_317_1 ctx], ![scope_98.w_317_2 ctx, scope_98.w_317_3 ctx]] k 1 *
          scope_98.w_321_0 ctx * scope_98.w_325_0 ctx) -
        (((stepQq i_4 : Nat) : Int) : ExactPoly modulus_0 8) •
          reduceMatrix modulus_0 8 1 1 (fun _ _ ↦ ∑ m : Fin 8, lutVal T (z m) * Xe (m : Nat)) +
        reduceMatrix modulus_0 8 1 1 e := by
  obtain ⟨z, hR⟩ := hchain
  rw [fresh_target] at hR
  exact ⟨z, freshout_98 ctx hbody hp hL hexact hG hR⟩

/-- The smudge term of decoder `scope_99` from its smudge chain. -/
theorem smudgenoise_99 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 i_2 i_3 i_4 : Nat}
    (ctx : scope_99.Ctx backend hashModel params i_0 i_1 i_2 i_3 i_4) {outputs : ExactMatrix modulus_0 8 1 1}
    (hbody : scope_99.body backend hashModel params i_0 i_1 i_2 i_3 i_4 ctx.inputs outputs ctx.witness)
    {L : MxxRuntime.RegularLayout modulus_0} (hL : backend.regularLayout modulus_0 8 = some L)
    (hexact : L.droppedModuli = 0) (hm : 1 * L.digitCount = 25)
    {G : ExactMatrix modulus_0 8 1 25} (hG : gadgetMatrixRuns backend 4096 25 G)
    {sm tp : ErrorPoly 8} {Bs : Nat}
    (hchain : ∃ δ : Fin 8 → Nat, Rel sm ![![scope_99.w_544_0 ctx, scope_99.w_544_1 ctx],
        ![scope_99.w_544_2 ctx, scope_99.w_544_3 ctx]]
      (∑ m : Fin 8, fun j ↦ reducePoly modulus_0 8 (lutVal readoutT (δ m) * Xe (m : Nat) * unitPair tp j) • G)
      ![scope_99.w_544_4 ctx, scope_99.w_544_5 ctx] Bs) :
    ∃ (T : ExactMatrix modulus_0 8 1 1) (es : ErrorMatrix 8 1 1) (M : ErrorMatrix 8 1 1),
      scope_99.w_550_0 ctx = maskPart (reducePoly modulus_0 8 sm)
        (fun a ↦ ![![scope_99.w_544_0 ctx, scope_99.w_544_1 ctx],
          ![scope_99.w_544_2 ctx, scope_99.w_544_3 ctx]] a 1 * scope_99.w_549_0 ctx) -
        T + reduceMatrix modulus_0 8 1 1 es ∧ CoeffBound es (25 * 8 * Bs * (L.base / 2)) ∧
      T - scope_99.w_553_0 ctx = reduceMatrix modulus_0 8 1 1 M ∧ CoeffBound M 4 := by
  obtain ⟨δ, hR⟩ := hchain
  rw [smudge_target] at hR
  exact smudgeout_99 ctx hbody hL hexact hm hG _ (readout_digits δ).1 (readout_digits δ).2 hR

/-- The fresh-noise term of decoder `scope_99` from its fresh-noise chain. -/
theorem freshnoise_99 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 i_2 i_3 i_4 : Nat}
    (ctx : scope_99.Ctx backend hashModel params i_0 i_1 i_2 i_3 i_4) {outputs : ExactMatrix modulus_0 8 1 1}
    (hbody : scope_99.body backend hashModel params i_0 i_1 i_2 i_3 i_4 ctx.inputs outputs ctx.witness)
    (hp : i_4 < 5)
    {L : MxxRuntime.RegularLayout modulus_0} (hL : backend.regularLayout modulus_0 8 = some L)
    (hexact : L.droppedModuli = 0) {G : ExactMatrix modulus_0 8 1 25} (hG : gadgetMatrixRuns backend 4096 25 G)
    (T : Fin 8 → ErrorPoly 8) {sm tp : ErrorPoly 8} {B : Nat}
    (hchain : ∃ z : Fin 8 → Nat, Rel sm ![![scope_99.w_317_0 ctx, scope_99.w_317_1 ctx],
        ![scope_99.w_317_2 ctx, scope_99.w_317_3 ctx]]
      (∑ m : Fin 8, fun j ↦ reducePoly modulus_0 8 (lutVal T (z m) * Xe (m : Nat) * unitPair tp j) • G)
      ![scope_99.w_317_4 ctx, scope_99.w_317_5 ctx] B) :
    ∃ z : Fin 8 → Nat, ∃ e : ErrorMatrix 8 1 1, CoeffBound e (25 * 8 * (25 * 8 * B * 2048) * 2048) ∧
      scope_99.w_326_0 ctx = maskPart (reducePoly modulus_0 8 sm)
        (fun k ↦ ![![scope_99.w_317_0 ctx, scope_99.w_317_1 ctx], ![scope_99.w_317_2 ctx, scope_99.w_317_3 ctx]] k 1 *
          scope_99.w_321_0 ctx * scope_99.w_325_0 ctx) -
        (((stepQq i_4 : Nat) : Int) : ExactPoly modulus_0 8) •
          reduceMatrix modulus_0 8 1 1 (fun _ _ ↦ ∑ m : Fin 8, lutVal T (z m) * Xe (m : Nat)) +
        reduceMatrix modulus_0 8 1 1 e := by
  obtain ⟨z, hR⟩ := hchain
  rw [fresh_target] at hR
  exact ⟨z, freshout_99 ctx hbody hp hL hexact hG hR⟩

/-- The smudge term of decoder `scope_100` from its smudge chain. -/
theorem smudgenoise_100 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 i_2 i_3 i_4 : Nat}
    (ctx : scope_100.Ctx backend hashModel params i_0 i_1 i_2 i_3 i_4) {outputs : ExactMatrix modulus_0 8 1 1}
    (hbody : scope_100.body backend hashModel params i_0 i_1 i_2 i_3 i_4 ctx.inputs outputs ctx.witness)
    {L : MxxRuntime.RegularLayout modulus_0} (hL : backend.regularLayout modulus_0 8 = some L)
    (hexact : L.droppedModuli = 0) (hm : 1 * L.digitCount = 25)
    {G : ExactMatrix modulus_0 8 1 25} (hG : gadgetMatrixRuns backend 4096 25 G)
    {sm tp : ErrorPoly 8} {Bs : Nat}
    (hchain : ∃ δ : Fin 8 → Nat, Rel sm ![![scope_100.w_544_0 ctx, scope_100.w_544_1 ctx],
        ![scope_100.w_544_2 ctx, scope_100.w_544_3 ctx]]
      (∑ m : Fin 8, fun j ↦ reducePoly modulus_0 8 (lutVal readoutT (δ m) * Xe (m : Nat) * unitPair tp j) • G)
      ![scope_100.w_544_4 ctx, scope_100.w_544_5 ctx] Bs) :
    ∃ (T : ExactMatrix modulus_0 8 1 1) (es : ErrorMatrix 8 1 1) (M : ErrorMatrix 8 1 1),
      scope_100.w_550_0 ctx = maskPart (reducePoly modulus_0 8 sm)
        (fun a ↦ ![![scope_100.w_544_0 ctx, scope_100.w_544_1 ctx],
          ![scope_100.w_544_2 ctx, scope_100.w_544_3 ctx]] a 1 * scope_100.w_549_0 ctx) -
        T + reduceMatrix modulus_0 8 1 1 es ∧ CoeffBound es (25 * 8 * Bs * (L.base / 2)) ∧
      T - scope_100.w_553_0 ctx = reduceMatrix modulus_0 8 1 1 M ∧ CoeffBound M 4 := by
  obtain ⟨δ, hR⟩ := hchain
  rw [smudge_target] at hR
  exact smudgeout_100 ctx hbody hL hexact hm hG _ (readout_digits δ).1 (readout_digits δ).2 hR

/-- The fresh-noise term of decoder `scope_100` from its fresh-noise chain. -/
theorem freshnoise_100 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 i_2 i_3 i_4 : Nat}
    (ctx : scope_100.Ctx backend hashModel params i_0 i_1 i_2 i_3 i_4) {outputs : ExactMatrix modulus_0 8 1 1}
    (hbody : scope_100.body backend hashModel params i_0 i_1 i_2 i_3 i_4 ctx.inputs outputs ctx.witness)
    (hp : i_4 < 5)
    {L : MxxRuntime.RegularLayout modulus_0} (hL : backend.regularLayout modulus_0 8 = some L)
    (hexact : L.droppedModuli = 0) {G : ExactMatrix modulus_0 8 1 25} (hG : gadgetMatrixRuns backend 4096 25 G)
    (T : Fin 8 → ErrorPoly 8) {sm tp : ErrorPoly 8} {B : Nat}
    (hchain : ∃ z : Fin 8 → Nat, Rel sm ![![scope_100.w_317_0 ctx, scope_100.w_317_1 ctx],
        ![scope_100.w_317_2 ctx, scope_100.w_317_3 ctx]]
      (∑ m : Fin 8, fun j ↦ reducePoly modulus_0 8 (lutVal T (z m) * Xe (m : Nat) * unitPair tp j) • G)
      ![scope_100.w_317_4 ctx, scope_100.w_317_5 ctx] B) :
    ∃ z : Fin 8 → Nat, ∃ e : ErrorMatrix 8 1 1, CoeffBound e (25 * 8 * (25 * 8 * B * 2048) * 2048) ∧
      scope_100.w_326_0 ctx = maskPart (reducePoly modulus_0 8 sm)
        (fun k ↦ ![![scope_100.w_317_0 ctx, scope_100.w_317_1 ctx], ![scope_100.w_317_2 ctx, scope_100.w_317_3 ctx]] k 1 *
          scope_100.w_321_0 ctx * scope_100.w_325_0 ctx) -
        (((stepQq i_4 : Nat) : Int) : ExactPoly modulus_0 8) •
          reduceMatrix modulus_0 8 1 1 (fun _ _ ↦ ∑ m : Fin 8, lutVal T (z m) * Xe (m : Nat)) +
        reduceMatrix modulus_0 8 1 1 e := by
  obtain ⟨z, hR⟩ := hchain
  rw [fresh_target] at hR
  exact ⟨z, freshout_100 ctx hbody hp hL hexact hG hR⟩

/-- The smudge term of decoder `scope_103` from its smudge chain. -/
theorem smudgenoise_103 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 i_2 i_3 i_4 : Nat}
    (ctx : scope_103.Ctx backend hashModel params i_0 i_1 i_2 i_3 i_4) {outputs : ExactMatrix modulus_0 8 1 1}
    (hbody : scope_103.body backend hashModel params i_0 i_1 i_2 i_3 i_4 ctx.inputs outputs ctx.witness)
    {L : MxxRuntime.RegularLayout modulus_0} (hL : backend.regularLayout modulus_0 8 = some L)
    (hexact : L.droppedModuli = 0) (hm : 1 * L.digitCount = 25)
    {G : ExactMatrix modulus_0 8 1 25} (hG : gadgetMatrixRuns backend 4096 25 G)
    {sm tp : ErrorPoly 8} {Bs : Nat}
    (hchain : ∃ δ : Fin 8 → Nat, Rel sm ![![scope_103.w_544_0 ctx, scope_103.w_544_1 ctx],
        ![scope_103.w_544_2 ctx, scope_103.w_544_3 ctx]]
      (∑ m : Fin 8, fun j ↦ reducePoly modulus_0 8 (lutVal readoutT (δ m) * Xe (m : Nat) * unitPair tp j) • G)
      ![scope_103.w_544_4 ctx, scope_103.w_544_5 ctx] Bs) :
    ∃ (T : ExactMatrix modulus_0 8 1 1) (es : ErrorMatrix 8 1 1) (M : ErrorMatrix 8 1 1),
      scope_103.w_550_0 ctx = maskPart (reducePoly modulus_0 8 sm)
        (fun a ↦ ![![scope_103.w_544_0 ctx, scope_103.w_544_1 ctx],
          ![scope_103.w_544_2 ctx, scope_103.w_544_3 ctx]] a 1 * scope_103.w_549_0 ctx) -
        T + reduceMatrix modulus_0 8 1 1 es ∧ CoeffBound es (25 * 8 * Bs * (L.base / 2)) ∧
      T - scope_103.w_553_0 ctx = reduceMatrix modulus_0 8 1 1 M ∧ CoeffBound M 4 := by
  obtain ⟨δ, hR⟩ := hchain
  rw [smudge_target] at hR
  exact smudgeout_103 ctx hbody hL hexact hm hG _ (readout_digits δ).1 (readout_digits δ).2 hR

/-- The fresh-noise term of decoder `scope_103` from its fresh-noise chain. -/
theorem freshnoise_103 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 i_2 i_3 i_4 : Nat}
    (ctx : scope_103.Ctx backend hashModel params i_0 i_1 i_2 i_3 i_4) {outputs : ExactMatrix modulus_0 8 1 1}
    (hbody : scope_103.body backend hashModel params i_0 i_1 i_2 i_3 i_4 ctx.inputs outputs ctx.witness)
    (hp : i_4 < 5)
    {L : MxxRuntime.RegularLayout modulus_0} (hL : backend.regularLayout modulus_0 8 = some L)
    (hexact : L.droppedModuli = 0) {G : ExactMatrix modulus_0 8 1 25} (hG : gadgetMatrixRuns backend 4096 25 G)
    (T : Fin 8 → ErrorPoly 8) {sm tp : ErrorPoly 8} {B : Nat}
    (hchain : ∃ z : Fin 8 → Nat, Rel sm ![![scope_103.w_317_0 ctx, scope_103.w_317_1 ctx],
        ![scope_103.w_317_2 ctx, scope_103.w_317_3 ctx]]
      (∑ m : Fin 8, fun j ↦ reducePoly modulus_0 8 (lutVal T (z m) * Xe (m : Nat) * unitPair tp j) • G)
      ![scope_103.w_317_4 ctx, scope_103.w_317_5 ctx] B) :
    ∃ z : Fin 8 → Nat, ∃ e : ErrorMatrix 8 1 1, CoeffBound e (25 * 8 * (25 * 8 * B * 2048) * 2048) ∧
      scope_103.w_326_0 ctx = maskPart (reducePoly modulus_0 8 sm)
        (fun k ↦ ![![scope_103.w_317_0 ctx, scope_103.w_317_1 ctx], ![scope_103.w_317_2 ctx, scope_103.w_317_3 ctx]] k 1 *
          scope_103.w_321_0 ctx * scope_103.w_325_0 ctx) -
        (((stepQq i_4 : Nat) : Int) : ExactPoly modulus_0 8) •
          reduceMatrix modulus_0 8 1 1 (fun _ _ ↦ ∑ m : Fin 8, lutVal T (z m) * Xe (m : Nat)) +
        reduceMatrix modulus_0 8 1 1 e := by
  obtain ⟨z, hR⟩ := hchain
  rw [fresh_target] at hR
  exact ⟨z, freshout_103 ctx hbody hp hL hexact hG hR⟩

/-- The smudge term of decoder `scope_104` from its smudge chain. -/
theorem smudgenoise_104 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 i_2 i_3 i_4 : Nat}
    (ctx : scope_104.Ctx backend hashModel params i_0 i_1 i_2 i_3 i_4) {outputs : ExactMatrix modulus_0 8 1 1}
    (hbody : scope_104.body backend hashModel params i_0 i_1 i_2 i_3 i_4 ctx.inputs outputs ctx.witness)
    {L : MxxRuntime.RegularLayout modulus_0} (hL : backend.regularLayout modulus_0 8 = some L)
    (hexact : L.droppedModuli = 0) (hm : 1 * L.digitCount = 25)
    {G : ExactMatrix modulus_0 8 1 25} (hG : gadgetMatrixRuns backend 4096 25 G)
    {sm tp : ErrorPoly 8} {Bs : Nat}
    (hchain : ∃ δ : Fin 8 → Nat, Rel sm ![![scope_104.w_544_0 ctx, scope_104.w_544_1 ctx],
        ![scope_104.w_544_2 ctx, scope_104.w_544_3 ctx]]
      (∑ m : Fin 8, fun j ↦ reducePoly modulus_0 8 (lutVal readoutT (δ m) * Xe (m : Nat) * unitPair tp j) • G)
      ![scope_104.w_544_4 ctx, scope_104.w_544_5 ctx] Bs) :
    ∃ (T : ExactMatrix modulus_0 8 1 1) (es : ErrorMatrix 8 1 1) (M : ErrorMatrix 8 1 1),
      scope_104.w_550_0 ctx = maskPart (reducePoly modulus_0 8 sm)
        (fun a ↦ ![![scope_104.w_544_0 ctx, scope_104.w_544_1 ctx],
          ![scope_104.w_544_2 ctx, scope_104.w_544_3 ctx]] a 1 * scope_104.w_549_0 ctx) -
        T + reduceMatrix modulus_0 8 1 1 es ∧ CoeffBound es (25 * 8 * Bs * (L.base / 2)) ∧
      T - scope_104.w_553_0 ctx = reduceMatrix modulus_0 8 1 1 M ∧ CoeffBound M 4 := by
  obtain ⟨δ, hR⟩ := hchain
  rw [smudge_target] at hR
  exact smudgeout_104 ctx hbody hL hexact hm hG _ (readout_digits δ).1 (readout_digits δ).2 hR

/-- The fresh-noise term of decoder `scope_104` from its fresh-noise chain. -/
theorem freshnoise_104 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 i_2 i_3 i_4 : Nat}
    (ctx : scope_104.Ctx backend hashModel params i_0 i_1 i_2 i_3 i_4) {outputs : ExactMatrix modulus_0 8 1 1}
    (hbody : scope_104.body backend hashModel params i_0 i_1 i_2 i_3 i_4 ctx.inputs outputs ctx.witness)
    (hp : i_4 < 5)
    {L : MxxRuntime.RegularLayout modulus_0} (hL : backend.regularLayout modulus_0 8 = some L)
    (hexact : L.droppedModuli = 0) {G : ExactMatrix modulus_0 8 1 25} (hG : gadgetMatrixRuns backend 4096 25 G)
    (T : Fin 8 → ErrorPoly 8) {sm tp : ErrorPoly 8} {B : Nat}
    (hchain : ∃ z : Fin 8 → Nat, Rel sm ![![scope_104.w_317_0 ctx, scope_104.w_317_1 ctx],
        ![scope_104.w_317_2 ctx, scope_104.w_317_3 ctx]]
      (∑ m : Fin 8, fun j ↦ reducePoly modulus_0 8 (lutVal T (z m) * Xe (m : Nat) * unitPair tp j) • G)
      ![scope_104.w_317_4 ctx, scope_104.w_317_5 ctx] B) :
    ∃ z : Fin 8 → Nat, ∃ e : ErrorMatrix 8 1 1, CoeffBound e (25 * 8 * (25 * 8 * B * 2048) * 2048) ∧
      scope_104.w_326_0 ctx = maskPart (reducePoly modulus_0 8 sm)
        (fun k ↦ ![![scope_104.w_317_0 ctx, scope_104.w_317_1 ctx], ![scope_104.w_317_2 ctx, scope_104.w_317_3 ctx]] k 1 *
          scope_104.w_321_0 ctx * scope_104.w_325_0 ctx) -
        (((stepQq i_4 : Nat) : Int) : ExactPoly modulus_0 8) •
          reduceMatrix modulus_0 8 1 1 (fun _ _ ↦ ∑ m : Fin 8, lutVal T (z m) * Xe (m : Nat)) +
        reduceMatrix modulus_0 8 1 1 e := by
  obtain ⟨z, hR⟩ := hchain
  rw [fresh_target] at hR
  exact ⟨z, freshout_104 ctx hbody hp hL hexact hG hR⟩

/-- The smudge term of decoder `scope_353` from its smudge chain. -/
theorem smudgenoise_353 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 i_2 : Nat}
    (ctx : scope_353.Ctx backend hashModel params i_0 i_1 i_2) {outputs : ExactMatrix modulus_0 8 1 1}
    (hbody : scope_353.body backend hashModel params i_0 i_1 i_2 ctx.inputs outputs ctx.witness)
    {L : MxxRuntime.RegularLayout modulus_0} (hL : backend.regularLayout modulus_0 8 = some L)
    (hexact : L.droppedModuli = 0) (hm : 1 * L.digitCount = 25)
    {G : ExactMatrix modulus_0 8 1 25} (hG : gadgetMatrixRuns backend 4096 25 G)
    {sm tp : ErrorPoly 8} {Bs : Nat}
    (hchain : ∃ δ : Fin 8 → Nat, Rel sm ![![scope_353.w_544_0 ctx, scope_353.w_544_1 ctx],
        ![scope_353.w_544_2 ctx, scope_353.w_544_3 ctx]]
      (∑ m : Fin 8, fun j ↦ reducePoly modulus_0 8 (lutVal readoutT (δ m) * Xe (m : Nat) * unitPair tp j) • G)
      ![scope_353.w_544_4 ctx, scope_353.w_544_5 ctx] Bs) :
    ∃ (T : ExactMatrix modulus_0 8 1 1) (es : ErrorMatrix 8 1 1) (M : ErrorMatrix 8 1 1),
      scope_353.w_550_0 ctx = maskPart (reducePoly modulus_0 8 sm)
        (fun a ↦ ![![scope_353.w_544_0 ctx, scope_353.w_544_1 ctx],
          ![scope_353.w_544_2 ctx, scope_353.w_544_3 ctx]] a 1 * scope_353.w_549_0 ctx) -
        T + reduceMatrix modulus_0 8 1 1 es ∧ CoeffBound es (25 * 8 * Bs * (L.base / 2)) ∧
      T - scope_353.w_553_0 ctx = reduceMatrix modulus_0 8 1 1 M ∧ CoeffBound M 4 := by
  obtain ⟨δ, hR⟩ := hchain
  rw [smudge_target] at hR
  exact smudgeout_353 ctx hbody hL hexact hm hG _ (readout_digits δ).1 (readout_digits δ).2 hR

/-- The fresh-noise term of decoder `scope_353` from its fresh-noise chain. -/
theorem freshnoise_353 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 i_2 : Nat}
    (ctx : scope_353.Ctx backend hashModel params i_0 i_1 i_2) {outputs : ExactMatrix modulus_0 8 1 1}
    (hbody : scope_353.body backend hashModel params i_0 i_1 i_2 ctx.inputs outputs ctx.witness)
    (hp : i_2 < 5)
    {L : MxxRuntime.RegularLayout modulus_0} (hL : backend.regularLayout modulus_0 8 = some L)
    (hexact : L.droppedModuli = 0) {G : ExactMatrix modulus_0 8 1 25} (hG : gadgetMatrixRuns backend 4096 25 G)
    (T : Fin 8 → ErrorPoly 8) {sm tp : ErrorPoly 8} {B : Nat}
    (hchain : ∃ z : Fin 8 → Nat, Rel sm ![![scope_353.w_317_0 ctx, scope_353.w_317_1 ctx],
        ![scope_353.w_317_2 ctx, scope_353.w_317_3 ctx]]
      (∑ m : Fin 8, fun j ↦ reducePoly modulus_0 8 (lutVal T (z m) * Xe (m : Nat) * unitPair tp j) • G)
      ![scope_353.w_317_4 ctx, scope_353.w_317_5 ctx] B) :
    ∃ z : Fin 8 → Nat, ∃ e : ErrorMatrix 8 1 1, CoeffBound e (25 * 8 * (25 * 8 * B * 2048) * 2048) ∧
      scope_353.w_326_0 ctx = maskPart (reducePoly modulus_0 8 sm)
        (fun k ↦ ![![scope_353.w_317_0 ctx, scope_353.w_317_1 ctx], ![scope_353.w_317_2 ctx, scope_353.w_317_3 ctx]] k 1 *
          scope_353.w_321_0 ctx * scope_353.w_325_0 ctx) -
        (((stepQq i_2 : Nat) : Int) : ExactPoly modulus_0 8) •
          reduceMatrix modulus_0 8 1 1 (fun _ _ ↦ ∑ m : Fin 8, lutVal T (z m) * Xe (m : Nat)) +
        reduceMatrix modulus_0 8 1 1 e := by
  obtain ⟨z, hR⟩ := hchain
  rw [fresh_target] at hR
  exact ⟨z, freshout_353 ctx hbody hp hL hexact hG hR⟩

end Stage_evaluate
