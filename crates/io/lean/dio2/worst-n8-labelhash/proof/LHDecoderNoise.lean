import LHNoiseStep
import LHDecoderStep

/-!
# A refresh-step decoder's CRT term from its noise chains

`decoder<D>` with its fresh-noise and smudge terms supplied by the decoder's PRF chains
(`freshnoise_<D>`, `smudgenoise_<D>`): the fresh error is `σ = Σ_k lutVal T (z_k) X^k` for the CBD
chain's PRF values `z`.
-/

set_option autoImplicit false
set_option maxHeartbeats 4000000

namespace Stage_evaluate

open Mxx.Primitives MxxRuntime MxxExponentLut LHProof Mxx.ExponentLut.Refresh
open RefreshTopProof RefreshTopProof.GenFinal GenDecode RefreshTopProof.Gen
open scoped BigOperators

/-- The CRT term of decoder `scope_97` from its noise chains. -/
theorem decodernoise97 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 i_2 i_3 i_4 : Nat}
    (ctx : scope_97.Ctx backend hashModel params i_0 i_1 i_2 i_3 i_4) {outputs : ExactMatrix modulus_0 8 1 1}
    (hbody : scope_97.body backend hashModel params i_0 i_1 i_2 i_3 i_4 ctx.inputs outputs ctx.witness)
    (hi3 : i_3 < 25) (hi4 : i_4 < 5)
    {L : MxxRuntime.RegularLayout modulus_0} (hL : backend.regularLayout modulus_0 8 = some L)
    (hLx : L.droppedModuli = 0) (hm : 1 * L.digitCount = 25)
    {G : ExactMatrix modulus_0 8 1 25} (hG : gadgetMatrixRuns backend 4096 25 G)
    {sm tp : ErrorPoly 8} {β : ExactPoly modulus_0 8} {x : ErrorPoly 8}
    {Kg K₁ Kx : Fin 2 → ExactMatrix modulus_0 8 1 25}
    {eg e₁ ex : ErrorMatrix 8 1 25} {Beg Be1 Bex : Nat}
    (heg : CoeffBound eg Beg) (he1 : CoeffBound e₁ Be1) (hex : CoeffBound ex Bex)
    (hg : scope_97.w_8_0 ctx = maskPart (reducePoly modulus_0 8 sm) Kg - β • scope_97.w_17_0 ctx +
      reduceMatrix modulus_0 8 1 25 eg)
    (hc₁ : scope_97.w_9_0 ctx = maskPart (reducePoly modulus_0 8 sm) K₁ - scope_97.w_17_0 ctx +
      reduceMatrix modulus_0 8 1 25 e₁)
    (hcx : scope_97.w_16_0 ctx = maskPart (reducePoly modulus_0 8 sm) Kx -
      reducePoly modulus_0 8 x • scope_97.w_18_0 ctx + reduceMatrix modulus_0 8 1 25 ex)
    {Bk : Fin 2 → ExactMatrix modulus_0 8 1 54} {eb : ErrorMatrix 8 1 54} {Beb : Nat}
    (hb : scope_97.w_0_0 ctx = maskPart (reducePoly modulus_0 8 sm) Bk + reduceMatrix modulus_0 8 1 54 eb)
    (heb : CoeffBound eb Beb)
    {Pd : ErrorMatrix 8 54 1} {BP : Nat}
    (hP : scope_97.w_5_0 ctx = reduceMatrix modulus_0 8 54 1 Pd) (hPd : CoeffBound Pd BP)
    (hpre : ∀ k', Bk k' * scope_97.w_5_0 ctx =
      (Kg k' * topRows (scope_97.w_14_0 ctx) + K₁ k' * bottomRows (scope_97.w_14_0 ctx) -
        Kx k' * scope_97.w_24_0 ctx) +
      ![![scope_97.w_317_0 ctx, scope_97.w_317_1 ctx], ![scope_97.w_317_2 ctx, scope_97.w_317_3 ctx]] k' 1 *
        scope_97.w_321_0 ctx * scope_97.w_325_0 ctx +
      ![![scope_97.w_544_0 ctx, scope_97.w_544_1 ctx], ![scope_97.w_544_2 ctx, scope_97.w_544_3 ctx]] k' 1 *
        scope_97.w_549_0 ctx)
    (T : Fin 8 → ErrorPoly 8) {Bc Bs : Nat}
    (hcbd : ∃ z : Fin 8 → Nat, Rel sm ![![scope_97.w_317_0 ctx, scope_97.w_317_1 ctx],
        ![scope_97.w_317_2 ctx, scope_97.w_317_3 ctx]]
      (∑ m : Fin 8, fun j ↦ reducePoly modulus_0 8 (lutVal T (z m) * Xe (m : Nat) * unitPair tp j) • G)
      ![scope_97.w_317_4 ctx, scope_97.w_317_5 ctx] Bc)
    (hsmudge : ∃ δ : Fin 8 → Nat, Rel sm ![![scope_97.w_544_0 ctx, scope_97.w_544_1 ctx],
        ![scope_97.w_544_2 ctx, scope_97.w_544_3 ctx]]
      (∑ m : Fin 8, fun j ↦ reducePoly modulus_0 8 (lutVal readoutT (δ m) * Xe (m : Nat) * unitPair tp j) • G)
      ![scope_97.w_544_4 ctx, scope_97.w_544_5 ctx] Bs)
    (hnoise : 2 * (54 * 8 * Beb * BP + (25 * 8 * Beg * 2048 + 25 * 8 * Be1 * 2048 + 25 * 8 * Bex * 2048) +
      25 * 8 * (25 * 8 * Bc * 2048) * 2048 + 25 * 8 * Bs * (L.base / 2) + 4) < stepQq i_4) :
    ∃ z : Fin 8 → Nat, TermOf (stepPrime i_4) (stepK i_4) (scope_97.w_556_0 ctx)
      (β • rowOf (scope_97.w_11_0 ctx) 0 + rowOf (scope_97.w_11_0 ctx) 1 -
        reducePoly modulus_0 8 (((stepk i_4 : Int) : ErrorPoly 8) * x) • colOf (scope_97.w_18_0 ctx) ⟨i_3, hi3⟩ +
        reduceMatrix modulus_0 8 1 1 (fun _ _ ↦ ∑ m : Fin 8, lutVal T (z m) * Xe (m : Nat))) := by
  obtain ⟨z, ef, hef, hf⟩ := freshnoise_97 ctx hbody hi4 hL hLx hG T hcbd
  obtain ⟨Tsm, es, M, hs, hes, hTH, hM⟩ := smudgenoise_97 ctx hbody hL hLx hm hG hsmudge
  exact ⟨z, decoder97 ctx hbody hi3 hi4 hL hLx heg he1 hex hg hc₁ hcx hb heb hP hPd hpre hf hef hs hes hTH hM
    hnoise⟩

/-- The CRT term of decoder `scope_98` from its noise chains. -/
theorem decodernoise98 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 i_2 i_3 i_4 : Nat}
    (ctx : scope_98.Ctx backend hashModel params i_0 i_1 i_2 i_3 i_4) {outputs : ExactMatrix modulus_0 8 1 1}
    (hbody : scope_98.body backend hashModel params i_0 i_1 i_2 i_3 i_4 ctx.inputs outputs ctx.witness)
    (hi3 : i_3 < 25) (hi4 : i_4 < 5)
    {L : MxxRuntime.RegularLayout modulus_0} (hL : backend.regularLayout modulus_0 8 = some L)
    (hLx : L.droppedModuli = 0) (hm : 1 * L.digitCount = 25)
    {G : ExactMatrix modulus_0 8 1 25} (hG : gadgetMatrixRuns backend 4096 25 G)
    {sm tp : ErrorPoly 8} {β : ExactPoly modulus_0 8} {x : ErrorPoly 8}
    {Kg K₁ Kx : Fin 2 → ExactMatrix modulus_0 8 1 25}
    {eg e₁ ex : ErrorMatrix 8 1 25} {Beg Be1 Bex : Nat}
    (heg : CoeffBound eg Beg) (he1 : CoeffBound e₁ Be1) (hex : CoeffBound ex Bex)
    (hg : scope_98.w_8_0 ctx = maskPart (reducePoly modulus_0 8 sm) Kg - β • scope_98.w_17_0 ctx +
      reduceMatrix modulus_0 8 1 25 eg)
    (hc₁ : scope_98.w_9_0 ctx = maskPart (reducePoly modulus_0 8 sm) K₁ - scope_98.w_17_0 ctx +
      reduceMatrix modulus_0 8 1 25 e₁)
    (hcx : scope_98.w_16_0 ctx = maskPart (reducePoly modulus_0 8 sm) Kx -
      reducePoly modulus_0 8 x • scope_98.w_18_0 ctx + reduceMatrix modulus_0 8 1 25 ex)
    {Bk : Fin 2 → ExactMatrix modulus_0 8 1 54} {eb : ErrorMatrix 8 1 54} {Beb : Nat}
    (hb : scope_98.w_0_0 ctx = maskPart (reducePoly modulus_0 8 sm) Bk + reduceMatrix modulus_0 8 1 54 eb)
    (heb : CoeffBound eb Beb)
    {Pd : ErrorMatrix 8 54 1} {BP : Nat}
    (hP : scope_98.w_5_0 ctx = reduceMatrix modulus_0 8 54 1 Pd) (hPd : CoeffBound Pd BP)
    (hpre : ∀ k', Bk k' * scope_98.w_5_0 ctx =
      (Kg k' * topRows (scope_98.w_14_0 ctx) + K₁ k' * bottomRows (scope_98.w_14_0 ctx) -
        Kx k' * scope_98.w_24_0 ctx) +
      ![![scope_98.w_317_0 ctx, scope_98.w_317_1 ctx], ![scope_98.w_317_2 ctx, scope_98.w_317_3 ctx]] k' 1 *
        scope_98.w_321_0 ctx * scope_98.w_325_0 ctx +
      ![![scope_98.w_544_0 ctx, scope_98.w_544_1 ctx], ![scope_98.w_544_2 ctx, scope_98.w_544_3 ctx]] k' 1 *
        scope_98.w_549_0 ctx)
    (T : Fin 8 → ErrorPoly 8) {Bc Bs : Nat}
    (hcbd : ∃ z : Fin 8 → Nat, Rel sm ![![scope_98.w_317_0 ctx, scope_98.w_317_1 ctx],
        ![scope_98.w_317_2 ctx, scope_98.w_317_3 ctx]]
      (∑ m : Fin 8, fun j ↦ reducePoly modulus_0 8 (lutVal T (z m) * Xe (m : Nat) * unitPair tp j) • G)
      ![scope_98.w_317_4 ctx, scope_98.w_317_5 ctx] Bc)
    (hsmudge : ∃ δ : Fin 8 → Nat, Rel sm ![![scope_98.w_544_0 ctx, scope_98.w_544_1 ctx],
        ![scope_98.w_544_2 ctx, scope_98.w_544_3 ctx]]
      (∑ m : Fin 8, fun j ↦ reducePoly modulus_0 8 (lutVal readoutT (δ m) * Xe (m : Nat) * unitPair tp j) • G)
      ![scope_98.w_544_4 ctx, scope_98.w_544_5 ctx] Bs)
    (hnoise : 2 * (54 * 8 * Beb * BP + (25 * 8 * Beg * 2048 + 25 * 8 * Be1 * 2048 + 25 * 8 * Bex * 2048) +
      25 * 8 * (25 * 8 * Bc * 2048) * 2048 + 25 * 8 * Bs * (L.base / 2) + 4) < stepQq i_4) :
    ∃ z : Fin 8 → Nat, TermOf (stepPrime i_4) (stepK i_4) (scope_98.w_556_0 ctx)
      (β • rowOf (scope_98.w_11_0 ctx) 0 + rowOf (scope_98.w_11_0 ctx) 1 -
        reducePoly modulus_0 8 (((stepk i_4 : Int) : ErrorPoly 8) * x) • colOf (scope_98.w_18_0 ctx) ⟨i_3, hi3⟩ +
        reduceMatrix modulus_0 8 1 1 (fun _ _ ↦ ∑ m : Fin 8, lutVal T (z m) * Xe (m : Nat))) := by
  obtain ⟨z, ef, hef, hf⟩ := freshnoise_98 ctx hbody hi4 hL hLx hG T hcbd
  obtain ⟨Tsm, es, M, hs, hes, hTH, hM⟩ := smudgenoise_98 ctx hbody hL hLx hm hG hsmudge
  exact ⟨z, decoder98 ctx hbody hi3 hi4 hL hLx heg he1 hex hg hc₁ hcx hb heb hP hPd hpre hf hef hs hes hTH hM
    hnoise⟩

/-- The CRT term of decoder `scope_99` from its noise chains. -/
theorem decodernoise99 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 i_2 i_3 i_4 : Nat}
    (ctx : scope_99.Ctx backend hashModel params i_0 i_1 i_2 i_3 i_4) {outputs : ExactMatrix modulus_0 8 1 1}
    (hbody : scope_99.body backend hashModel params i_0 i_1 i_2 i_3 i_4 ctx.inputs outputs ctx.witness)
    (hi3 : i_3 < 25) (hi4 : i_4 < 5)
    {L : MxxRuntime.RegularLayout modulus_0} (hL : backend.regularLayout modulus_0 8 = some L)
    (hLx : L.droppedModuli = 0) (hm : 1 * L.digitCount = 25)
    {G : ExactMatrix modulus_0 8 1 25} (hG : gadgetMatrixRuns backend 4096 25 G)
    {sm tp : ErrorPoly 8} {β : ExactPoly modulus_0 8} {x : ErrorPoly 8}
    {Kg K₁ Kx : Fin 2 → ExactMatrix modulus_0 8 1 25}
    {eg e₁ ex : ErrorMatrix 8 1 25} {Beg Be1 Bex : Nat}
    (heg : CoeffBound eg Beg) (he1 : CoeffBound e₁ Be1) (hex : CoeffBound ex Bex)
    (hg : scope_99.w_8_0 ctx = maskPart (reducePoly modulus_0 8 sm) Kg - β • scope_99.w_17_0 ctx +
      reduceMatrix modulus_0 8 1 25 eg)
    (hc₁ : scope_99.w_9_0 ctx = maskPart (reducePoly modulus_0 8 sm) K₁ - scope_99.w_17_0 ctx +
      reduceMatrix modulus_0 8 1 25 e₁)
    (hcx : scope_99.w_16_0 ctx = maskPart (reducePoly modulus_0 8 sm) Kx -
      reducePoly modulus_0 8 x • scope_99.w_18_0 ctx + reduceMatrix modulus_0 8 1 25 ex)
    {Bk : Fin 2 → ExactMatrix modulus_0 8 1 54} {eb : ErrorMatrix 8 1 54} {Beb : Nat}
    (hb : scope_99.w_0_0 ctx = maskPart (reducePoly modulus_0 8 sm) Bk + reduceMatrix modulus_0 8 1 54 eb)
    (heb : CoeffBound eb Beb)
    {Pd : ErrorMatrix 8 54 1} {BP : Nat}
    (hP : scope_99.w_5_0 ctx = reduceMatrix modulus_0 8 54 1 Pd) (hPd : CoeffBound Pd BP)
    (hpre : ∀ k', Bk k' * scope_99.w_5_0 ctx =
      (Kg k' * topRows (scope_99.w_14_0 ctx) + K₁ k' * bottomRows (scope_99.w_14_0 ctx) -
        Kx k' * scope_99.w_24_0 ctx) +
      ![![scope_99.w_317_0 ctx, scope_99.w_317_1 ctx], ![scope_99.w_317_2 ctx, scope_99.w_317_3 ctx]] k' 1 *
        scope_99.w_321_0 ctx * scope_99.w_325_0 ctx +
      ![![scope_99.w_544_0 ctx, scope_99.w_544_1 ctx], ![scope_99.w_544_2 ctx, scope_99.w_544_3 ctx]] k' 1 *
        scope_99.w_549_0 ctx)
    (T : Fin 8 → ErrorPoly 8) {Bc Bs : Nat}
    (hcbd : ∃ z : Fin 8 → Nat, Rel sm ![![scope_99.w_317_0 ctx, scope_99.w_317_1 ctx],
        ![scope_99.w_317_2 ctx, scope_99.w_317_3 ctx]]
      (∑ m : Fin 8, fun j ↦ reducePoly modulus_0 8 (lutVal T (z m) * Xe (m : Nat) * unitPair tp j) • G)
      ![scope_99.w_317_4 ctx, scope_99.w_317_5 ctx] Bc)
    (hsmudge : ∃ δ : Fin 8 → Nat, Rel sm ![![scope_99.w_544_0 ctx, scope_99.w_544_1 ctx],
        ![scope_99.w_544_2 ctx, scope_99.w_544_3 ctx]]
      (∑ m : Fin 8, fun j ↦ reducePoly modulus_0 8 (lutVal readoutT (δ m) * Xe (m : Nat) * unitPair tp j) • G)
      ![scope_99.w_544_4 ctx, scope_99.w_544_5 ctx] Bs)
    (hnoise : 2 * (54 * 8 * Beb * BP + (25 * 8 * Beg * 2048 + 25 * 8 * Be1 * 2048 + 25 * 8 * Bex * 2048) +
      25 * 8 * (25 * 8 * Bc * 2048) * 2048 + 25 * 8 * Bs * (L.base / 2) + 4) < stepQq i_4) :
    ∃ z : Fin 8 → Nat, TermOf (stepPrime i_4) (stepK i_4) (scope_99.w_556_0 ctx)
      (β • rowOf (scope_99.w_11_0 ctx) 0 + rowOf (scope_99.w_11_0 ctx) 1 -
        reducePoly modulus_0 8 (((stepk i_4 : Int) : ErrorPoly 8) * x) • colOf (scope_99.w_18_0 ctx) ⟨i_3, hi3⟩ +
        reduceMatrix modulus_0 8 1 1 (fun _ _ ↦ ∑ m : Fin 8, lutVal T (z m) * Xe (m : Nat))) := by
  obtain ⟨z, ef, hef, hf⟩ := freshnoise_99 ctx hbody hi4 hL hLx hG T hcbd
  obtain ⟨Tsm, es, M, hs, hes, hTH, hM⟩ := smudgenoise_99 ctx hbody hL hLx hm hG hsmudge
  exact ⟨z, decoder99 ctx hbody hi3 hi4 hL hLx heg he1 hex hg hc₁ hcx hb heb hP hPd hpre hf hef hs hes hTH hM
    hnoise⟩

/-- The CRT term of decoder `scope_100` from its noise chains. -/
theorem decodernoise100 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 i_2 i_3 i_4 : Nat}
    (ctx : scope_100.Ctx backend hashModel params i_0 i_1 i_2 i_3 i_4) {outputs : ExactMatrix modulus_0 8 1 1}
    (hbody : scope_100.body backend hashModel params i_0 i_1 i_2 i_3 i_4 ctx.inputs outputs ctx.witness)
    (hi3 : i_3 < 25) (hi4 : i_4 < 5)
    {L : MxxRuntime.RegularLayout modulus_0} (hL : backend.regularLayout modulus_0 8 = some L)
    (hLx : L.droppedModuli = 0) (hm : 1 * L.digitCount = 25)
    {G : ExactMatrix modulus_0 8 1 25} (hG : gadgetMatrixRuns backend 4096 25 G)
    {sm tp : ErrorPoly 8} {β : ExactPoly modulus_0 8} {x : ErrorPoly 8}
    {Kg K₁ Kx : Fin 2 → ExactMatrix modulus_0 8 1 25}
    {eg e₁ ex : ErrorMatrix 8 1 25} {Beg Be1 Bex : Nat}
    (heg : CoeffBound eg Beg) (he1 : CoeffBound e₁ Be1) (hex : CoeffBound ex Bex)
    (hg : scope_100.w_8_0 ctx = maskPart (reducePoly modulus_0 8 sm) Kg - β • scope_100.w_17_0 ctx +
      reduceMatrix modulus_0 8 1 25 eg)
    (hc₁ : scope_100.w_9_0 ctx = maskPart (reducePoly modulus_0 8 sm) K₁ - scope_100.w_17_0 ctx +
      reduceMatrix modulus_0 8 1 25 e₁)
    (hcx : scope_100.w_16_0 ctx = maskPart (reducePoly modulus_0 8 sm) Kx -
      reducePoly modulus_0 8 x • scope_100.w_18_0 ctx + reduceMatrix modulus_0 8 1 25 ex)
    {Bk : Fin 2 → ExactMatrix modulus_0 8 1 54} {eb : ErrorMatrix 8 1 54} {Beb : Nat}
    (hb : scope_100.w_0_0 ctx = maskPart (reducePoly modulus_0 8 sm) Bk + reduceMatrix modulus_0 8 1 54 eb)
    (heb : CoeffBound eb Beb)
    {Pd : ErrorMatrix 8 54 1} {BP : Nat}
    (hP : scope_100.w_5_0 ctx = reduceMatrix modulus_0 8 54 1 Pd) (hPd : CoeffBound Pd BP)
    (hpre : ∀ k', Bk k' * scope_100.w_5_0 ctx =
      (Kg k' * topRows (scope_100.w_14_0 ctx) + K₁ k' * bottomRows (scope_100.w_14_0 ctx) -
        Kx k' * scope_100.w_24_0 ctx) +
      ![![scope_100.w_317_0 ctx, scope_100.w_317_1 ctx], ![scope_100.w_317_2 ctx, scope_100.w_317_3 ctx]] k' 1 *
        scope_100.w_321_0 ctx * scope_100.w_325_0 ctx +
      ![![scope_100.w_544_0 ctx, scope_100.w_544_1 ctx], ![scope_100.w_544_2 ctx, scope_100.w_544_3 ctx]] k' 1 *
        scope_100.w_549_0 ctx)
    (T : Fin 8 → ErrorPoly 8) {Bc Bs : Nat}
    (hcbd : ∃ z : Fin 8 → Nat, Rel sm ![![scope_100.w_317_0 ctx, scope_100.w_317_1 ctx],
        ![scope_100.w_317_2 ctx, scope_100.w_317_3 ctx]]
      (∑ m : Fin 8, fun j ↦ reducePoly modulus_0 8 (lutVal T (z m) * Xe (m : Nat) * unitPair tp j) • G)
      ![scope_100.w_317_4 ctx, scope_100.w_317_5 ctx] Bc)
    (hsmudge : ∃ δ : Fin 8 → Nat, Rel sm ![![scope_100.w_544_0 ctx, scope_100.w_544_1 ctx],
        ![scope_100.w_544_2 ctx, scope_100.w_544_3 ctx]]
      (∑ m : Fin 8, fun j ↦ reducePoly modulus_0 8 (lutVal readoutT (δ m) * Xe (m : Nat) * unitPair tp j) • G)
      ![scope_100.w_544_4 ctx, scope_100.w_544_5 ctx] Bs)
    (hnoise : 2 * (54 * 8 * Beb * BP + (25 * 8 * Beg * 2048 + 25 * 8 * Be1 * 2048 + 25 * 8 * Bex * 2048) +
      25 * 8 * (25 * 8 * Bc * 2048) * 2048 + 25 * 8 * Bs * (L.base / 2) + 4) < stepQq i_4) :
    ∃ z : Fin 8 → Nat, TermOf (stepPrime i_4) (stepK i_4) (scope_100.w_556_0 ctx)
      (β • rowOf (scope_100.w_11_0 ctx) 0 + rowOf (scope_100.w_11_0 ctx) 1 -
        reducePoly modulus_0 8 (((stepk i_4 : Int) : ErrorPoly 8) * x) • colOf (scope_100.w_18_0 ctx) ⟨i_3, hi3⟩ +
        reduceMatrix modulus_0 8 1 1 (fun _ _ ↦ ∑ m : Fin 8, lutVal T (z m) * Xe (m : Nat))) := by
  obtain ⟨z, ef, hef, hf⟩ := freshnoise_100 ctx hbody hi4 hL hLx hG T hcbd
  obtain ⟨Tsm, es, M, hs, hes, hTH, hM⟩ := smudgenoise_100 ctx hbody hL hLx hm hG hsmudge
  exact ⟨z, decoder100 ctx hbody hi3 hi4 hL hLx heg he1 hex hg hc₁ hcx hb heb hP hPd hpre hf hef hs hes hTH hM
    hnoise⟩

/-- The CRT term of decoder `scope_103` from its noise chains. -/
theorem decodernoise103 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 i_2 i_3 i_4 : Nat}
    (ctx : scope_103.Ctx backend hashModel params i_0 i_1 i_2 i_3 i_4) {outputs : ExactMatrix modulus_0 8 1 1}
    (hbody : scope_103.body backend hashModel params i_0 i_1 i_2 i_3 i_4 ctx.inputs outputs ctx.witness)
    (hi3 : i_3 < 25) (hi4 : i_4 < 5)
    {L : MxxRuntime.RegularLayout modulus_0} (hL : backend.regularLayout modulus_0 8 = some L)
    (hLx : L.droppedModuli = 0) (hm : 1 * L.digitCount = 25)
    {G : ExactMatrix modulus_0 8 1 25} (hG : gadgetMatrixRuns backend 4096 25 G)
    {sm tp : ErrorPoly 8} {β : ExactPoly modulus_0 8} {x : ErrorPoly 8}
    {Kg K₁ Kx : Fin 2 → ExactMatrix modulus_0 8 1 25}
    {eg e₁ ex : ErrorMatrix 8 1 25} {Beg Be1 Bex : Nat}
    (heg : CoeffBound eg Beg) (he1 : CoeffBound e₁ Be1) (hex : CoeffBound ex Bex)
    (hg : scope_103.w_8_0 ctx = maskPart (reducePoly modulus_0 8 sm) Kg - β • scope_103.w_17_0 ctx +
      reduceMatrix modulus_0 8 1 25 eg)
    (hc₁ : scope_103.w_9_0 ctx = maskPart (reducePoly modulus_0 8 sm) K₁ - scope_103.w_17_0 ctx +
      reduceMatrix modulus_0 8 1 25 e₁)
    (hcx : scope_103.w_16_0 ctx = maskPart (reducePoly modulus_0 8 sm) Kx -
      reducePoly modulus_0 8 x • scope_103.w_18_0 ctx + reduceMatrix modulus_0 8 1 25 ex)
    {Bk : Fin 2 → ExactMatrix modulus_0 8 1 54} {eb : ErrorMatrix 8 1 54} {Beb : Nat}
    (hb : scope_103.w_0_0 ctx = maskPart (reducePoly modulus_0 8 sm) Bk + reduceMatrix modulus_0 8 1 54 eb)
    (heb : CoeffBound eb Beb)
    {Pd : ErrorMatrix 8 54 1} {BP : Nat}
    (hP : scope_103.w_5_0 ctx = reduceMatrix modulus_0 8 54 1 Pd) (hPd : CoeffBound Pd BP)
    (hpre : ∀ k', Bk k' * scope_103.w_5_0 ctx =
      (Kg k' * topRows (scope_103.w_14_0 ctx) + K₁ k' * bottomRows (scope_103.w_14_0 ctx) -
        Kx k' * scope_103.w_24_0 ctx) +
      ![![scope_103.w_317_0 ctx, scope_103.w_317_1 ctx], ![scope_103.w_317_2 ctx, scope_103.w_317_3 ctx]] k' 1 *
        scope_103.w_321_0 ctx * scope_103.w_325_0 ctx +
      ![![scope_103.w_544_0 ctx, scope_103.w_544_1 ctx], ![scope_103.w_544_2 ctx, scope_103.w_544_3 ctx]] k' 1 *
        scope_103.w_549_0 ctx)
    (T : Fin 8 → ErrorPoly 8) {Bc Bs : Nat}
    (hcbd : ∃ z : Fin 8 → Nat, Rel sm ![![scope_103.w_317_0 ctx, scope_103.w_317_1 ctx],
        ![scope_103.w_317_2 ctx, scope_103.w_317_3 ctx]]
      (∑ m : Fin 8, fun j ↦ reducePoly modulus_0 8 (lutVal T (z m) * Xe (m : Nat) * unitPair tp j) • G)
      ![scope_103.w_317_4 ctx, scope_103.w_317_5 ctx] Bc)
    (hsmudge : ∃ δ : Fin 8 → Nat, Rel sm ![![scope_103.w_544_0 ctx, scope_103.w_544_1 ctx],
        ![scope_103.w_544_2 ctx, scope_103.w_544_3 ctx]]
      (∑ m : Fin 8, fun j ↦ reducePoly modulus_0 8 (lutVal readoutT (δ m) * Xe (m : Nat) * unitPair tp j) • G)
      ![scope_103.w_544_4 ctx, scope_103.w_544_5 ctx] Bs)
    (hnoise : 2 * (54 * 8 * Beb * BP + (25 * 8 * Beg * 2048 + 25 * 8 * Be1 * 2048 + 25 * 8 * Bex * 2048) +
      25 * 8 * (25 * 8 * Bc * 2048) * 2048 + 25 * 8 * Bs * (L.base / 2) + 4) < stepQq i_4) :
    ∃ z : Fin 8 → Nat, TermOf (stepPrime i_4) (stepK i_4) (scope_103.w_556_0 ctx)
      (β • rowOf (scope_103.w_11_0 ctx) 0 + rowOf (scope_103.w_11_0 ctx) 1 -
        reducePoly modulus_0 8 (((stepk i_4 : Int) : ErrorPoly 8) * x) • colOf (scope_103.w_18_0 ctx) ⟨i_3, hi3⟩ +
        reduceMatrix modulus_0 8 1 1 (fun _ _ ↦ ∑ m : Fin 8, lutVal T (z m) * Xe (m : Nat))) := by
  obtain ⟨z, ef, hef, hf⟩ := freshnoise_103 ctx hbody hi4 hL hLx hG T hcbd
  obtain ⟨Tsm, es, M, hs, hes, hTH, hM⟩ := smudgenoise_103 ctx hbody hL hLx hm hG hsmudge
  exact ⟨z, decoder103 ctx hbody hi3 hi4 hL hLx heg he1 hex hg hc₁ hcx hb heb hP hPd hpre hf hef hs hes hTH hM
    hnoise⟩

/-- The CRT term of decoder `scope_104` from its noise chains. -/
theorem decodernoise104 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 i_2 i_3 i_4 : Nat}
    (ctx : scope_104.Ctx backend hashModel params i_0 i_1 i_2 i_3 i_4) {outputs : ExactMatrix modulus_0 8 1 1}
    (hbody : scope_104.body backend hashModel params i_0 i_1 i_2 i_3 i_4 ctx.inputs outputs ctx.witness)
    (hi3 : i_3 < 25) (hi4 : i_4 < 5)
    {L : MxxRuntime.RegularLayout modulus_0} (hL : backend.regularLayout modulus_0 8 = some L)
    (hLx : L.droppedModuli = 0) (hm : 1 * L.digitCount = 25)
    {G : ExactMatrix modulus_0 8 1 25} (hG : gadgetMatrixRuns backend 4096 25 G)
    {sm tp : ErrorPoly 8} {β : ExactPoly modulus_0 8} {x : ErrorPoly 8}
    {Kg K₁ Kx : Fin 2 → ExactMatrix modulus_0 8 1 25}
    {eg e₁ ex : ErrorMatrix 8 1 25} {Beg Be1 Bex : Nat}
    (heg : CoeffBound eg Beg) (he1 : CoeffBound e₁ Be1) (hex : CoeffBound ex Bex)
    (hg : scope_104.w_8_0 ctx = maskPart (reducePoly modulus_0 8 sm) Kg - β • scope_104.w_17_0 ctx +
      reduceMatrix modulus_0 8 1 25 eg)
    (hc₁ : scope_104.w_9_0 ctx = maskPart (reducePoly modulus_0 8 sm) K₁ - scope_104.w_17_0 ctx +
      reduceMatrix modulus_0 8 1 25 e₁)
    (hcx : scope_104.w_16_0 ctx = maskPart (reducePoly modulus_0 8 sm) Kx -
      reducePoly modulus_0 8 x • scope_104.w_18_0 ctx + reduceMatrix modulus_0 8 1 25 ex)
    {Bk : Fin 2 → ExactMatrix modulus_0 8 1 54} {eb : ErrorMatrix 8 1 54} {Beb : Nat}
    (hb : scope_104.w_0_0 ctx = maskPart (reducePoly modulus_0 8 sm) Bk + reduceMatrix modulus_0 8 1 54 eb)
    (heb : CoeffBound eb Beb)
    {Pd : ErrorMatrix 8 54 1} {BP : Nat}
    (hP : scope_104.w_5_0 ctx = reduceMatrix modulus_0 8 54 1 Pd) (hPd : CoeffBound Pd BP)
    (hpre : ∀ k', Bk k' * scope_104.w_5_0 ctx =
      (Kg k' * topRows (scope_104.w_14_0 ctx) + K₁ k' * bottomRows (scope_104.w_14_0 ctx) -
        Kx k' * scope_104.w_24_0 ctx) +
      ![![scope_104.w_317_0 ctx, scope_104.w_317_1 ctx], ![scope_104.w_317_2 ctx, scope_104.w_317_3 ctx]] k' 1 *
        scope_104.w_321_0 ctx * scope_104.w_325_0 ctx +
      ![![scope_104.w_544_0 ctx, scope_104.w_544_1 ctx], ![scope_104.w_544_2 ctx, scope_104.w_544_3 ctx]] k' 1 *
        scope_104.w_549_0 ctx)
    (T : Fin 8 → ErrorPoly 8) {Bc Bs : Nat}
    (hcbd : ∃ z : Fin 8 → Nat, Rel sm ![![scope_104.w_317_0 ctx, scope_104.w_317_1 ctx],
        ![scope_104.w_317_2 ctx, scope_104.w_317_3 ctx]]
      (∑ m : Fin 8, fun j ↦ reducePoly modulus_0 8 (lutVal T (z m) * Xe (m : Nat) * unitPair tp j) • G)
      ![scope_104.w_317_4 ctx, scope_104.w_317_5 ctx] Bc)
    (hsmudge : ∃ δ : Fin 8 → Nat, Rel sm ![![scope_104.w_544_0 ctx, scope_104.w_544_1 ctx],
        ![scope_104.w_544_2 ctx, scope_104.w_544_3 ctx]]
      (∑ m : Fin 8, fun j ↦ reducePoly modulus_0 8 (lutVal readoutT (δ m) * Xe (m : Nat) * unitPair tp j) • G)
      ![scope_104.w_544_4 ctx, scope_104.w_544_5 ctx] Bs)
    (hnoise : 2 * (54 * 8 * Beb * BP + (25 * 8 * Beg * 2048 + 25 * 8 * Be1 * 2048 + 25 * 8 * Bex * 2048) +
      25 * 8 * (25 * 8 * Bc * 2048) * 2048 + 25 * 8 * Bs * (L.base / 2) + 4) < stepQq i_4) :
    ∃ z : Fin 8 → Nat, TermOf (stepPrime i_4) (stepK i_4) (scope_104.w_556_0 ctx)
      (β • rowOf (scope_104.w_11_0 ctx) 0 + rowOf (scope_104.w_11_0 ctx) 1 -
        reducePoly modulus_0 8 (((stepk i_4 : Int) : ErrorPoly 8) * x) • colOf (scope_104.w_18_0 ctx) ⟨i_3, hi3⟩ +
        reduceMatrix modulus_0 8 1 1 (fun _ _ ↦ ∑ m : Fin 8, lutVal T (z m) * Xe (m : Nat))) := by
  obtain ⟨z, ef, hef, hf⟩ := freshnoise_104 ctx hbody hi4 hL hLx hG T hcbd
  obtain ⟨Tsm, es, M, hs, hes, hTH, hM⟩ := smudgenoise_104 ctx hbody hL hLx hm hG hsmudge
  exact ⟨z, decoder104 ctx hbody hi3 hi4 hL hLx heg he1 hex hg hc₁ hcx hb heb hP hPd hpre hf hef hs hes hTH hM
    hnoise⟩

/-- The CRT term of decoder `scope_353` from its noise chains. -/
theorem decodernoise353 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 i_2 : Nat}
    (ctx : scope_353.Ctx backend hashModel params i_0 i_1 i_2) {outputs : ExactMatrix modulus_0 8 1 1}
    (hbody : scope_353.body backend hashModel params i_0 i_1 i_2 ctx.inputs outputs ctx.witness)
    (hi3 : i_1 % 25 < 25) (hi4 : i_2 < 5)
    {L : MxxRuntime.RegularLayout modulus_0} (hL : backend.regularLayout modulus_0 8 = some L)
    (hLx : L.droppedModuli = 0) (hm : 1 * L.digitCount = 25)
    {G : ExactMatrix modulus_0 8 1 25} (hG : gadgetMatrixRuns backend 4096 25 G)
    {sm tp : ErrorPoly 8} {β : ExactPoly modulus_0 8} {x : ErrorPoly 8}
    {Kg K₁ Kx : Fin 2 → ExactMatrix modulus_0 8 1 25}
    {eg e₁ ex : ErrorMatrix 8 1 25} {Beg Be1 Bex : Nat}
    (heg : CoeffBound eg Beg) (he1 : CoeffBound e₁ Be1) (hex : CoeffBound ex Bex)
    (hg : scope_353.w_8_0 ctx = maskPart (reducePoly modulus_0 8 sm) Kg - β • scope_353.w_17_0 ctx +
      reduceMatrix modulus_0 8 1 25 eg)
    (hc₁ : scope_353.w_9_0 ctx = maskPart (reducePoly modulus_0 8 sm) K₁ - scope_353.w_17_0 ctx +
      reduceMatrix modulus_0 8 1 25 e₁)
    (hcx : scope_353.w_16_0 ctx = maskPart (reducePoly modulus_0 8 sm) Kx -
      reducePoly modulus_0 8 x • scope_353.w_18_0 ctx + reduceMatrix modulus_0 8 1 25 ex)
    {Bk : Fin 2 → ExactMatrix modulus_0 8 1 54} {eb : ErrorMatrix 8 1 54} {Beb : Nat}
    (hb : scope_353.w_0_0 ctx = maskPart (reducePoly modulus_0 8 sm) Bk + reduceMatrix modulus_0 8 1 54 eb)
    (heb : CoeffBound eb Beb)
    {Pd : ErrorMatrix 8 54 1} {BP : Nat}
    (hP : scope_353.w_5_0 ctx = reduceMatrix modulus_0 8 54 1 Pd) (hPd : CoeffBound Pd BP)
    (hpre : ∀ k', Bk k' * scope_353.w_5_0 ctx =
      (Kg k' * topRows (scope_353.w_14_0 ctx) + K₁ k' * bottomRows (scope_353.w_14_0 ctx) -
        Kx k' * scope_353.w_24_0 ctx) +
      ![![scope_353.w_317_0 ctx, scope_353.w_317_1 ctx], ![scope_353.w_317_2 ctx, scope_353.w_317_3 ctx]] k' 1 *
        scope_353.w_321_0 ctx * scope_353.w_325_0 ctx +
      ![![scope_353.w_544_0 ctx, scope_353.w_544_1 ctx], ![scope_353.w_544_2 ctx, scope_353.w_544_3 ctx]] k' 1 *
        scope_353.w_549_0 ctx)
    (T : Fin 8 → ErrorPoly 8) {Bc Bs : Nat}
    (hcbd : ∃ z : Fin 8 → Nat, Rel sm ![![scope_353.w_317_0 ctx, scope_353.w_317_1 ctx],
        ![scope_353.w_317_2 ctx, scope_353.w_317_3 ctx]]
      (∑ m : Fin 8, fun j ↦ reducePoly modulus_0 8 (lutVal T (z m) * Xe (m : Nat) * unitPair tp j) • G)
      ![scope_353.w_317_4 ctx, scope_353.w_317_5 ctx] Bc)
    (hsmudge : ∃ δ : Fin 8 → Nat, Rel sm ![![scope_353.w_544_0 ctx, scope_353.w_544_1 ctx],
        ![scope_353.w_544_2 ctx, scope_353.w_544_3 ctx]]
      (∑ m : Fin 8, fun j ↦ reducePoly modulus_0 8 (lutVal readoutT (δ m) * Xe (m : Nat) * unitPair tp j) • G)
      ![scope_353.w_544_4 ctx, scope_353.w_544_5 ctx] Bs)
    (hnoise : 2 * (54 * 8 * Beb * BP + (25 * 8 * Beg * 2048 + 25 * 8 * Be1 * 2048 + 25 * 8 * Bex * 2048) +
      25 * 8 * (25 * 8 * Bc * 2048) * 2048 + 25 * 8 * Bs * (L.base / 2) + 4) < stepQq i_2) :
    ∃ z : Fin 8 → Nat, TermOf (stepPrime i_2) (stepK i_2) (scope_353.w_556_0 ctx)
      (β • rowOf (scope_353.w_11_0 ctx) 0 + rowOf (scope_353.w_11_0 ctx) 1 -
        reducePoly modulus_0 8 (((stepk i_2 : Int) : ErrorPoly 8) * x) • colOf (scope_353.w_18_0 ctx) ⟨i_1 % 25, hi3⟩ +
        reduceMatrix modulus_0 8 1 1 (fun _ _ ↦ ∑ m : Fin 8, lutVal T (z m) * Xe (m : Nat))) := by
  obtain ⟨z, ef, hef, hf⟩ := freshnoise_353 ctx hbody hi4 hL hLx hG T hcbd
  obtain ⟨Tsm, es, M, hs, hes, hTH, hM⟩ := smudgenoise_353 ctx hbody hL hLx hm hG hsmudge
  exact ⟨z, decoder353 ctx hbody hi3 hi4 hL hLx heg he1 hex hg hc₁ hcx hb heb hP hPd hpre hf hef hs hes hTH hM
    hnoise⟩

end Stage_evaluate
