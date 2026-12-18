import LHDecPre
import LHDecoderStep
import LHNoiseStep

/-!
# One CRT prime of a refresh decoder

`decterm_98`: the state decoder `scope_98` for column `i_3` and prime `i_4` outputs the CRT term of
`β A'₀ + A'₁ - x G'_col + E`, with the fresh error `E = Σ_m T(z m) X^m` explicit (the fresh chain
in its deterministic form), the preimage relation from the obfuscation (`decpre_98`) and the
smudge from the smudge chain. The comb rows' forms and the hint are hypotheses.
-/

set_option maxHeartbeats 4000000
set_option autoImplicit false

namespace LHProof

open Mxx.Primitives MxxRuntime MxxExponentLut Mxx.ExponentLut.Refresh Stage_evaluate RefreshTopProof
  RefreshTopProof.GenFinal GenDecode RefreshTopProof.Gen

/-- **One prime of the state decoder** (`scope_98`). -/
theorem decterm_98 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {pe : Stage_evaluate.Params} {po : Stage_obfuscate.Params} {e_0 e_1 e_2 e_3 e_4 i_0 i_1 : Nat}
    (ce : scope_98.Ctx backend hashModel pe e_0 e_1 e_2 e_3 e_4) {oe : ExactMatrix modulus_0 8 1 1}
    (hbe : scope_98.body backend hashModel pe e_0 e_1 e_2 e_3 e_4 ce.inputs oe ce.witness)
    (hi3 : e_3 < 25) (hi4 : e_4 < 5)
    {L : MxxRuntime.RegularLayout modulus_0} (hL : backend.regularLayout modulus_0 8 = some L)
    (hexact : L.droppedModuli = 0) (hm : 1 * L.digitCount = 25)
    {G : ExactMatrix modulus_0 8 1 25} (hG : gadgetMatrixRuns backend 4096 25 G)
    -- the obfuscation's preprocessing lane and the agreements
    (co : Stage_obfuscate.parallel_parallel_generatedRoot_100_181.Ctx backend hashModel po i_0 i_1)
    {oo : ExactMatrix Stage_obfuscate.modulus_0 8 54 1}
    (hbo : Stage_obfuscate.parallel_parallel_generatedRoot_100_181.body backend hashModel po i_0 i_1
      co.inputs oo co.witness)
    {A : ExactMatrix Stage_obfuscate.modulus_0 8 2 54}
    {Tr : TrapdoorValue (ExactMatrix Stage_obfuscate.modulus_0 8 2 54) Unit}
    {sigma : Rat} {base digits cutoff : Int} (htd : trapdoorSample backend sigma base digits cutoff A Tr)
    (hA : co.inputs.1 0 = A) (hT : co.inputs.2.1 0 = Tr)
    (hP : scope_98.w_5_0 ce = Stage_obfuscate.parallel_parallel_generatedRoot_100_181.w_255_0 co)
    (h14 : scope_98.w_14_0 ce = Stage_obfuscate.parallel_parallel_generatedRoot_100_181.w_31_0 co)
    (h24 : scope_98.w_24_0 ce = Stage_obfuscate.parallel_parallel_generatedRoot_100_181.w_43_0 co)
    (h321 : scope_98.w_321_0 ce = Stage_obfuscate.parallel_parallel_generatedRoot_100_181.w_141_0 co)
    (h325 : scope_98.w_325_0 ce = Stage_obfuscate.parallel_parallel_generatedRoot_100_181.w_145_0 co)
    (h549 : scope_98.w_549_0 ce = Stage_obfuscate.parallel_parallel_generatedRoot_100_181.w_237_0 co)
    (h317 : ![![scope_98.w_317_0 ce, scope_98.w_317_1 ce], ![scope_98.w_317_2 ce, scope_98.w_317_3 ce]] =
      ![![Stage_obfuscate.parallel_parallel_generatedRoot_100_181.w_137_0 co,
          Stage_obfuscate.parallel_parallel_generatedRoot_100_181.w_137_1 co],
        ![Stage_obfuscate.parallel_parallel_generatedRoot_100_181.w_137_2 co,
          Stage_obfuscate.parallel_parallel_generatedRoot_100_181.w_137_3 co]])
    (h544 : ![![scope_98.w_544_0 ce, scope_98.w_544_1 ce], ![scope_98.w_544_2 ce, scope_98.w_544_3 ce]] =
      ![![Stage_obfuscate.parallel_parallel_generatedRoot_100_181.w_232_0 co,
          Stage_obfuscate.parallel_parallel_generatedRoot_100_181.w_232_1 co],
        ![Stage_obfuscate.parallel_parallel_generatedRoot_100_181.w_232_2 co,
          Stage_obfuscate.parallel_parallel_generatedRoot_100_181.w_232_3 co]])
    -- the comb rows and the hint
    {s β : ExactPoly modulus_0 8} {x : ErrorPoly 8} {sm tp : ErrorPoly 8}
    (hs : s = reducePoly modulus_0 8 sm)
    {eg e₁ ex : ErrorMatrix 8 1 25} {Beg Be1 Bex : Nat}
    (heg : CoeffBound eg Beg) (he1 : CoeffBound e₁ Be1) (hex : CoeffBound ex Bex)
    (hg : scope_98.w_8_0 ce = maskPart s
        ![Stage_obfuscate.parallel_parallel_generatedRoot_100_181.w_4_0 co,
          Stage_obfuscate.parallel_parallel_generatedRoot_100_181.w_240_0 co] -
      β • scope_98.w_17_0 ce + reduceMatrix modulus_0 8 1 25 eg)
    (hc₁ : scope_98.w_9_0 ce = maskPart s
        ![Stage_obfuscate.parallel_parallel_generatedRoot_100_181.w_6_0 co,
          Stage_obfuscate.parallel_parallel_generatedRoot_100_181.w_241_0 co] -
      scope_98.w_17_0 ce + reduceMatrix modulus_0 8 1 25 e₁)
    (hcx : scope_98.w_16_0 ce = maskPart s
        ![Stage_obfuscate.parallel_parallel_generatedRoot_100_181.w_35_0 co,
          Stage_obfuscate.parallel_parallel_generatedRoot_100_181.w_246_0 co] -
      reducePoly modulus_0 8 x • scope_98.w_18_0 ce + reduceMatrix modulus_0 8 1 25 ex)
    {eb : ErrorMatrix 8 1 54} {Beb : Nat}
    (hb : scope_98.w_0_0 ce = maskPart s (anchorRow A) + reduceMatrix modulus_0 8 1 54 eb)
    (heb : CoeffBound eb Beb)
    -- the fresh chain (deterministic) and the smudge chain
    (T : Fin 8 → ErrorPoly 8) (zf : Fin 8 → Nat) {Bf0 : Nat}
    (hfresh : Rel sm ![![scope_98.w_317_0 ce, scope_98.w_317_1 ce], ![scope_98.w_317_2 ce, scope_98.w_317_3 ce]]
      (∑ m : Fin 8, fun j ↦ reducePoly modulus_0 8 (Stage_evaluate.lutVal T (zf m) * Xe (m : Nat) * unitPair tp j) • G)
      ![scope_98.w_317_4 ce, scope_98.w_317_5 ce] Bf0)
    {Bs0 : Nat}
    (hsmudge : ∃ δ : Fin 8 → Nat, Rel sm ![![scope_98.w_544_0 ce, scope_98.w_544_1 ce],
        ![scope_98.w_544_2 ce, scope_98.w_544_3 ce]]
      (∑ m : Fin 8, fun j ↦ reducePoly modulus_0 8 (Stage_evaluate.lutVal readoutT (δ m) * Xe (m : Nat) * unitPair tp j) • G)
      ![scope_98.w_544_4 ce, scope_98.w_544_5 ce] Bs0)
    (hnoise : 2 * (54 * 8 * Beb * 22011706 + (25 * 8 * Beg * 2048 + 25 * 8 * Be1 * 2048 + 25 * 8 * Bex * 2048) +
      25 * 8 * (25 * 8 * Bf0 * 2048) * 2048 + 25 * 8 * Bs0 * (L.base / 2) + 4) < stepQq e_4) :
    TermOf (stepPrime e_4) (stepK e_4) (scope_98.w_556_0 ce)
      (β • MxxExponentLut.rowOf (scope_98.w_11_0 ce) 0 + MxxExponentLut.rowOf (scope_98.w_11_0 ce) 1 -
        reducePoly modulus_0 8 x • RefreshTopProof.Gen.colOf (scope_98.w_18_0 ce) ⟨e_3, hi3⟩ +
        reduceMatrix modulus_0 8 1 1 (fun _ _ ↦ ∑ m : Fin 8, Stage_evaluate.lutVal T (zf m) * Xe (m : Nat))) := by
  obtain ⟨Pd, hPd, hPb, hpre⟩ := decpre_98 ce co hbo htd hA hT hP h14 h24 h321 h325 h549 h317 h544
  rw [fresh_target] at hfresh
  obtain ⟨ef, hef, hf⟩ := freshout_98 ce hbe hi4 hL hexact hG hfresh
  obtain ⟨Tsm, es, M, hsm, hes, hTH, hM⟩ := smudgenoise_98 ce hbe hL hexact hm hG hsmudge
  subst hs
  refine decoder98_v ce hbe hi3 hi4 ?_
  exact decoder98 ce hbe hi3 hi4 hL hexact heg he1 hex hg hc₁ hcx hb heb hPd hPb
    (Kf := fun k ↦ ![![scope_98.w_317_0 ce, scope_98.w_317_1 ce], ![scope_98.w_317_2 ce, scope_98.w_317_3 ce]] k 1 *
      scope_98.w_321_0 ce * scope_98.w_325_0 ce)
    (Ks := fun a ↦ ![![scope_98.w_544_0 ce, scope_98.w_544_1 ce], ![scope_98.w_544_2 ce, scope_98.w_544_3 ce]] a 1 *
      scope_98.w_549_0 ce)
    (fun k' ↦ hpre k') hf hef hsm hes hTH hM hnoise/-- **One prime of decoder** `scope_97`. -/
theorem decterm_97 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {pe : Stage_evaluate.Params} {po : Stage_obfuscate.Params} {e_0 e_1 e_2 e_3 e_4 i_0 i_1 : Nat}
    (ce : scope_97.Ctx backend hashModel pe e_0 e_1 e_2 e_3 e_4) {oe : ExactMatrix modulus_0 8 1 1}
    (hbe : scope_97.body backend hashModel pe e_0 e_1 e_2 e_3 e_4 ce.inputs oe ce.witness)
    (hi3 : e_3 < 25) (hi4 : e_4 < 5)
    {L : MxxRuntime.RegularLayout modulus_0} (hL : backend.regularLayout modulus_0 8 = some L)
    (hexact : L.droppedModuli = 0) (hm : 1 * L.digitCount = 25)
    {G : ExactMatrix modulus_0 8 1 25} (hG : gadgetMatrixRuns backend 4096 25 G)
    -- the obfuscation's preprocessing lane and the agreements
    (co : Stage_obfuscate.parallel_parallel_generatedRoot_100_132.Ctx backend hashModel po i_0 i_1)
    {oo : ExactMatrix Stage_obfuscate.modulus_0 8 54 1}
    (hbo : Stage_obfuscate.parallel_parallel_generatedRoot_100_132.body backend hashModel po i_0 i_1
      co.inputs oo co.witness)
    {A : ExactMatrix Stage_obfuscate.modulus_0 8 2 54}
    {Tr : TrapdoorValue (ExactMatrix Stage_obfuscate.modulus_0 8 2 54) Unit}
    {sigma : Rat} {base digits cutoff : Int} (htd : trapdoorSample backend sigma base digits cutoff A Tr)
    (hA : co.inputs.1 0 = A) (hT : co.inputs.2.1 0 = Tr)
    (hP : scope_97.w_5_0 ce = Stage_obfuscate.parallel_parallel_generatedRoot_100_132.w_255_0 co)
    (h14 : scope_97.w_14_0 ce = Stage_obfuscate.parallel_parallel_generatedRoot_100_132.w_31_0 co)
    (h24 : scope_97.w_24_0 ce = Stage_obfuscate.parallel_parallel_generatedRoot_100_132.w_43_0 co)
    (h321 : scope_97.w_321_0 ce = Stage_obfuscate.parallel_parallel_generatedRoot_100_132.w_141_0 co)
    (h325 : scope_97.w_325_0 ce = Stage_obfuscate.parallel_parallel_generatedRoot_100_132.w_145_0 co)
    (h549 : scope_97.w_549_0 ce = Stage_obfuscate.parallel_parallel_generatedRoot_100_132.w_237_0 co)
    (h317 : ![![scope_97.w_317_0 ce, scope_97.w_317_1 ce], ![scope_97.w_317_2 ce, scope_97.w_317_3 ce]] =
      ![![Stage_obfuscate.parallel_parallel_generatedRoot_100_132.w_137_0 co,
          Stage_obfuscate.parallel_parallel_generatedRoot_100_132.w_137_1 co],
        ![Stage_obfuscate.parallel_parallel_generatedRoot_100_132.w_137_2 co,
          Stage_obfuscate.parallel_parallel_generatedRoot_100_132.w_137_3 co]])
    (h544 : ![![scope_97.w_544_0 ce, scope_97.w_544_1 ce], ![scope_97.w_544_2 ce, scope_97.w_544_3 ce]] =
      ![![Stage_obfuscate.parallel_parallel_generatedRoot_100_132.w_232_0 co,
          Stage_obfuscate.parallel_parallel_generatedRoot_100_132.w_232_1 co],
        ![Stage_obfuscate.parallel_parallel_generatedRoot_100_132.w_232_2 co,
          Stage_obfuscate.parallel_parallel_generatedRoot_100_132.w_232_3 co]])
    -- the comb rows and the hint
    {s β : ExactPoly modulus_0 8} {x : ErrorPoly 8} {sm tp : ErrorPoly 8}
    (hs : s = reducePoly modulus_0 8 sm)
    {eg e₁ ex : ErrorMatrix 8 1 25} {Beg Be1 Bex : Nat}
    (heg : CoeffBound eg Beg) (he1 : CoeffBound e₁ Be1) (hex : CoeffBound ex Bex)
    (hg : scope_97.w_8_0 ce = maskPart s
        ![Stage_obfuscate.parallel_parallel_generatedRoot_100_132.w_4_0 co,
          Stage_obfuscate.parallel_parallel_generatedRoot_100_132.w_240_0 co] -
      β • scope_97.w_17_0 ce + reduceMatrix modulus_0 8 1 25 eg)
    (hc₁ : scope_97.w_9_0 ce = maskPart s
        ![Stage_obfuscate.parallel_parallel_generatedRoot_100_132.w_6_0 co,
          Stage_obfuscate.parallel_parallel_generatedRoot_100_132.w_241_0 co] -
      scope_97.w_17_0 ce + reduceMatrix modulus_0 8 1 25 e₁)
    (hcx : scope_97.w_16_0 ce = maskPart s
        ![Stage_obfuscate.parallel_parallel_generatedRoot_100_132.w_35_0 co,
          Stage_obfuscate.parallel_parallel_generatedRoot_100_132.w_246_0 co] -
      reducePoly modulus_0 8 x • scope_97.w_18_0 ce + reduceMatrix modulus_0 8 1 25 ex)
    {eb : ErrorMatrix 8 1 54} {Beb : Nat}
    (hb : scope_97.w_0_0 ce = maskPart s (anchorRow A) + reduceMatrix modulus_0 8 1 54 eb)
    (heb : CoeffBound eb Beb)
    -- the fresh chain (deterministic) and the smudge chain
    (T : Fin 8 → ErrorPoly 8) (zf : Fin 8 → Nat) {Bf0 : Nat}
    (hfresh : Rel sm ![![scope_97.w_317_0 ce, scope_97.w_317_1 ce], ![scope_97.w_317_2 ce, scope_97.w_317_3 ce]]
      (∑ m : Fin 8, fun j ↦ reducePoly modulus_0 8 (Stage_evaluate.lutVal T (zf m) * Xe (m : Nat) * unitPair tp j) • G)
      ![scope_97.w_317_4 ce, scope_97.w_317_5 ce] Bf0)
    {Bs0 : Nat}
    (hsmudge : ∃ δ : Fin 8 → Nat, Rel sm ![![scope_97.w_544_0 ce, scope_97.w_544_1 ce],
        ![scope_97.w_544_2 ce, scope_97.w_544_3 ce]]
      (∑ m : Fin 8, fun j ↦ reducePoly modulus_0 8 (Stage_evaluate.lutVal readoutT (δ m) * Xe (m : Nat) * unitPair tp j) • G)
      ![scope_97.w_544_4 ce, scope_97.w_544_5 ce] Bs0)
    (hnoise : 2 * (54 * 8 * Beb * 22011706 + (25 * 8 * Beg * 2048 + 25 * 8 * Be1 * 2048 + 25 * 8 * Bex * 2048) +
      25 * 8 * (25 * 8 * Bf0 * 2048) * 2048 + 25 * 8 * Bs0 * (L.base / 2) + 4) < stepQq e_4) :
    TermOf (stepPrime e_4) (stepK e_4) (scope_97.w_556_0 ce)
      (β • MxxExponentLut.rowOf (scope_97.w_11_0 ce) 0 + MxxExponentLut.rowOf (scope_97.w_11_0 ce) 1 -
        reducePoly modulus_0 8 x • RefreshTopProof.Gen.colOf (scope_97.w_18_0 ce) ⟨e_3, hi3⟩ +
        reduceMatrix modulus_0 8 1 1 (fun _ _ ↦ ∑ m : Fin 8, Stage_evaluate.lutVal T (zf m) * Xe (m : Nat))) := by
  obtain ⟨Pd, hPd, hPb, hpre⟩ := decpre_97 ce co hbo htd hA hT hP h14 h24 h321 h325 h549 h317 h544
  rw [fresh_target] at hfresh
  obtain ⟨ef, hef, hf⟩ := freshout_97 ce hbe hi4 hL hexact hG hfresh
  obtain ⟨Tsm, es, M, hsm, hes, hTH, hM⟩ := smudgenoise_97 ce hbe hL hexact hm hG hsmudge
  subst hs
  refine decoder97_v ce hbe hi3 hi4 ?_
  exact decoder97 ce hbe hi3 hi4 hL hexact heg he1 hex hg hc₁ hcx hb heb hPd hPb
    (Kf := fun k ↦ ![![scope_97.w_317_0 ce, scope_97.w_317_1 ce], ![scope_97.w_317_2 ce, scope_97.w_317_3 ce]] k 1 *
      scope_97.w_321_0 ce * scope_97.w_325_0 ce)
    (Ks := fun a ↦ ![![scope_97.w_544_0 ce, scope_97.w_544_1 ce], ![scope_97.w_544_2 ce, scope_97.w_544_3 ce]] a 1 *
      scope_97.w_549_0 ce)
    (fun k' ↦ hpre k') hf hef hsm hes hTH hM hnoise/-- **One prime of decoder** `scope_104`. -/
theorem decterm_104 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {pe : Stage_evaluate.Params} {po : Stage_obfuscate.Params} {e_0 e_1 e_2 e_3 e_4 i_0 i_1 : Nat}
    (ce : scope_104.Ctx backend hashModel pe e_0 e_1 e_2 e_3 e_4) {oe : ExactMatrix modulus_0 8 1 1}
    (hbe : scope_104.body backend hashModel pe e_0 e_1 e_2 e_3 e_4 ce.inputs oe ce.witness)
    (hi3 : e_3 < 25) (hi4 : e_4 < 5)
    {L : MxxRuntime.RegularLayout modulus_0} (hL : backend.regularLayout modulus_0 8 = some L)
    (hexact : L.droppedModuli = 0) (hm : 1 * L.digitCount = 25)
    {G : ExactMatrix modulus_0 8 1 25} (hG : gadgetMatrixRuns backend 4096 25 G)
    -- the obfuscation's preprocessing lane and the agreements
    (co : Stage_obfuscate.parallel_parallel_generatedRoot_100_134.Ctx backend hashModel po i_0 i_1)
    {oo : ExactMatrix Stage_obfuscate.modulus_0 8 54 1}
    (hbo : Stage_obfuscate.parallel_parallel_generatedRoot_100_134.body backend hashModel po i_0 i_1
      co.inputs oo co.witness)
    {A : ExactMatrix Stage_obfuscate.modulus_0 8 2 54}
    {Tr : TrapdoorValue (ExactMatrix Stage_obfuscate.modulus_0 8 2 54) Unit}
    {sigma : Rat} {base digits cutoff : Int} (htd : trapdoorSample backend sigma base digits cutoff A Tr)
    (hA : co.inputs.1 0 = A) (hT : co.inputs.2.1 0 = Tr)
    (hP : scope_104.w_5_0 ce = Stage_obfuscate.parallel_parallel_generatedRoot_100_134.w_251_0 co)
    (h14 : scope_104.w_14_0 ce = Stage_obfuscate.parallel_parallel_generatedRoot_100_134.w_31_0 co)
    (h24 : scope_104.w_24_0 ce = Stage_obfuscate.parallel_parallel_generatedRoot_100_134.w_41_0 co)
    (h321 : scope_104.w_321_0 ce = Stage_obfuscate.parallel_parallel_generatedRoot_100_134.w_139_0 co)
    (h325 : scope_104.w_325_0 ce = Stage_obfuscate.parallel_parallel_generatedRoot_100_134.w_143_0 co)
    (h549 : scope_104.w_549_0 ce = Stage_obfuscate.parallel_parallel_generatedRoot_100_134.w_235_0 co)
    (h317 : ![![scope_104.w_317_0 ce, scope_104.w_317_1 ce], ![scope_104.w_317_2 ce, scope_104.w_317_3 ce]] =
      ![![Stage_obfuscate.parallel_parallel_generatedRoot_100_134.w_135_0 co,
          Stage_obfuscate.parallel_parallel_generatedRoot_100_134.w_135_1 co],
        ![Stage_obfuscate.parallel_parallel_generatedRoot_100_134.w_135_2 co,
          Stage_obfuscate.parallel_parallel_generatedRoot_100_134.w_135_3 co]])
    (h544 : ![![scope_104.w_544_0 ce, scope_104.w_544_1 ce], ![scope_104.w_544_2 ce, scope_104.w_544_3 ce]] =
      ![![Stage_obfuscate.parallel_parallel_generatedRoot_100_134.w_230_0 co,
          Stage_obfuscate.parallel_parallel_generatedRoot_100_134.w_230_1 co],
        ![Stage_obfuscate.parallel_parallel_generatedRoot_100_134.w_230_2 co,
          Stage_obfuscate.parallel_parallel_generatedRoot_100_134.w_230_3 co]])
    -- the comb rows and the hint
    {s β : ExactPoly modulus_0 8} {x : ErrorPoly 8} {sm tp : ErrorPoly 8}
    (hs : s = reducePoly modulus_0 8 sm)
    {eg e₁ ex : ErrorMatrix 8 1 25} {Beg Be1 Bex : Nat}
    (heg : CoeffBound eg Beg) (he1 : CoeffBound e₁ Be1) (hex : CoeffBound ex Bex)
    (hg : scope_104.w_8_0 ce = maskPart s
        ![Stage_obfuscate.parallel_parallel_generatedRoot_100_134.w_4_0 co,
          Stage_obfuscate.parallel_parallel_generatedRoot_100_134.w_238_0 co] -
      β • scope_104.w_17_0 ce + reduceMatrix modulus_0 8 1 25 eg)
    (hc₁ : scope_104.w_9_0 ce = maskPart s
        ![Stage_obfuscate.parallel_parallel_generatedRoot_100_134.w_6_0 co,
          Stage_obfuscate.parallel_parallel_generatedRoot_100_134.w_239_0 co] -
      scope_104.w_17_0 ce + reduceMatrix modulus_0 8 1 25 e₁)
    (hcx : scope_104.w_16_0 ce = maskPart s
        ![Stage_obfuscate.parallel_parallel_generatedRoot_100_134.w_33_0 co,
          Stage_obfuscate.parallel_parallel_generatedRoot_100_134.w_242_0 co] -
      reducePoly modulus_0 8 x • scope_104.w_18_0 ce + reduceMatrix modulus_0 8 1 25 ex)
    {eb : ErrorMatrix 8 1 54} {Beb : Nat}
    (hb : scope_104.w_0_0 ce = maskPart s (anchorRow A) + reduceMatrix modulus_0 8 1 54 eb)
    (heb : CoeffBound eb Beb)
    -- the fresh chain (deterministic) and the smudge chain
    (T : Fin 8 → ErrorPoly 8) (zf : Fin 8 → Nat) {Bf0 : Nat}
    (hfresh : Rel sm ![![scope_104.w_317_0 ce, scope_104.w_317_1 ce], ![scope_104.w_317_2 ce, scope_104.w_317_3 ce]]
      (∑ m : Fin 8, fun j ↦ reducePoly modulus_0 8 (Stage_evaluate.lutVal T (zf m) * Xe (m : Nat) * unitPair tp j) • G)
      ![scope_104.w_317_4 ce, scope_104.w_317_5 ce] Bf0)
    {Bs0 : Nat}
    (hsmudge : ∃ δ : Fin 8 → Nat, Rel sm ![![scope_104.w_544_0 ce, scope_104.w_544_1 ce],
        ![scope_104.w_544_2 ce, scope_104.w_544_3 ce]]
      (∑ m : Fin 8, fun j ↦ reducePoly modulus_0 8 (Stage_evaluate.lutVal readoutT (δ m) * Xe (m : Nat) * unitPair tp j) • G)
      ![scope_104.w_544_4 ce, scope_104.w_544_5 ce] Bs0)
    (hnoise : 2 * (54 * 8 * Beb * 22011706 + (25 * 8 * Beg * 2048 + 25 * 8 * Be1 * 2048 + 25 * 8 * Bex * 2048) +
      25 * 8 * (25 * 8 * Bf0 * 2048) * 2048 + 25 * 8 * Bs0 * (L.base / 2) + 4) < stepQq e_4) :
    TermOf (stepPrime e_4) (stepK e_4) (scope_104.w_556_0 ce)
      (β • MxxExponentLut.rowOf (scope_104.w_11_0 ce) 0 + MxxExponentLut.rowOf (scope_104.w_11_0 ce) 1 -
        reducePoly modulus_0 8 x • RefreshTopProof.Gen.colOf (scope_104.w_18_0 ce) ⟨e_3, hi3⟩ +
        reduceMatrix modulus_0 8 1 1 (fun _ _ ↦ ∑ m : Fin 8, Stage_evaluate.lutVal T (zf m) * Xe (m : Nat))) := by
  obtain ⟨Pd, hPd, hPb, hpre⟩ := decpre_104 ce co hbo htd hA hT hP h14 h24 h321 h325 h549 h317 h544
  rw [fresh_target] at hfresh
  obtain ⟨ef, hef, hf⟩ := freshout_104 ce hbe hi4 hL hexact hG hfresh
  obtain ⟨Tsm, es, M, hsm, hes, hTH, hM⟩ := smudgenoise_104 ce hbe hL hexact hm hG hsmudge
  subst hs
  refine decoder104_v ce hbe hi3 hi4 ?_
  exact decoder104 ce hbe hi3 hi4 hL hexact heg he1 hex hg hc₁ hcx hb heb hPd hPb
    (Kf := fun k ↦ ![![scope_104.w_317_0 ce, scope_104.w_317_1 ce], ![scope_104.w_317_2 ce, scope_104.w_317_3 ce]] k 1 *
      scope_104.w_321_0 ce * scope_104.w_325_0 ce)
    (Ks := fun a ↦ ![![scope_104.w_544_0 ce, scope_104.w_544_1 ce], ![scope_104.w_544_2 ce, scope_104.w_544_3 ce]] a 1 *
      scope_104.w_549_0 ce)
    (fun k' ↦ hpre k') hf hef hsm hes hTH hM hnoise/-- **One prime of decoder** `scope_103`. -/
theorem decterm_103 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {pe : Stage_evaluate.Params} {po : Stage_obfuscate.Params} {e_0 e_1 e_2 e_3 e_4 i_0 i_1 : Nat}
    (ce : scope_103.Ctx backend hashModel pe e_0 e_1 e_2 e_3 e_4) {oe : ExactMatrix modulus_0 8 1 1}
    (hbe : scope_103.body backend hashModel pe e_0 e_1 e_2 e_3 e_4 ce.inputs oe ce.witness)
    (hi3 : e_3 < 25) (hi4 : e_4 < 5)
    {L : MxxRuntime.RegularLayout modulus_0} (hL : backend.regularLayout modulus_0 8 = some L)
    (hexact : L.droppedModuli = 0) (hm : 1 * L.digitCount = 25)
    {G : ExactMatrix modulus_0 8 1 25} (hG : gadgetMatrixRuns backend 4096 25 G)
    -- the obfuscation's preprocessing lane and the agreements
    (co : Stage_obfuscate.parallel_parallel_generatedRoot_100_195.Ctx backend hashModel po i_0 i_1)
    {oo : ExactMatrix Stage_obfuscate.modulus_0 8 54 1}
    (hbo : Stage_obfuscate.parallel_parallel_generatedRoot_100_195.body backend hashModel po i_0 i_1
      co.inputs oo co.witness)
    {A : ExactMatrix Stage_obfuscate.modulus_0 8 2 54}
    {Tr : TrapdoorValue (ExactMatrix Stage_obfuscate.modulus_0 8 2 54) Unit}
    {sigma : Rat} {base digits cutoff : Int} (htd : trapdoorSample backend sigma base digits cutoff A Tr)
    (hA : co.inputs.1 0 = A) (hT : co.inputs.2.1 0 = Tr)
    (hP : scope_103.w_5_0 ce = Stage_obfuscate.parallel_parallel_generatedRoot_100_195.w_269_0 co)
    (h14 : scope_103.w_14_0 ce = Stage_obfuscate.parallel_parallel_generatedRoot_100_195.w_32_0 co)
    (h24 : scope_103.w_24_0 ce = Stage_obfuscate.parallel_parallel_generatedRoot_100_195.w_58_0 co)
    (h321 : scope_103.w_321_0 ce = Stage_obfuscate.parallel_parallel_generatedRoot_100_195.w_156_0 co)
    (h325 : scope_103.w_325_0 ce = Stage_obfuscate.parallel_parallel_generatedRoot_100_195.w_160_0 co)
    (h549 : scope_103.w_549_0 ce = Stage_obfuscate.parallel_parallel_generatedRoot_100_195.w_252_0 co)
    (h317 : ![![scope_103.w_317_0 ce, scope_103.w_317_1 ce], ![scope_103.w_317_2 ce, scope_103.w_317_3 ce]] =
      ![![Stage_obfuscate.parallel_parallel_generatedRoot_100_195.w_152_0 co,
          Stage_obfuscate.parallel_parallel_generatedRoot_100_195.w_152_1 co],
        ![Stage_obfuscate.parallel_parallel_generatedRoot_100_195.w_152_2 co,
          Stage_obfuscate.parallel_parallel_generatedRoot_100_195.w_152_3 co]])
    (h544 : ![![scope_103.w_544_0 ce, scope_103.w_544_1 ce], ![scope_103.w_544_2 ce, scope_103.w_544_3 ce]] =
      ![![Stage_obfuscate.parallel_parallel_generatedRoot_100_195.w_247_0 co,
          Stage_obfuscate.parallel_parallel_generatedRoot_100_195.w_247_1 co],
        ![Stage_obfuscate.parallel_parallel_generatedRoot_100_195.w_247_2 co,
          Stage_obfuscate.parallel_parallel_generatedRoot_100_195.w_247_3 co]])
    -- the comb rows and the hint
    {s β : ExactPoly modulus_0 8} {x : ErrorPoly 8} {sm tp : ErrorPoly 8}
    (hs : s = reducePoly modulus_0 8 sm)
    {eg e₁ ex : ErrorMatrix 8 1 25} {Beg Be1 Bex : Nat}
    (heg : CoeffBound eg Beg) (he1 : CoeffBound e₁ Be1) (hex : CoeffBound ex Bex)
    (hg : scope_103.w_8_0 ce = maskPart s
        ![Stage_obfuscate.parallel_parallel_generatedRoot_100_195.w_4_0 co,
          Stage_obfuscate.parallel_parallel_generatedRoot_100_195.w_46_0 co] -
      β • scope_103.w_17_0 ce + reduceMatrix modulus_0 8 1 25 eg)
    (hc₁ : scope_103.w_9_0 ce = maskPart s
        ![Stage_obfuscate.parallel_parallel_generatedRoot_100_195.w_6_0 co,
          Stage_obfuscate.parallel_parallel_generatedRoot_100_195.w_255_0 co] -
      scope_103.w_17_0 ce + reduceMatrix modulus_0 8 1 25 e₁)
    (hcx : scope_103.w_16_0 ce = maskPart s
        ![Stage_obfuscate.parallel_parallel_generatedRoot_100_195.w_50_0 co,
          Stage_obfuscate.parallel_parallel_generatedRoot_100_195.w_260_0 co] -
      reducePoly modulus_0 8 x • scope_103.w_18_0 ce + reduceMatrix modulus_0 8 1 25 ex)
    {eb : ErrorMatrix 8 1 54} {Beb : Nat}
    (hb : scope_103.w_0_0 ce = maskPart s (anchorRow A) + reduceMatrix modulus_0 8 1 54 eb)
    (heb : CoeffBound eb Beb)
    -- the fresh chain (deterministic) and the smudge chain
    (T : Fin 8 → ErrorPoly 8) (zf : Fin 8 → Nat) {Bf0 : Nat}
    (hfresh : Rel sm ![![scope_103.w_317_0 ce, scope_103.w_317_1 ce], ![scope_103.w_317_2 ce, scope_103.w_317_3 ce]]
      (∑ m : Fin 8, fun j ↦ reducePoly modulus_0 8 (Stage_evaluate.lutVal T (zf m) * Xe (m : Nat) * unitPair tp j) • G)
      ![scope_103.w_317_4 ce, scope_103.w_317_5 ce] Bf0)
    {Bs0 : Nat}
    (hsmudge : ∃ δ : Fin 8 → Nat, Rel sm ![![scope_103.w_544_0 ce, scope_103.w_544_1 ce],
        ![scope_103.w_544_2 ce, scope_103.w_544_3 ce]]
      (∑ m : Fin 8, fun j ↦ reducePoly modulus_0 8 (Stage_evaluate.lutVal readoutT (δ m) * Xe (m : Nat) * unitPair tp j) • G)
      ![scope_103.w_544_4 ce, scope_103.w_544_5 ce] Bs0)
    (hnoise : 2 * (54 * 8 * Beb * 22011706 + (25 * 8 * Beg * 2048 + 25 * 8 * Be1 * 2048 + 25 * 8 * Bex * 2048) +
      25 * 8 * (25 * 8 * Bf0 * 2048) * 2048 + 25 * 8 * Bs0 * (L.base / 2) + 4) < stepQq e_4) :
    TermOf (stepPrime e_4) (stepK e_4) (scope_103.w_556_0 ce)
      (β • MxxExponentLut.rowOf (scope_103.w_11_0 ce) 0 + MxxExponentLut.rowOf (scope_103.w_11_0 ce) 1 -
        reducePoly modulus_0 8 x • RefreshTopProof.Gen.colOf (scope_103.w_18_0 ce) ⟨e_3, hi3⟩ +
        reduceMatrix modulus_0 8 1 1 (fun _ _ ↦ ∑ m : Fin 8, Stage_evaluate.lutVal T (zf m) * Xe (m : Nat))) := by
  obtain ⟨Pd, hPd, hPb, hpre⟩ := decpre_103 ce co hbo htd hA hT hP h14 h24 h321 h325 h549 h317 h544
  rw [fresh_target] at hfresh
  obtain ⟨ef, hef, hf⟩ := freshout_103 ce hbe hi4 hL hexact hG hfresh
  obtain ⟨Tsm, es, M, hsm, hes, hTH, hM⟩ := smudgenoise_103 ce hbe hL hexact hm hG hsmudge
  subst hs
  refine decoder103_v ce hbe hi3 hi4 ?_
  exact decoder103 ce hbe hi3 hi4 hL hexact heg he1 hex hg hc₁ hcx hb heb hPd hPb
    (Kf := fun k ↦ ![![scope_103.w_317_0 ce, scope_103.w_317_1 ce], ![scope_103.w_317_2 ce, scope_103.w_317_3 ce]] k 1 *
      scope_103.w_321_0 ce * scope_103.w_325_0 ce)
    (Ks := fun a ↦ ![![scope_103.w_544_0 ce, scope_103.w_544_1 ce], ![scope_103.w_544_2 ce, scope_103.w_544_3 ce]] a 1 *
      scope_103.w_549_0 ce)
    (fun k' ↦ hpre k') hf hef hsm hes hTH hM hnoise/-- **One prime of decoder** `scope_99`. -/
theorem decterm_99 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {pe : Stage_evaluate.Params} {po : Stage_obfuscate.Params} {e_0 e_1 e_2 e_3 e_4 i_0 i_1 : Nat}
    (ce : scope_99.Ctx backend hashModel pe e_0 e_1 e_2 e_3 e_4) {oe : ExactMatrix modulus_0 8 1 1}
    (hbe : scope_99.body backend hashModel pe e_0 e_1 e_2 e_3 e_4 ce.inputs oe ce.witness)
    (hi3 : e_3 < 25) (hi4 : e_4 < 5)
    {L : MxxRuntime.RegularLayout modulus_0} (hL : backend.regularLayout modulus_0 8 = some L)
    (hexact : L.droppedModuli = 0) (hm : 1 * L.digitCount = 25)
    {G : ExactMatrix modulus_0 8 1 25} (hG : gadgetMatrixRuns backend 4096 25 G)
    -- the obfuscation's preprocessing lane and the agreements
    (co : Stage_obfuscate.parallel_parallel_generatedRoot_100_187.Ctx backend hashModel po i_0 i_1)
    {oo : ExactMatrix Stage_obfuscate.modulus_0 8 54 1}
    (hbo : Stage_obfuscate.parallel_parallel_generatedRoot_100_187.body backend hashModel po i_0 i_1
      co.inputs oo co.witness)
    {A : ExactMatrix Stage_obfuscate.modulus_0 8 2 54}
    {Tr : TrapdoorValue (ExactMatrix Stage_obfuscate.modulus_0 8 2 54) Unit}
    {sigma : Rat} {base digits cutoff : Int} (htd : trapdoorSample backend sigma base digits cutoff A Tr)
    (hA : co.inputs.1 0 = A) (hT : co.inputs.2.1 0 = Tr)
    (hP : scope_99.w_5_0 ce = Stage_obfuscate.parallel_parallel_generatedRoot_100_187.w_289_0 co)
    (h14 : scope_99.w_14_0 ce = Stage_obfuscate.parallel_parallel_generatedRoot_100_187.w_31_0 co)
    (h24 : scope_99.w_24_0 ce = Stage_obfuscate.parallel_parallel_generatedRoot_100_187.w_71_0 co)
    (h321 : scope_99.w_321_0 ce = Stage_obfuscate.parallel_parallel_generatedRoot_100_187.w_169_0 co)
    (h325 : scope_99.w_325_0 ce = Stage_obfuscate.parallel_parallel_generatedRoot_100_187.w_173_0 co)
    (h549 : scope_99.w_549_0 ce = Stage_obfuscate.parallel_parallel_generatedRoot_100_187.w_265_0 co)
    (h317 : ![![scope_99.w_317_0 ce, scope_99.w_317_1 ce], ![scope_99.w_317_2 ce, scope_99.w_317_3 ce]] =
      ![![Stage_obfuscate.parallel_parallel_generatedRoot_100_187.w_165_0 co,
          Stage_obfuscate.parallel_parallel_generatedRoot_100_187.w_165_1 co],
        ![Stage_obfuscate.parallel_parallel_generatedRoot_100_187.w_165_2 co,
          Stage_obfuscate.parallel_parallel_generatedRoot_100_187.w_165_3 co]])
    (h544 : ![![scope_99.w_544_0 ce, scope_99.w_544_1 ce], ![scope_99.w_544_2 ce, scope_99.w_544_3 ce]] =
      ![![Stage_obfuscate.parallel_parallel_generatedRoot_100_187.w_260_0 co,
          Stage_obfuscate.parallel_parallel_generatedRoot_100_187.w_260_1 co],
        ![Stage_obfuscate.parallel_parallel_generatedRoot_100_187.w_260_2 co,
          Stage_obfuscate.parallel_parallel_generatedRoot_100_187.w_260_3 co]])
    -- the comb rows and the hint
    {s β : ExactPoly modulus_0 8} {x : ErrorPoly 8} {sm tp : ErrorPoly 8}
    (hs : s = reducePoly modulus_0 8 sm)
    {eg e₁ ex : ErrorMatrix 8 1 25} {Beg Be1 Bex : Nat}
    (heg : CoeffBound eg Beg) (he1 : CoeffBound e₁ Be1) (hex : CoeffBound ex Bex)
    (hg : scope_99.w_8_0 ce = maskPart s
        ![Stage_obfuscate.parallel_parallel_generatedRoot_100_187.w_4_0 co,
          Stage_obfuscate.parallel_parallel_generatedRoot_100_187.w_50_0 co] -
      β • scope_99.w_17_0 ce + reduceMatrix modulus_0 8 1 25 eg)
    (hc₁ : scope_99.w_9_0 ce = maskPart s
        ![Stage_obfuscate.parallel_parallel_generatedRoot_100_187.w_6_0 co,
          Stage_obfuscate.parallel_parallel_generatedRoot_100_187.w_58_0 co] -
      scope_99.w_17_0 ce + reduceMatrix modulus_0 8 1 25 e₁)
    (hcx : scope_99.w_16_0 ce = maskPart s
        ![Stage_obfuscate.parallel_parallel_generatedRoot_100_187.w_63_0 co,
          Stage_obfuscate.parallel_parallel_generatedRoot_100_187.w_280_0 co] -
      reducePoly modulus_0 8 x • scope_99.w_18_0 ce + reduceMatrix modulus_0 8 1 25 ex)
    {eb : ErrorMatrix 8 1 54} {Beb : Nat}
    (hb : scope_99.w_0_0 ce = maskPart s (anchorRow A) + reduceMatrix modulus_0 8 1 54 eb)
    (heb : CoeffBound eb Beb)
    -- the fresh chain (deterministic) and the smudge chain
    (T : Fin 8 → ErrorPoly 8) (zf : Fin 8 → Nat) {Bf0 : Nat}
    (hfresh : Rel sm ![![scope_99.w_317_0 ce, scope_99.w_317_1 ce], ![scope_99.w_317_2 ce, scope_99.w_317_3 ce]]
      (∑ m : Fin 8, fun j ↦ reducePoly modulus_0 8 (Stage_evaluate.lutVal T (zf m) * Xe (m : Nat) * unitPair tp j) • G)
      ![scope_99.w_317_4 ce, scope_99.w_317_5 ce] Bf0)
    {Bs0 : Nat}
    (hsmudge : ∃ δ : Fin 8 → Nat, Rel sm ![![scope_99.w_544_0 ce, scope_99.w_544_1 ce],
        ![scope_99.w_544_2 ce, scope_99.w_544_3 ce]]
      (∑ m : Fin 8, fun j ↦ reducePoly modulus_0 8 (Stage_evaluate.lutVal readoutT (δ m) * Xe (m : Nat) * unitPair tp j) • G)
      ![scope_99.w_544_4 ce, scope_99.w_544_5 ce] Bs0)
    (hnoise : 2 * (54 * 8 * Beb * 22011706 + (25 * 8 * Beg * 2048 + 25 * 8 * Be1 * 2048 + 25 * 8 * Bex * 2048) +
      25 * 8 * (25 * 8 * Bf0 * 2048) * 2048 + 25 * 8 * Bs0 * (L.base / 2) + 4) < stepQq e_4) :
    TermOf (stepPrime e_4) (stepK e_4) (scope_99.w_556_0 ce)
      (β • MxxExponentLut.rowOf (scope_99.w_11_0 ce) 0 + MxxExponentLut.rowOf (scope_99.w_11_0 ce) 1 -
        reducePoly modulus_0 8 x • RefreshTopProof.Gen.colOf (scope_99.w_18_0 ce) ⟨e_3, hi3⟩ +
        reduceMatrix modulus_0 8 1 1 (fun _ _ ↦ ∑ m : Fin 8, Stage_evaluate.lutVal T (zf m) * Xe (m : Nat))) := by
  obtain ⟨Pd, hPd, hPb, hpre⟩ := decpre_99 ce co hbo htd hA hT hP h14 h24 h321 h325 h549 h317 h544
  rw [fresh_target] at hfresh
  obtain ⟨ef, hef, hf⟩ := freshout_99 ce hbe hi4 hL hexact hG hfresh
  obtain ⟨Tsm, es, M, hsm, hes, hTH, hM⟩ := smudgenoise_99 ce hbe hL hexact hm hG hsmudge
  subst hs
  refine decoder99_v ce hbe hi3 hi4 ?_
  exact decoder99 ce hbe hi3 hi4 hL hexact heg he1 hex hg hc₁ hcx hb heb hPd hPb
    (Kf := fun k ↦ ![![scope_99.w_317_0 ce, scope_99.w_317_1 ce], ![scope_99.w_317_2 ce, scope_99.w_317_3 ce]] k 1 *
      scope_99.w_321_0 ce * scope_99.w_325_0 ce)
    (Ks := fun a ↦ ![![scope_99.w_544_0 ce, scope_99.w_544_1 ce], ![scope_99.w_544_2 ce, scope_99.w_544_3 ce]] a 1 *
      scope_99.w_549_0 ce)
    (fun k' ↦ hpre k') hf hef hsm hes hTH hM hnoise/-- **One prime of decoder** `scope_100`. -/
theorem decterm_100 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {pe : Stage_evaluate.Params} {po : Stage_obfuscate.Params} {e_0 e_1 e_2 e_3 e_4 i_0 i_1 : Nat}
    (ce : scope_100.Ctx backend hashModel pe e_0 e_1 e_2 e_3 e_4) {oe : ExactMatrix modulus_0 8 1 1}
    (hbe : scope_100.body backend hashModel pe e_0 e_1 e_2 e_3 e_4 ce.inputs oe ce.witness)
    (hi3 : e_3 < 25) (hi4 : e_4 < 5)
    {L : MxxRuntime.RegularLayout modulus_0} (hL : backend.regularLayout modulus_0 8 = some L)
    (hexact : L.droppedModuli = 0) (hm : 1 * L.digitCount = 25)
    {G : ExactMatrix modulus_0 8 1 25} (hG : gadgetMatrixRuns backend 4096 25 G)
    -- the obfuscation's preprocessing lane and the agreements
    (co : Stage_obfuscate.parallel_parallel_generatedRoot_100_193.Ctx backend hashModel po i_0 i_1)
    {oo : ExactMatrix Stage_obfuscate.modulus_0 8 54 1}
    (hbo : Stage_obfuscate.parallel_parallel_generatedRoot_100_193.body backend hashModel po i_0 i_1
      co.inputs oo co.witness)
    {A : ExactMatrix Stage_obfuscate.modulus_0 8 2 54}
    {Tr : TrapdoorValue (ExactMatrix Stage_obfuscate.modulus_0 8 2 54) Unit}
    {sigma : Rat} {base digits cutoff : Int} (htd : trapdoorSample backend sigma base digits cutoff A Tr)
    (hA : co.inputs.1 0 = A) (hT : co.inputs.2.1 0 = Tr)
    (hP : scope_100.w_5_0 ce = Stage_obfuscate.parallel_parallel_generatedRoot_100_193.w_289_0 co)
    (h14 : scope_100.w_14_0 ce = Stage_obfuscate.parallel_parallel_generatedRoot_100_193.w_31_0 co)
    (h24 : scope_100.w_24_0 ce = Stage_obfuscate.parallel_parallel_generatedRoot_100_193.w_71_0 co)
    (h321 : scope_100.w_321_0 ce = Stage_obfuscate.parallel_parallel_generatedRoot_100_193.w_169_0 co)
    (h325 : scope_100.w_325_0 ce = Stage_obfuscate.parallel_parallel_generatedRoot_100_193.w_173_0 co)
    (h549 : scope_100.w_549_0 ce = Stage_obfuscate.parallel_parallel_generatedRoot_100_193.w_265_0 co)
    (h317 : ![![scope_100.w_317_0 ce, scope_100.w_317_1 ce], ![scope_100.w_317_2 ce, scope_100.w_317_3 ce]] =
      ![![Stage_obfuscate.parallel_parallel_generatedRoot_100_193.w_165_0 co,
          Stage_obfuscate.parallel_parallel_generatedRoot_100_193.w_165_1 co],
        ![Stage_obfuscate.parallel_parallel_generatedRoot_100_193.w_165_2 co,
          Stage_obfuscate.parallel_parallel_generatedRoot_100_193.w_165_3 co]])
    (h544 : ![![scope_100.w_544_0 ce, scope_100.w_544_1 ce], ![scope_100.w_544_2 ce, scope_100.w_544_3 ce]] =
      ![![Stage_obfuscate.parallel_parallel_generatedRoot_100_193.w_260_0 co,
          Stage_obfuscate.parallel_parallel_generatedRoot_100_193.w_260_1 co],
        ![Stage_obfuscate.parallel_parallel_generatedRoot_100_193.w_260_2 co,
          Stage_obfuscate.parallel_parallel_generatedRoot_100_193.w_260_3 co]])
    -- the comb rows and the hint
    {s β : ExactPoly modulus_0 8} {x : ErrorPoly 8} {sm tp : ErrorPoly 8}
    (hs : s = reducePoly modulus_0 8 sm)
    {eg e₁ ex : ErrorMatrix 8 1 25} {Beg Be1 Bex : Nat}
    (heg : CoeffBound eg Beg) (he1 : CoeffBound e₁ Be1) (hex : CoeffBound ex Bex)
    (hg : scope_100.w_8_0 ce = maskPart s
        ![Stage_obfuscate.parallel_parallel_generatedRoot_100_193.w_4_0 co,
          Stage_obfuscate.parallel_parallel_generatedRoot_100_193.w_50_0 co] -
      β • scope_100.w_17_0 ce + reduceMatrix modulus_0 8 1 25 eg)
    (hc₁ : scope_100.w_9_0 ce = maskPart s
        ![Stage_obfuscate.parallel_parallel_generatedRoot_100_193.w_6_0 co,
          Stage_obfuscate.parallel_parallel_generatedRoot_100_193.w_58_0 co] -
      scope_100.w_17_0 ce + reduceMatrix modulus_0 8 1 25 e₁)
    (hcx : scope_100.w_16_0 ce = maskPart s
        ![Stage_obfuscate.parallel_parallel_generatedRoot_100_193.w_63_0 co,
          Stage_obfuscate.parallel_parallel_generatedRoot_100_193.w_280_0 co] -
      reducePoly modulus_0 8 x • scope_100.w_18_0 ce + reduceMatrix modulus_0 8 1 25 ex)
    {eb : ErrorMatrix 8 1 54} {Beb : Nat}
    (hb : scope_100.w_0_0 ce = maskPart s (anchorRow A) + reduceMatrix modulus_0 8 1 54 eb)
    (heb : CoeffBound eb Beb)
    -- the fresh chain (deterministic) and the smudge chain
    (T : Fin 8 → ErrorPoly 8) (zf : Fin 8 → Nat) {Bf0 : Nat}
    (hfresh : Rel sm ![![scope_100.w_317_0 ce, scope_100.w_317_1 ce], ![scope_100.w_317_2 ce, scope_100.w_317_3 ce]]
      (∑ m : Fin 8, fun j ↦ reducePoly modulus_0 8 (Stage_evaluate.lutVal T (zf m) * Xe (m : Nat) * unitPair tp j) • G)
      ![scope_100.w_317_4 ce, scope_100.w_317_5 ce] Bf0)
    {Bs0 : Nat}
    (hsmudge : ∃ δ : Fin 8 → Nat, Rel sm ![![scope_100.w_544_0 ce, scope_100.w_544_1 ce],
        ![scope_100.w_544_2 ce, scope_100.w_544_3 ce]]
      (∑ m : Fin 8, fun j ↦ reducePoly modulus_0 8 (Stage_evaluate.lutVal readoutT (δ m) * Xe (m : Nat) * unitPair tp j) • G)
      ![scope_100.w_544_4 ce, scope_100.w_544_5 ce] Bs0)
    (hnoise : 2 * (54 * 8 * Beb * 22011706 + (25 * 8 * Beg * 2048 + 25 * 8 * Be1 * 2048 + 25 * 8 * Bex * 2048) +
      25 * 8 * (25 * 8 * Bf0 * 2048) * 2048 + 25 * 8 * Bs0 * (L.base / 2) + 4) < stepQq e_4) :
    TermOf (stepPrime e_4) (stepK e_4) (scope_100.w_556_0 ce)
      (β • MxxExponentLut.rowOf (scope_100.w_11_0 ce) 0 + MxxExponentLut.rowOf (scope_100.w_11_0 ce) 1 -
        reducePoly modulus_0 8 x • RefreshTopProof.Gen.colOf (scope_100.w_18_0 ce) ⟨e_3, hi3⟩ +
        reduceMatrix modulus_0 8 1 1 (fun _ _ ↦ ∑ m : Fin 8, Stage_evaluate.lutVal T (zf m) * Xe (m : Nat))) := by
  obtain ⟨Pd, hPd, hPb, hpre⟩ := decpre_100 ce co hbo htd hA hT hP h14 h24 h321 h325 h549 h317 h544
  rw [fresh_target] at hfresh
  obtain ⟨ef, hef, hf⟩ := freshout_100 ce hbe hi4 hL hexact hG hfresh
  obtain ⟨Tsm, es, M, hsm, hes, hTH, hM⟩ := smudgenoise_100 ce hbe hL hexact hm hG hsmudge
  subst hs
  refine decoder100_v ce hbe hi3 hi4 ?_
  exact decoder100 ce hbe hi3 hi4 hL hexact heg he1 hex hg hc₁ hcx hb heb hPd hPb
    (Kf := fun k ↦ ![![scope_100.w_317_0 ce, scope_100.w_317_1 ce], ![scope_100.w_317_2 ce, scope_100.w_317_3 ce]] k 1 *
      scope_100.w_321_0 ce * scope_100.w_325_0 ce)
    (Ks := fun a ↦ ![![scope_100.w_544_0 ce, scope_100.w_544_1 ce], ![scope_100.w_544_2 ce, scope_100.w_544_3 ce]] a 1 *
      scope_100.w_549_0 ce)
    (fun k' ↦ hpre k') hf hef hsm hes hTH hM hnoise/-- **One prime of decoder** `scope_353`. -/
theorem decterm_353 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {pe : Stage_evaluate.Params} {po : Stage_obfuscate.Params} {e_0 e_1 e_2 i_0 i_1 : Nat}
    (ce : scope_353.Ctx backend hashModel pe e_0 e_1 e_2) {oe : ExactMatrix modulus_0 8 1 1}
    (hbe : scope_353.body backend hashModel pe e_0 e_1 e_2 ce.inputs oe ce.witness)
    (hi3 : e_1 % 25 < 25) (hi4 : e_2 < 5)
    {L : MxxRuntime.RegularLayout modulus_0} (hL : backend.regularLayout modulus_0 8 = some L)
    (hexact : L.droppedModuli = 0) (hm : 1 * L.digitCount = 25)
    {G : ExactMatrix modulus_0 8 1 25} (hG : gadgetMatrixRuns backend 4096 25 G)
    -- the obfuscation's preprocessing lane and the agreements
    (co : Stage_obfuscate.parallel_parallel_generatedRoot_100_197.Ctx backend hashModel po i_0 i_1)
    {oo : ExactMatrix Stage_obfuscate.modulus_0 8 54 1}
    (hbo : Stage_obfuscate.parallel_parallel_generatedRoot_100_197.body backend hashModel po i_0 i_1
      co.inputs oo co.witness)
    {A : ExactMatrix Stage_obfuscate.modulus_0 8 2 54}
    {Tr : TrapdoorValue (ExactMatrix Stage_obfuscate.modulus_0 8 2 54) Unit}
    {sigma : Rat} {base digits cutoff : Int} (htd : trapdoorSample backend sigma base digits cutoff A Tr)
    (hA : co.inputs.1 0 = A) (hT : co.inputs.2.1 0 = Tr)
    (hP : scope_353.w_5_0 ce = Stage_obfuscate.parallel_parallel_generatedRoot_100_197.w_245_0 co)
    (h14 : scope_353.w_14_0 ce = Stage_obfuscate.parallel_parallel_generatedRoot_100_197.w_13_0 co)
    (h24 : scope_353.w_24_0 ce = Stage_obfuscate.parallel_parallel_generatedRoot_100_197.w_35_0 co)
    (h321 : scope_353.w_321_0 ce = Stage_obfuscate.parallel_parallel_generatedRoot_100_197.w_133_0 co)
    (h325 : scope_353.w_325_0 ce = Stage_obfuscate.parallel_parallel_generatedRoot_100_197.w_137_0 co)
    (h549 : scope_353.w_549_0 ce = Stage_obfuscate.parallel_parallel_generatedRoot_100_197.w_229_0 co)
    (h317 : ![![scope_353.w_317_0 ce, scope_353.w_317_1 ce], ![scope_353.w_317_2 ce, scope_353.w_317_3 ce]] =
      ![![Stage_obfuscate.parallel_parallel_generatedRoot_100_197.w_129_0 co,
          Stage_obfuscate.parallel_parallel_generatedRoot_100_197.w_129_1 co],
        ![Stage_obfuscate.parallel_parallel_generatedRoot_100_197.w_129_2 co,
          Stage_obfuscate.parallel_parallel_generatedRoot_100_197.w_129_3 co]])
    (h544 : ![![scope_353.w_544_0 ce, scope_353.w_544_1 ce], ![scope_353.w_544_2 ce, scope_353.w_544_3 ce]] =
      ![![Stage_obfuscate.parallel_parallel_generatedRoot_100_197.w_224_0 co,
          Stage_obfuscate.parallel_parallel_generatedRoot_100_197.w_224_1 co],
        ![Stage_obfuscate.parallel_parallel_generatedRoot_100_197.w_224_2 co,
          Stage_obfuscate.parallel_parallel_generatedRoot_100_197.w_224_3 co]])
    -- the comb rows and the hint
    {s β : ExactPoly modulus_0 8} {x : ErrorPoly 8} {sm tp : ErrorPoly 8}
    (hs : s = reducePoly modulus_0 8 sm)
    {eg e₁ ex : ErrorMatrix 8 1 25} {Beg Be1 Bex : Nat}
    (heg : CoeffBound eg Beg) (he1 : CoeffBound e₁ Be1) (hex : CoeffBound ex Bex)
    (hg : scope_353.w_8_0 ce = maskPart s
        ![Stage_obfuscate.parallel_parallel_generatedRoot_100_197.w_4_0 co,
          Stage_obfuscate.parallel_parallel_generatedRoot_100_197.w_232_0 co] -
      β • scope_353.w_17_0 ce + reduceMatrix modulus_0 8 1 25 eg)
    (hc₁ : scope_353.w_9_0 ce = maskPart s
        ![Stage_obfuscate.parallel_parallel_generatedRoot_100_197.w_6_0 co,
          Stage_obfuscate.parallel_parallel_generatedRoot_100_197.w_233_0 co] -
      scope_353.w_17_0 ce + reduceMatrix modulus_0 8 1 25 e₁)
    (hcx : scope_353.w_16_0 ce = maskPart s
        ![Stage_obfuscate.parallel_parallel_generatedRoot_100_197.w_27_0 co,
          Stage_obfuscate.parallel_parallel_generatedRoot_100_197.w_236_0 co] -
      reducePoly modulus_0 8 x • scope_353.w_18_0 ce + reduceMatrix modulus_0 8 1 25 ex)
    {eb : ErrorMatrix 8 1 54} {Beb : Nat}
    (hb : scope_353.w_0_0 ce = maskPart s (anchorRow A) + reduceMatrix modulus_0 8 1 54 eb)
    (heb : CoeffBound eb Beb)
    -- the fresh chain (deterministic) and the smudge chain
    (T : Fin 8 → ErrorPoly 8) (zf : Fin 8 → Nat) {Bf0 : Nat}
    (hfresh : Rel sm ![![scope_353.w_317_0 ce, scope_353.w_317_1 ce], ![scope_353.w_317_2 ce, scope_353.w_317_3 ce]]
      (∑ m : Fin 8, fun j ↦ reducePoly modulus_0 8 (Stage_evaluate.lutVal T (zf m) * Xe (m : Nat) * unitPair tp j) • G)
      ![scope_353.w_317_4 ce, scope_353.w_317_5 ce] Bf0)
    {Bs0 : Nat}
    (hsmudge : ∃ δ : Fin 8 → Nat, Rel sm ![![scope_353.w_544_0 ce, scope_353.w_544_1 ce],
        ![scope_353.w_544_2 ce, scope_353.w_544_3 ce]]
      (∑ m : Fin 8, fun j ↦ reducePoly modulus_0 8 (Stage_evaluate.lutVal readoutT (δ m) * Xe (m : Nat) * unitPair tp j) • G)
      ![scope_353.w_544_4 ce, scope_353.w_544_5 ce] Bs0)
    (hnoise : 2 * (54 * 8 * Beb * 22011706 + (25 * 8 * Beg * 2048 + 25 * 8 * Be1 * 2048 + 25 * 8 * Bex * 2048) +
      25 * 8 * (25 * 8 * Bf0 * 2048) * 2048 + 25 * 8 * Bs0 * (L.base / 2) + 4) < stepQq e_2) :
    TermOf (stepPrime e_2) (stepK e_2) (scope_353.w_556_0 ce)
      (β • MxxExponentLut.rowOf (scope_353.w_11_0 ce) 0 + MxxExponentLut.rowOf (scope_353.w_11_0 ce) 1 -
        reducePoly modulus_0 8 x • RefreshTopProof.Gen.colOf (scope_353.w_18_0 ce) ⟨e_1 % 25, hi3⟩ +
        reduceMatrix modulus_0 8 1 1 (fun _ _ ↦ ∑ m : Fin 8, Stage_evaluate.lutVal T (zf m) * Xe (m : Nat))) := by
  obtain ⟨Pd, hPd, hPb, hpre⟩ := decpre_353 ce co hbo htd hA hT hP h14 h24 h321 h325 h549 h317 h544
  rw [fresh_target] at hfresh
  obtain ⟨ef, hef, hf⟩ := freshout_353 ce hbe hi4 hL hexact hG hfresh
  obtain ⟨Tsm, es, M, hsm, hes, hTH, hM⟩ := smudgenoise_353 ce hbe hL hexact hm hG hsmudge
  subst hs
  refine decoder353_v ce hbe hi3 hi4 ?_
  exact decoder353 ce hbe hi3 hi4 hL hexact heg he1 hex hg hc₁ hcx hb heb hPd hPb
    (Kf := fun k ↦ ![![scope_353.w_317_0 ce, scope_353.w_317_1 ce], ![scope_353.w_317_2 ce, scope_353.w_317_3 ce]] k 1 *
      scope_353.w_321_0 ce * scope_353.w_325_0 ce)
    (Ks := fun a ↦ ![![scope_353.w_544_0 ce, scope_353.w_544_1 ce], ![scope_353.w_544_2 ce, scope_353.w_544_3 ce]] a 1 *
      scope_353.w_549_0 ce)
    (fun k' ↦ hpre k') hf hef hsm hes hTH hM hnoise
end LHProof
