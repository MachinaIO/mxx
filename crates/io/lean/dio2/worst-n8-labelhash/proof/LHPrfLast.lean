import LHPrfSlot
import LHLastInput
import LHSitesLast_derived
import LHLastRun

/-!
# The PRF of the last step's decoder smudge

Member `m` of the decoder smudge evaluates a two-stage PRF: stage one (`sum_generatedRoot_322`
for member `0`) multiplies `ONEPRIV` by the selected slot's payload, stage two
(`sum_generatedRoot_386`) the stage-one result. This file discharges the slot hypotheses of the
generated bucket theorems from the step input.
-/

set_option maxHeartbeats 4000000
set_option autoImplicit false

namespace Stage_evaluate

open Mxx.Primitives MxxRuntime MxxExponentLut LHProof

/-- The slot inputs of stage one of member `0` (`site_generatedRoot_300`): the label rows of
member `mv = w_256` encode `X^(slotExp e mv) (s, 1) G`, `ONEPRIV` encodes `(t, 1) G`, and the clear
payload is `X^(slotExp e mv)`. -/
theorem prf1_slot0 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} (ctx : generatedRoot.Ctx backend hashModel params) {outputs : Int}
    (hbody : generatedRoot.body backend hashModel params ctx.inputs outputs ctx.witness)
    {G : ExactMatrix modulus_0 8 1 25} {sm tp : ErrorPoly 8} {z B e : Nat}
    {labelPayload : Fin 1 → ErrorPoly 8} {anchor : Fin 2 → ExactMatrix modulus_0 8 1 54}
    (S : lastInput ctx G sm tp z B labelPayload anchor) (hle : labelPayload 0 = Xe e)
    (hlp : generatedRoot.w_79_13 ctx 0 = fun _ _ ↦ reducePoly modulus_0 8 (Xe e))
    (hmv : generatedRoot.w_256_0 ctx = 0 ∨ generatedRoot.w_256_0 ctx = 1) :
    Rel sm (site_generatedRoot_300.Aa ctx)
        (fun j ↦ reducePoly modulus_0 8 (Xe (slotExp e (generatedRoot.w_256_0 ctx)) * unitPair sm j) • G)
        (site_generatedRoot_300.ca ctx) B ∧
      Rel sm (site_generatedRoot_300.As ctx) (fun j ↦ reducePoly modulus_0 8 (Xe 0 * unitPair tp j) • G)
        (site_generatedRoot_300.cs ctx) B ∧
      site_generatedRoot_300.payload ctx =
        fun _ _ ↦ reducePoly modulus_0 8 (Xe (slotExp e (generatedRoot.w_256_0 ctx))) := by
  have F := generatedRoot.facts ctx hbody
  have F8 := F.c8
  have F9 := F.c9
  have F10 := F.c10
  have F11 := F.c11
  have F0 := F.c0
  have F1 := F.c1
  have h261 : generatedRoot.w_261_0 ctx = 0 := by
    show generatedRoot.w_256_0 ctx % 1 = 0
    exact Int.emod_one _
  have h295 : generatedRoot.w_295_0 ctx = 0 := by
    show generatedRoot.w_256_0 ctx % 1 = 0
    exact Int.emod_one _
  have hpub0 : generatedRoot.w_116_0 ctx = generatedRoot.w_79_10 ctx 0 :=
    familyGetStatic_eq (k := 0) (by norm_num) F0.h116_0
  have hpub1 : generatedRoot.w_126_0 ctx = generatedRoot.w_79_11 ctx 0 :=
    familyGetStatic_eq (k := 0) (by norm_num) F1.h126_0
  refine ⟨?_, ?_, ?_⟩
  · have hlab := S.label 0
    rw [hle] at hlab
    have h262 : generatedRoot.w_262_0 ctx = generatedRoot.w_79_4 ctx 0 := by
      rw [familyGetDynamic_at F8.h262_0, h261]
      rfl
    have h264 : generatedRoot.w_264_0 ctx = generatedRoot.w_79_5 ctx 0 := by
      rw [familyGetDynamic_at F8.h264_0, h261]
      rfl
    have h263 := F8.h263_0
    have h265 := F8.h265_0
    rw [h262, hpub0] at h263
    rw [h264, hpub1] at h265
    exact slot_rows (lab := ![generatedRoot.w_79_4 ctx 0, generatedRoot.w_79_5 ctx 0])
      (pub := ![generatedRoot.w_79_10 ctx 0, generatedRoot.w_79_11 ctx 0]) hlab S.pub hmv h263 h265
  · have hr : site_generatedRoot_300.cs ctx = ![generatedRoot.w_79_0 ctx 0, generatedRoot.w_79_1 ctx 0] := by
      simp only [site_generatedRoot_300.cs]
      rw [familyGetStatic_eq (k := 0) (by norm_num) F10.h290_0,
        familyGetStatic_eq (k := 0) (by norm_num) F11.h302_0]
      rfl
    rw [hr]
    simpa [Xe] using S.priv
  · have h296 : generatedRoot.w_296_0 ctx = generatedRoot.w_79_13 ctx 0 := by
      rw [familyGetDynamic_at F10.h296_0, h295]
      rfl
    have h298 := F10.h298_0
    rw [h296, hlp] at h298
    exact slot_payload rfl h298

theorem familyAtInt_bit {K : Nat} {f : Fin K → Int} (h : ∀ k, f k = 0 ∨ f k = 1) (z : Int) :
    familyAtInt f z = 0 ∨ familyAtInt f z = 1 := by
  unfold familyAtInt
  split
  · exact h _
  · exact Or.inl rfl

/-- The slot inputs of stage one of member `0`, slot `i + 1` (`site_sequential_generatedRoot_322_57`). -/
theorem prf1_slot_loop {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} (ctx : generatedRoot.Ctx backend hashModel params) {outputs : Int}
    (hbody : generatedRoot.body backend hashModel params ctx.inputs outputs ctx.witness)
    {G : ExactMatrix modulus_0 8 1 25} {sm tp : ErrorPoly 8} {z B e : Nat}
    {labelPayload : Fin 1 → ErrorPoly 8} {anchor : Fin 2 → ExactMatrix modulus_0 8 1 54}
    (S : lastInput ctx G sm tp z B labelPayload anchor) (hle : labelPayload 0 = Xe e)
    (hlp : generatedRoot.w_79_13 ctx 0 = fun _ _ ↦ reducePoly modulus_0 8 (Xe e))
    (hmem : ∀ k, generatedRoot.w_251_0 ctx k = 0 ∨ generatedRoot.w_251_0 ctx k = 1)
    {i : Nat} (cur : (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × Unit) (w : sequential_generatedRoot_322.Witness) {o : (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × Unit}
    (hb : sequential_generatedRoot_322.body backend hashModel params i (cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((generatedRoot.w_26_0 ctx), ((generatedRoot.w_251_0 ctx), ((generatedRoot.w_253_0 ctx), ((generatedRoot.w_26_0 ctx), ((generatedRoot.w_79_4 ctx), ((generatedRoot.w_116_0 ctx), ((generatedRoot.w_79_5 ctx), ((generatedRoot.w_126_0 ctx), ((generatedRoot.w_140_0 ctx), ((generatedRoot.w_82_0 ctx), ((generatedRoot.w_279_0 ctx), ((generatedRoot.w_281_0 ctx), ((generatedRoot.w_285_0 ctx), ((generatedRoot.w_290_0 ctx), ((generatedRoot.w_79_13 ctx), ((generatedRoot.w_302_0 ctx), ())))))))))))))))))))))) o w) :
    Rel sm (site_sequential_generatedRoot_322_57.Aa (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((generatedRoot.w_26_0 ctx), ((generatedRoot.w_251_0 ctx), ((generatedRoot.w_253_0 ctx), ((generatedRoot.w_26_0 ctx), ((generatedRoot.w_79_4 ctx), ((generatedRoot.w_116_0 ctx), ((generatedRoot.w_79_5 ctx), ((generatedRoot.w_126_0 ctx), ((generatedRoot.w_140_0 ctx), ((generatedRoot.w_82_0 ctx), ((generatedRoot.w_279_0 ctx), ((generatedRoot.w_281_0 ctx), ((generatedRoot.w_285_0 ctx), ((generatedRoot.w_290_0 ctx), ((generatedRoot.w_79_13 ctx), ((generatedRoot.w_302_0 ctx), ())))))))))))))))))))))), w⟩ : sequential_generatedRoot_322.Ctx backend hashModel params i))
        (fun j ↦ reducePoly modulus_0 8 (Xe (slotExp e (familyAtInt (generatedRoot.w_251_0 ctx)
          (generatedRoot.w_253_0 ctx + ((i + 1 : Nat) : Int)))) * unitPair sm j) • G)
        (site_sequential_generatedRoot_322_57.ca (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((generatedRoot.w_26_0 ctx), ((generatedRoot.w_251_0 ctx), ((generatedRoot.w_253_0 ctx), ((generatedRoot.w_26_0 ctx), ((generatedRoot.w_79_4 ctx), ((generatedRoot.w_116_0 ctx), ((generatedRoot.w_79_5 ctx), ((generatedRoot.w_126_0 ctx), ((generatedRoot.w_140_0 ctx), ((generatedRoot.w_82_0 ctx), ((generatedRoot.w_279_0 ctx), ((generatedRoot.w_281_0 ctx), ((generatedRoot.w_285_0 ctx), ((generatedRoot.w_290_0 ctx), ((generatedRoot.w_79_13 ctx), ((generatedRoot.w_302_0 ctx), ())))))))))))))))))))))), w⟩ : sequential_generatedRoot_322.Ctx backend hashModel params i)) B ∧
      Rel sm (site_sequential_generatedRoot_322_57.As (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((generatedRoot.w_26_0 ctx), ((generatedRoot.w_251_0 ctx), ((generatedRoot.w_253_0 ctx), ((generatedRoot.w_26_0 ctx), ((generatedRoot.w_79_4 ctx), ((generatedRoot.w_116_0 ctx), ((generatedRoot.w_79_5 ctx), ((generatedRoot.w_126_0 ctx), ((generatedRoot.w_140_0 ctx), ((generatedRoot.w_82_0 ctx), ((generatedRoot.w_279_0 ctx), ((generatedRoot.w_281_0 ctx), ((generatedRoot.w_285_0 ctx), ((generatedRoot.w_290_0 ctx), ((generatedRoot.w_79_13 ctx), ((generatedRoot.w_302_0 ctx), ())))))))))))))))))))))), w⟩ : sequential_generatedRoot_322.Ctx backend hashModel params i))
        (fun j ↦ reducePoly modulus_0 8 (Xe 0 * unitPair tp j) • G)
        (site_sequential_generatedRoot_322_57.cs (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((generatedRoot.w_26_0 ctx), ((generatedRoot.w_251_0 ctx), ((generatedRoot.w_253_0 ctx), ((generatedRoot.w_26_0 ctx), ((generatedRoot.w_79_4 ctx), ((generatedRoot.w_116_0 ctx), ((generatedRoot.w_79_5 ctx), ((generatedRoot.w_126_0 ctx), ((generatedRoot.w_140_0 ctx), ((generatedRoot.w_82_0 ctx), ((generatedRoot.w_279_0 ctx), ((generatedRoot.w_281_0 ctx), ((generatedRoot.w_285_0 ctx), ((generatedRoot.w_290_0 ctx), ((generatedRoot.w_79_13 ctx), ((generatedRoot.w_302_0 ctx), ())))))))))))))))))))))), w⟩ : sequential_generatedRoot_322.Ctx backend hashModel params i)) B ∧
      site_sequential_generatedRoot_322_57.payload (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((generatedRoot.w_26_0 ctx), ((generatedRoot.w_251_0 ctx), ((generatedRoot.w_253_0 ctx), ((generatedRoot.w_26_0 ctx), ((generatedRoot.w_79_4 ctx), ((generatedRoot.w_116_0 ctx), ((generatedRoot.w_79_5 ctx), ((generatedRoot.w_126_0 ctx), ((generatedRoot.w_140_0 ctx), ((generatedRoot.w_82_0 ctx), ((generatedRoot.w_279_0 ctx), ((generatedRoot.w_281_0 ctx), ((generatedRoot.w_285_0 ctx), ((generatedRoot.w_290_0 ctx), ((generatedRoot.w_79_13 ctx), ((generatedRoot.w_302_0 ctx), ())))))))))))))))))))))), w⟩ : sequential_generatedRoot_322.Ctx backend hashModel params i) =
        fun _ _ ↦ reducePoly modulus_0 8 (Xe (slotExp e (familyAtInt (generatedRoot.w_251_0 ctx)
          (generatedRoot.w_253_0 ctx + ((i + 1 : Nat) : Int))))) := by
  have F := generatedRoot.facts ctx hbody
  have F0 := F.c0
  have F1 := F.c1
  have F10 := F.c10
  have F11 := F.c11
  have L := sequential_generatedRoot_322.facts (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((generatedRoot.w_26_0 ctx), ((generatedRoot.w_251_0 ctx), ((generatedRoot.w_253_0 ctx), ((generatedRoot.w_26_0 ctx), ((generatedRoot.w_79_4 ctx), ((generatedRoot.w_116_0 ctx), ((generatedRoot.w_79_5 ctx), ((generatedRoot.w_126_0 ctx), ((generatedRoot.w_140_0 ctx), ((generatedRoot.w_82_0 ctx), ((generatedRoot.w_279_0 ctx), ((generatedRoot.w_281_0 ctx), ((generatedRoot.w_285_0 ctx), ((generatedRoot.w_290_0 ctx), ((generatedRoot.w_79_13 ctx), ((generatedRoot.w_302_0 ctx), ())))))))))))))))))))))), w⟩ : sequential_generatedRoot_322.Ctx backend hashModel params i) hb
  have L0 := L.c0
  have L2 := L.c2
  have e6 : sequential_generatedRoot_322.w_6_0 (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((generatedRoot.w_26_0 ctx), ((generatedRoot.w_251_0 ctx), ((generatedRoot.w_253_0 ctx), ((generatedRoot.w_26_0 ctx), ((generatedRoot.w_79_4 ctx), ((generatedRoot.w_116_0 ctx), ((generatedRoot.w_79_5 ctx), ((generatedRoot.w_126_0 ctx), ((generatedRoot.w_140_0 ctx), ((generatedRoot.w_82_0 ctx), ((generatedRoot.w_279_0 ctx), ((generatedRoot.w_281_0 ctx), ((generatedRoot.w_285_0 ctx), ((generatedRoot.w_290_0 ctx), ((generatedRoot.w_79_13 ctx), ((generatedRoot.w_302_0 ctx), ())))))))))))))))))))))), w⟩ : sequential_generatedRoot_322.Ctx backend hashModel params i) = familyAtInt (generatedRoot.w_251_0 ctx)
      (generatedRoot.w_253_0 ctx + ((i + 1 : Nat) : Int)) := by
    rw [familyGetDynamic_at L0.h6_0]
    congr 1
    show generatedRoot.w_253_0 ctx + ((1 + (Int.ofNat i)) + (2 * (Int.fdiv ((0 * (Int.fdiv (8) (1)))) (8))) +
      (2 * (Int.fmod ((0 * (Int.fdiv (8) (1)))) (8)))) = _
    norm_num
    ring
  rw [← e6]
  have hmv := familyAtInt_bit hmem (generatedRoot.w_253_0 ctx + ((i + 1 : Nat) : Int))
  rw [← e6] at hmv
  have h13 : sequential_generatedRoot_322.w_13_0 (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((generatedRoot.w_26_0 ctx), ((generatedRoot.w_251_0 ctx), ((generatedRoot.w_253_0 ctx), ((generatedRoot.w_26_0 ctx), ((generatedRoot.w_79_4 ctx), ((generatedRoot.w_116_0 ctx), ((generatedRoot.w_79_5 ctx), ((generatedRoot.w_126_0 ctx), ((generatedRoot.w_140_0 ctx), ((generatedRoot.w_82_0 ctx), ((generatedRoot.w_279_0 ctx), ((generatedRoot.w_281_0 ctx), ((generatedRoot.w_285_0 ctx), ((generatedRoot.w_290_0 ctx), ((generatedRoot.w_79_13 ctx), ((generatedRoot.w_302_0 ctx), ())))))))))))))))))))))), w⟩ : sequential_generatedRoot_322.Ctx backend hashModel params i) = 0 := by
    show sequential_generatedRoot_322.w_6_0 (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((generatedRoot.w_26_0 ctx), ((generatedRoot.w_251_0 ctx), ((generatedRoot.w_253_0 ctx), ((generatedRoot.w_26_0 ctx), ((generatedRoot.w_79_4 ctx), ((generatedRoot.w_116_0 ctx), ((generatedRoot.w_79_5 ctx), ((generatedRoot.w_126_0 ctx), ((generatedRoot.w_140_0 ctx), ((generatedRoot.w_82_0 ctx), ((generatedRoot.w_279_0 ctx), ((generatedRoot.w_281_0 ctx), ((generatedRoot.w_285_0 ctx), ((generatedRoot.w_290_0 ctx), ((generatedRoot.w_79_13 ctx), ((generatedRoot.w_302_0 ctx), ())))))))))))))))))))))), w⟩ : sequential_generatedRoot_322.Ctx backend hashModel params i) % 1 = 0
    exact Int.emod_one _
  have h52 : sequential_generatedRoot_322.w_52_0 (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((generatedRoot.w_26_0 ctx), ((generatedRoot.w_251_0 ctx), ((generatedRoot.w_253_0 ctx), ((generatedRoot.w_26_0 ctx), ((generatedRoot.w_79_4 ctx), ((generatedRoot.w_116_0 ctx), ((generatedRoot.w_79_5 ctx), ((generatedRoot.w_126_0 ctx), ((generatedRoot.w_140_0 ctx), ((generatedRoot.w_82_0 ctx), ((generatedRoot.w_279_0 ctx), ((generatedRoot.w_281_0 ctx), ((generatedRoot.w_285_0 ctx), ((generatedRoot.w_290_0 ctx), ((generatedRoot.w_79_13 ctx), ((generatedRoot.w_302_0 ctx), ())))))))))))))))))))))), w⟩ : sequential_generatedRoot_322.Ctx backend hashModel params i) = 0 := by
    show sequential_generatedRoot_322.w_6_0 (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((generatedRoot.w_26_0 ctx), ((generatedRoot.w_251_0 ctx), ((generatedRoot.w_253_0 ctx), ((generatedRoot.w_26_0 ctx), ((generatedRoot.w_79_4 ctx), ((generatedRoot.w_116_0 ctx), ((generatedRoot.w_79_5 ctx), ((generatedRoot.w_126_0 ctx), ((generatedRoot.w_140_0 ctx), ((generatedRoot.w_82_0 ctx), ((generatedRoot.w_279_0 ctx), ((generatedRoot.w_281_0 ctx), ((generatedRoot.w_285_0 ctx), ((generatedRoot.w_290_0 ctx), ((generatedRoot.w_79_13 ctx), ((generatedRoot.w_302_0 ctx), ())))))))))))))))))))))), w⟩ : sequential_generatedRoot_322.Ctx backend hashModel params i) % 1 = 0
    exact Int.emod_one _
  have hpub0 : generatedRoot.w_116_0 ctx = generatedRoot.w_79_10 ctx 0 :=
    familyGetStatic_eq (k := 0) (by norm_num) F0.h116_0
  have hpub1 : generatedRoot.w_126_0 ctx = generatedRoot.w_79_11 ctx 0 :=
    familyGetStatic_eq (k := 0) (by norm_num) F1.h126_0
  refine ⟨?_, ?_, ?_⟩
  · have hlab := S.label 0
    rw [hle] at hlab
    have h14 : sequential_generatedRoot_322.w_14_0 (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((generatedRoot.w_26_0 ctx), ((generatedRoot.w_251_0 ctx), ((generatedRoot.w_253_0 ctx), ((generatedRoot.w_26_0 ctx), ((generatedRoot.w_79_4 ctx), ((generatedRoot.w_116_0 ctx), ((generatedRoot.w_79_5 ctx), ((generatedRoot.w_126_0 ctx), ((generatedRoot.w_140_0 ctx), ((generatedRoot.w_82_0 ctx), ((generatedRoot.w_279_0 ctx), ((generatedRoot.w_281_0 ctx), ((generatedRoot.w_285_0 ctx), ((generatedRoot.w_290_0 ctx), ((generatedRoot.w_79_13 ctx), ((generatedRoot.w_302_0 ctx), ())))))))))))))))))))))), w⟩ : sequential_generatedRoot_322.Ctx backend hashModel params i) = generatedRoot.w_79_4 ctx 0 := by
      rw [familyGetDynamic_at L0.h14_0, h13]
      rfl
    have h18 : sequential_generatedRoot_322.w_18_0 (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((generatedRoot.w_26_0 ctx), ((generatedRoot.w_251_0 ctx), ((generatedRoot.w_253_0 ctx), ((generatedRoot.w_26_0 ctx), ((generatedRoot.w_79_4 ctx), ((generatedRoot.w_116_0 ctx), ((generatedRoot.w_79_5 ctx), ((generatedRoot.w_126_0 ctx), ((generatedRoot.w_140_0 ctx), ((generatedRoot.w_82_0 ctx), ((generatedRoot.w_279_0 ctx), ((generatedRoot.w_281_0 ctx), ((generatedRoot.w_285_0 ctx), ((generatedRoot.w_290_0 ctx), ((generatedRoot.w_79_13 ctx), ((generatedRoot.w_302_0 ctx), ())))))))))))))))))))))), w⟩ : sequential_generatedRoot_322.Ctx backend hashModel params i) = generatedRoot.w_79_5 ctx 0 := by
      rw [familyGetDynamic_at L0.h18_0, h13]
      rfl
    have h16 := L0.h16_0
    have h20 := L0.h20_0
    rw [h14] at h16
    rw [h18] at h20
    have e15 : sequential_generatedRoot_322.w_15_0 (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((generatedRoot.w_26_0 ctx), ((generatedRoot.w_251_0 ctx), ((generatedRoot.w_253_0 ctx), ((generatedRoot.w_26_0 ctx), ((generatedRoot.w_79_4 ctx), ((generatedRoot.w_116_0 ctx), ((generatedRoot.w_79_5 ctx), ((generatedRoot.w_126_0 ctx), ((generatedRoot.w_140_0 ctx), ((generatedRoot.w_82_0 ctx), ((generatedRoot.w_279_0 ctx), ((generatedRoot.w_281_0 ctx), ((generatedRoot.w_285_0 ctx), ((generatedRoot.w_290_0 ctx), ((generatedRoot.w_79_13 ctx), ((generatedRoot.w_302_0 ctx), ())))))))))))))))))))))), w⟩ : sequential_generatedRoot_322.Ctx backend hashModel params i) = generatedRoot.w_79_10 ctx 0 := hpub0
    have e19 : sequential_generatedRoot_322.w_19_0 (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((generatedRoot.w_26_0 ctx), ((generatedRoot.w_251_0 ctx), ((generatedRoot.w_253_0 ctx), ((generatedRoot.w_26_0 ctx), ((generatedRoot.w_79_4 ctx), ((generatedRoot.w_116_0 ctx), ((generatedRoot.w_79_5 ctx), ((generatedRoot.w_126_0 ctx), ((generatedRoot.w_140_0 ctx), ((generatedRoot.w_82_0 ctx), ((generatedRoot.w_279_0 ctx), ((generatedRoot.w_281_0 ctx), ((generatedRoot.w_285_0 ctx), ((generatedRoot.w_290_0 ctx), ((generatedRoot.w_79_13 ctx), ((generatedRoot.w_302_0 ctx), ())))))))))))))))))))))), w⟩ : sequential_generatedRoot_322.Ctx backend hashModel params i) = generatedRoot.w_79_11 ctx 0 := hpub1
    rw [e15] at h16
    rw [e19] at h20
    exact slot_rows (lab := ![generatedRoot.w_79_4 ctx 0, generatedRoot.w_79_5 ctx 0])
      (pub := ![generatedRoot.w_79_10 ctx 0, generatedRoot.w_79_11 ctx 0]) hlab S.pub hmv h16 h20
  · have hr : site_sequential_generatedRoot_322_57.cs (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((generatedRoot.w_26_0 ctx), ((generatedRoot.w_251_0 ctx), ((generatedRoot.w_253_0 ctx), ((generatedRoot.w_26_0 ctx), ((generatedRoot.w_79_4 ctx), ((generatedRoot.w_116_0 ctx), ((generatedRoot.w_79_5 ctx), ((generatedRoot.w_126_0 ctx), ((generatedRoot.w_140_0 ctx), ((generatedRoot.w_82_0 ctx), ((generatedRoot.w_279_0 ctx), ((generatedRoot.w_281_0 ctx), ((generatedRoot.w_285_0 ctx), ((generatedRoot.w_290_0 ctx), ((generatedRoot.w_79_13 ctx), ((generatedRoot.w_302_0 ctx), ())))))))))))))))))))))), w⟩ : sequential_generatedRoot_322.Ctx backend hashModel params i) =
        ![generatedRoot.w_79_0 ctx 0, generatedRoot.w_79_1 ctx 0] := by
      simp only [site_sequential_generatedRoot_322_57.cs]
      rw [show sequential_generatedRoot_322.w_46_0 (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((generatedRoot.w_26_0 ctx), ((generatedRoot.w_251_0 ctx), ((generatedRoot.w_253_0 ctx), ((generatedRoot.w_26_0 ctx), ((generatedRoot.w_79_4 ctx), ((generatedRoot.w_116_0 ctx), ((generatedRoot.w_79_5 ctx), ((generatedRoot.w_126_0 ctx), ((generatedRoot.w_140_0 ctx), ((generatedRoot.w_82_0 ctx), ((generatedRoot.w_279_0 ctx), ((generatedRoot.w_281_0 ctx), ((generatedRoot.w_285_0 ctx), ((generatedRoot.w_290_0 ctx), ((generatedRoot.w_79_13 ctx), ((generatedRoot.w_302_0 ctx), ())))))))))))))))))))))), w⟩ : sequential_generatedRoot_322.Ctx backend hashModel params i) = generatedRoot.w_290_0 ctx from rfl,
        show sequential_generatedRoot_322.w_59_0 (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((generatedRoot.w_26_0 ctx), ((generatedRoot.w_251_0 ctx), ((generatedRoot.w_253_0 ctx), ((generatedRoot.w_26_0 ctx), ((generatedRoot.w_79_4 ctx), ((generatedRoot.w_116_0 ctx), ((generatedRoot.w_79_5 ctx), ((generatedRoot.w_126_0 ctx), ((generatedRoot.w_140_0 ctx), ((generatedRoot.w_82_0 ctx), ((generatedRoot.w_279_0 ctx), ((generatedRoot.w_281_0 ctx), ((generatedRoot.w_285_0 ctx), ((generatedRoot.w_290_0 ctx), ((generatedRoot.w_79_13 ctx), ((generatedRoot.w_302_0 ctx), ())))))))))))))))))))))), w⟩ : sequential_generatedRoot_322.Ctx backend hashModel params i) = generatedRoot.w_302_0 ctx from rfl,
        familyGetStatic_eq (k := 0) (by norm_num) F10.h290_0,
        familyGetStatic_eq (k := 0) (by norm_num) F11.h302_0]
      rfl
    rw [hr]
    simpa [Xe] using S.priv
  · have h53 : sequential_generatedRoot_322.w_53_0 (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((generatedRoot.w_26_0 ctx), ((generatedRoot.w_251_0 ctx), ((generatedRoot.w_253_0 ctx), ((generatedRoot.w_26_0 ctx), ((generatedRoot.w_79_4 ctx), ((generatedRoot.w_116_0 ctx), ((generatedRoot.w_79_5 ctx), ((generatedRoot.w_126_0 ctx), ((generatedRoot.w_140_0 ctx), ((generatedRoot.w_82_0 ctx), ((generatedRoot.w_279_0 ctx), ((generatedRoot.w_281_0 ctx), ((generatedRoot.w_285_0 ctx), ((generatedRoot.w_290_0 ctx), ((generatedRoot.w_79_13 ctx), ((generatedRoot.w_302_0 ctx), ())))))))))))))))))))))), w⟩ : sequential_generatedRoot_322.Ctx backend hashModel params i) = generatedRoot.w_79_13 ctx 0 := by
      rw [familyGetDynamic_at L2.h53_0, h52]
      rfl
    have h55 := L2.h55_0
    rw [h53, hlp] at h55
    exact slot_payload rfl h55

/-- **Stage one of member `0`**: with one-hot selectors `sel`, the bucket encodes the selected
slot's payload `X^(slotExp e mv_k) (t, 1) G`. -/
theorem prf1_member0 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} (ctx : generatedRoot.Ctx backend hashModel params) {outputs : Int}
    (hbody : generatedRoot.body backend hashModel params ctx.inputs outputs ctx.witness)
    {L : MxxRuntime.RegularLayout modulus_0} (hL : backend.regularLayout modulus_0 8 = some L)
    (hexact : L.droppedModuli = 0) (hm : 1 * L.digitCount = 25)
    {G : ExactMatrix modulus_0 8 1 25} (hG : gadgetMatrixRuns backend 4096 25 G)
    {sm tp : ErrorPoly 8} {z B e : Nat}
    {labelPayload : Fin 1 → ErrorPoly 8} {anchor : Fin 2 → ExactMatrix modulus_0 8 1 54}
    (S : lastInput ctx G sm tp z B labelPayload anchor) (hle : labelPayload 0 = Xe e)
    (hlp : generatedRoot.w_79_13 ctx 0 = fun _ _ ↦ reducePoly modulus_0 8 (Xe e))
    (hmem : ∀ k, generatedRoot.w_251_0 ctx k = 0 ∨ generatedRoot.w_251_0 ctx k = 1)
    (sel : Nat → Int)
    (hrhs0 : ∀ j, reducePoly modulus_0 8 tp • site_generatedRoot_320.top ctx j +
      site_generatedRoot_320.bot ctx j = reducePoly modulus_0 8 ((sel 0 : ErrorPoly 8) * unitPair tp j) • G)
    (hrhs1 : ∀ (cur : (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × Unit) (w : sequential_generatedRoot_322.Witness) {o : (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × Unit},
      sequential_generatedRoot_322.body backend hashModel params 0 (cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((generatedRoot.w_26_0 ctx), ((generatedRoot.w_251_0 ctx), ((generatedRoot.w_253_0 ctx), ((generatedRoot.w_26_0 ctx), ((generatedRoot.w_79_4 ctx), ((generatedRoot.w_116_0 ctx), ((generatedRoot.w_79_5 ctx), ((generatedRoot.w_126_0 ctx), ((generatedRoot.w_140_0 ctx), ((generatedRoot.w_82_0 ctx), ((generatedRoot.w_279_0 ctx), ((generatedRoot.w_281_0 ctx), ((generatedRoot.w_285_0 ctx), ((generatedRoot.w_290_0 ctx), ((generatedRoot.w_79_13 ctx), ((generatedRoot.w_302_0 ctx), ())))))))))))))))))))))) o w →
      ∀ j, reducePoly modulus_0 8 tp • site_sequential_generatedRoot_322_85.top (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((generatedRoot.w_26_0 ctx), ((generatedRoot.w_251_0 ctx), ((generatedRoot.w_253_0 ctx), ((generatedRoot.w_26_0 ctx), ((generatedRoot.w_79_4 ctx), ((generatedRoot.w_116_0 ctx), ((generatedRoot.w_79_5 ctx), ((generatedRoot.w_126_0 ctx), ((generatedRoot.w_140_0 ctx), ((generatedRoot.w_82_0 ctx), ((generatedRoot.w_279_0 ctx), ((generatedRoot.w_281_0 ctx), ((generatedRoot.w_285_0 ctx), ((generatedRoot.w_290_0 ctx), ((generatedRoot.w_79_13 ctx), ((generatedRoot.w_302_0 ctx), ())))))))))))))))))))))), w⟩ : sequential_generatedRoot_322.Ctx backend hashModel params 0) j +
        site_sequential_generatedRoot_322_85.bot (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((generatedRoot.w_26_0 ctx), ((generatedRoot.w_251_0 ctx), ((generatedRoot.w_253_0 ctx), ((generatedRoot.w_26_0 ctx), ((generatedRoot.w_79_4 ctx), ((generatedRoot.w_116_0 ctx), ((generatedRoot.w_79_5 ctx), ((generatedRoot.w_126_0 ctx), ((generatedRoot.w_140_0 ctx), ((generatedRoot.w_82_0 ctx), ((generatedRoot.w_279_0 ctx), ((generatedRoot.w_281_0 ctx), ((generatedRoot.w_285_0 ctx), ((generatedRoot.w_290_0 ctx), ((generatedRoot.w_79_13 ctx), ((generatedRoot.w_302_0 ctx), ())))))))))))))))))))))), w⟩ : sequential_generatedRoot_322.Ctx backend hashModel params 0) j =
        reducePoly modulus_0 8 ((sel 1 : ErrorPoly 8) * unitPair tp j) • G)
    {k : Fin 2} (hk : sel k = 1) (hother : ∀ i : Fin 2, i ≠ k → sel i = 0) :
    Rel sm ![![generatedRoot.w_322_0 ctx, generatedRoot.w_322_1 ctx],
        ![generatedRoot.w_322_2 ctx, generatedRoot.w_322_3 ctx]]
      (fun j ↦ reducePoly modulus_0 8 ((Xe (slotExp e (familyAtInt (generatedRoot.w_251_0 ctx)
        (generatedRoot.w_253_0 ctx + ((k : Nat) : Int)))) * Xe 0) * unitPair tp j) • G)
      ![generatedRoot.w_322_4 ctx, generatedRoot.w_322_5 ctx]
      (2 * ((25 + 25) * 8 * (((25 + 25) * 8 * B * (L.base / 2) + 1 * B)) * (L.base / 2) + 8 * 1 * 0)) := by
  have F8 := (generatedRoot.facts ctx hbody).c8
  have e256 : generatedRoot.w_256_0 ctx = familyAtInt (generatedRoot.w_251_0 ctx)
      (generatedRoot.w_253_0 ctx + ((0 : Nat) : Int)) := by
    rw [familyGetDynamic_at F8.h256_0]
    congr 1
  have hmv0 := familyAtInt_bit hmem (generatedRoot.w_253_0 ctx + ((0 : Nat) : Int))
  rw [← e256] at hmv0
  obtain ⟨hpub, hacc, hpay⟩ := prf1_slot0 ctx hbody S hle hlp hmv0
  rw [e256] at hpub hpay
  refine bucket_sum_generatedRoot_322 ctx hbody hL hexact hm hG
    (α := fun n ↦ Xe (slotExp e (familyAtInt (generatedRoot.w_251_0 ctx)
      (generatedRoot.w_253_0 ctx + ((n : Nat) : Int))))) (K := 1) sel
    (fun _ ↦ smulGain_root_pow (n := 8) (by norm_num) _)
    (fun _ ↦ by simp only [Xe, pow_zero, mul_one]; exact polyNorm_Xe (n := 8) (by norm_num) _)
    hpub hacc hpay (eB := fun _ ↦ 0)
    (fun j ↦ by rw [reduceMatrix_zero', add_zero]; exact hrhs0 j) (fun _ ↦ coeffBound_zero')
    (fun i hi cur w o hb ↦ ?_) hk hother
  obtain rfl : i = 0 := by omega
  obtain ⟨h1, h2, h3⟩ := prf1_slot_loop ctx hbody S hle hlp hmem cur w hb
  exact ⟨h1, h2, h3, fun _ ↦ 0, fun _ ↦ coeffBound_zero',
    fun j ↦ by rw [reduceMatrix_zero', add_zero]; exact hrhs1 cur w hb j⟩

/-- The slot inputs of stage two of member `0` (`site_generatedRoot_365`): the label rows of
member `mv = w_250` and the clear payload. -/
theorem prf2_slot0 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} (ctx : generatedRoot.Ctx backend hashModel params) {outputs : Int}
    (hbody : generatedRoot.body backend hashModel params ctx.inputs outputs ctx.witness)
    {G : ExactMatrix modulus_0 8 1 25} {sm tp : ErrorPoly 8} {z B e : Nat}
    {labelPayload : Fin 1 → ErrorPoly 8} {anchor : Fin 2 → ExactMatrix modulus_0 8 1 54}
    (S : lastInput ctx G sm tp z B labelPayload anchor) (hle : labelPayload 0 = Xe e)
    (hlp : generatedRoot.w_79_13 ctx 0 = fun _ _ ↦ reducePoly modulus_0 8 (Xe e))
    (hmv : generatedRoot.w_250_0 ctx = 0 ∨ generatedRoot.w_250_0 ctx = 1) :
    Rel sm (site_generatedRoot_365.Aa ctx)
        (fun j ↦ reducePoly modulus_0 8 (Xe (slotExp e (generatedRoot.w_250_0 ctx)) * unitPair sm j) • G)
        (site_generatedRoot_365.ca ctx) B ∧
      site_generatedRoot_365.payload ctx =
        fun _ _ ↦ reducePoly modulus_0 8 (Xe (slotExp e (generatedRoot.w_250_0 ctx))) := by
  have F := generatedRoot.facts ctx hbody
  have F0 := F.c0
  have F1 := F.c1
  have F12 := F.c12
  have F13 := F.c13
  have F15 := F.c15
  have h327 : generatedRoot.w_327_0 ctx = 0 := by
    show generatedRoot.w_250_0 ctx % 1 = 0
    exact Int.emod_one _
  have h360 : generatedRoot.w_360_0 ctx = 0 := by
    show generatedRoot.w_250_0 ctx % 1 = 0
    exact Int.emod_one _
  have hpub0 : generatedRoot.w_116_0 ctx = generatedRoot.w_79_10 ctx 0 :=
    familyGetStatic_eq (k := 0) (by norm_num) F0.h116_0
  have hpub1 : generatedRoot.w_126_0 ctx = generatedRoot.w_79_11 ctx 0 :=
    familyGetStatic_eq (k := 0) (by norm_num) F1.h126_0
  refine ⟨?_, ?_⟩
  · have hlab := S.label 0
    rw [hle] at hlab
    have h328 : generatedRoot.w_328_0 ctx = generatedRoot.w_79_4 ctx 0 := by
      rw [familyGetDynamic_at F12.h328_0, h327]
      rfl
    have h330 : generatedRoot.w_330_0 ctx = generatedRoot.w_79_5 ctx 0 := by
      rw [familyGetDynamic_at F13.h330_0, h327]
      rfl
    have h329 := F13.h329_0
    have h331 := F13.h331_0
    rw [h328, hpub0] at h329
    rw [h330, hpub1] at h331
    exact slot_rows (lab := ![generatedRoot.w_79_4 ctx 0, generatedRoot.w_79_5 ctx 0])
      (pub := ![generatedRoot.w_79_10 ctx 0, generatedRoot.w_79_11 ctx 0]) hlab S.pub hmv h329 h331
  · have h361 : generatedRoot.w_361_0 ctx = generatedRoot.w_79_13 ctx 0 := by
      rw [familyGetDynamic_at F15.h361_0, h360]
      rfl
    have h363 := F15.h363_0
    rw [h361, hlp] at h363
    exact slot_payload rfl h363

/-- The slot inputs of stage two of member `0`, slot `i + 1` (`site_sequential_generatedRoot_386_60`). -/
theorem prf2_slot_loop {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} (ctx : generatedRoot.Ctx backend hashModel params) {outputs : Int}
    (hbody : generatedRoot.body backend hashModel params ctx.inputs outputs ctx.witness)
    {G : ExactMatrix modulus_0 8 1 25} {sm tp : ErrorPoly 8} {z B e : Nat}
    {labelPayload : Fin 1 → ErrorPoly 8} {anchor : Fin 2 → ExactMatrix modulus_0 8 1 54}
    (S : lastInput ctx G sm tp z B labelPayload anchor) (hle : labelPayload 0 = Xe e)
    (hlp : generatedRoot.w_79_13 ctx 0 = fun _ _ ↦ reducePoly modulus_0 8 (Xe e))
    (hmem : ∀ k, generatedRoot.w_245_0 ctx k = 0 ∨ generatedRoot.w_245_0 ctx k = 1)
    {i : Nat} (cur : (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × Unit) (w : sequential_generatedRoot_386.Witness) {o : (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × Unit}
    (hb : sequential_generatedRoot_386.body backend hashModel params i (cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((generatedRoot.w_26_0 ctx), ((generatedRoot.w_245_0 ctx), ((generatedRoot.w_247_0 ctx), ((generatedRoot.w_322_0 ctx), ((generatedRoot.w_322_1 ctx), ((generatedRoot.w_322_2 ctx), ((generatedRoot.w_322_3 ctx), ((generatedRoot.w_79_4 ctx), ((generatedRoot.w_116_0 ctx), ((generatedRoot.w_79_5 ctx), ((generatedRoot.w_126_0 ctx), ((generatedRoot.w_140_0 ctx), ((generatedRoot.w_82_0 ctx), ((generatedRoot.w_345_0 ctx), ((generatedRoot.w_347_0 ctx), ((generatedRoot.w_351_0 ctx), ((generatedRoot.w_322_4 ctx), ((generatedRoot.w_79_13 ctx), ((generatedRoot.w_322_5 ctx), ()))))))))))))))))))))))))) o w) :
    Rel sm (site_sequential_generatedRoot_386_60.Aa (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((generatedRoot.w_26_0 ctx), ((generatedRoot.w_245_0 ctx), ((generatedRoot.w_247_0 ctx), ((generatedRoot.w_322_0 ctx), ((generatedRoot.w_322_1 ctx), ((generatedRoot.w_322_2 ctx), ((generatedRoot.w_322_3 ctx), ((generatedRoot.w_79_4 ctx), ((generatedRoot.w_116_0 ctx), ((generatedRoot.w_79_5 ctx), ((generatedRoot.w_126_0 ctx), ((generatedRoot.w_140_0 ctx), ((generatedRoot.w_82_0 ctx), ((generatedRoot.w_345_0 ctx), ((generatedRoot.w_347_0 ctx), ((generatedRoot.w_351_0 ctx), ((generatedRoot.w_322_4 ctx), ((generatedRoot.w_79_13 ctx), ((generatedRoot.w_322_5 ctx), ()))))))))))))))))))))))))), w⟩ : sequential_generatedRoot_386.Ctx backend hashModel params i))
        (fun j ↦ reducePoly modulus_0 8 (Xe (slotExp e (familyAtInt (generatedRoot.w_245_0 ctx)
          (generatedRoot.w_247_0 ctx + ((i + 1 : Nat) : Int)))) * unitPair sm j) • G)
        (site_sequential_generatedRoot_386_60.ca (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((generatedRoot.w_26_0 ctx), ((generatedRoot.w_245_0 ctx), ((generatedRoot.w_247_0 ctx), ((generatedRoot.w_322_0 ctx), ((generatedRoot.w_322_1 ctx), ((generatedRoot.w_322_2 ctx), ((generatedRoot.w_322_3 ctx), ((generatedRoot.w_79_4 ctx), ((generatedRoot.w_116_0 ctx), ((generatedRoot.w_79_5 ctx), ((generatedRoot.w_126_0 ctx), ((generatedRoot.w_140_0 ctx), ((generatedRoot.w_82_0 ctx), ((generatedRoot.w_345_0 ctx), ((generatedRoot.w_347_0 ctx), ((generatedRoot.w_351_0 ctx), ((generatedRoot.w_322_4 ctx), ((generatedRoot.w_79_13 ctx), ((generatedRoot.w_322_5 ctx), ()))))))))))))))))))))))))), w⟩ : sequential_generatedRoot_386.Ctx backend hashModel params i)) B ∧
      site_sequential_generatedRoot_386_60.payload (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((generatedRoot.w_26_0 ctx), ((generatedRoot.w_245_0 ctx), ((generatedRoot.w_247_0 ctx), ((generatedRoot.w_322_0 ctx), ((generatedRoot.w_322_1 ctx), ((generatedRoot.w_322_2 ctx), ((generatedRoot.w_322_3 ctx), ((generatedRoot.w_79_4 ctx), ((generatedRoot.w_116_0 ctx), ((generatedRoot.w_79_5 ctx), ((generatedRoot.w_126_0 ctx), ((generatedRoot.w_140_0 ctx), ((generatedRoot.w_82_0 ctx), ((generatedRoot.w_345_0 ctx), ((generatedRoot.w_347_0 ctx), ((generatedRoot.w_351_0 ctx), ((generatedRoot.w_322_4 ctx), ((generatedRoot.w_79_13 ctx), ((generatedRoot.w_322_5 ctx), ()))))))))))))))))))))))))), w⟩ : sequential_generatedRoot_386.Ctx backend hashModel params i) =
        fun _ _ ↦ reducePoly modulus_0 8 (Xe (slotExp e (familyAtInt (generatedRoot.w_245_0 ctx)
          (generatedRoot.w_247_0 ctx + ((i + 1 : Nat) : Int))))) := by
  have F := generatedRoot.facts ctx hbody
  have F0 := F.c0
  have F1 := F.c1
  have L := sequential_generatedRoot_386.facts (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((generatedRoot.w_26_0 ctx), ((generatedRoot.w_245_0 ctx), ((generatedRoot.w_247_0 ctx), ((generatedRoot.w_322_0 ctx), ((generatedRoot.w_322_1 ctx), ((generatedRoot.w_322_2 ctx), ((generatedRoot.w_322_3 ctx), ((generatedRoot.w_79_4 ctx), ((generatedRoot.w_116_0 ctx), ((generatedRoot.w_79_5 ctx), ((generatedRoot.w_126_0 ctx), ((generatedRoot.w_140_0 ctx), ((generatedRoot.w_82_0 ctx), ((generatedRoot.w_345_0 ctx), ((generatedRoot.w_347_0 ctx), ((generatedRoot.w_351_0 ctx), ((generatedRoot.w_322_4 ctx), ((generatedRoot.w_79_13 ctx), ((generatedRoot.w_322_5 ctx), ()))))))))))))))))))))))))), w⟩ : sequential_generatedRoot_386.Ctx backend hashModel params i) hb
  have L0 := L.c0
  have L2 := L.c2
  have e6 : sequential_generatedRoot_386.w_6_0 (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((generatedRoot.w_26_0 ctx), ((generatedRoot.w_245_0 ctx), ((generatedRoot.w_247_0 ctx), ((generatedRoot.w_322_0 ctx), ((generatedRoot.w_322_1 ctx), ((generatedRoot.w_322_2 ctx), ((generatedRoot.w_322_3 ctx), ((generatedRoot.w_79_4 ctx), ((generatedRoot.w_116_0 ctx), ((generatedRoot.w_79_5 ctx), ((generatedRoot.w_126_0 ctx), ((generatedRoot.w_140_0 ctx), ((generatedRoot.w_82_0 ctx), ((generatedRoot.w_345_0 ctx), ((generatedRoot.w_347_0 ctx), ((generatedRoot.w_351_0 ctx), ((generatedRoot.w_322_4 ctx), ((generatedRoot.w_79_13 ctx), ((generatedRoot.w_322_5 ctx), ()))))))))))))))))))))))))), w⟩ : sequential_generatedRoot_386.Ctx backend hashModel params i) = familyAtInt (generatedRoot.w_245_0 ctx)
      (generatedRoot.w_247_0 ctx + ((i + 1 : Nat) : Int)) := by
    rw [familyGetDynamic_at L0.h6_0]
    congr 1
    show generatedRoot.w_247_0 ctx + ((1 + (Int.ofNat i)) + (2 * (Int.fdiv ((0 * (Int.fdiv (8) (1)))) (8))) +
      (2 * (Int.fmod ((0 * (Int.fdiv (8) (1)))) (8)))) = _
    norm_num
    ring
  rw [← e6]
  have hmv := familyAtInt_bit hmem (generatedRoot.w_247_0 ctx + ((i + 1 : Nat) : Int))
  rw [← e6] at hmv
  have h16 : sequential_generatedRoot_386.w_16_0 (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((generatedRoot.w_26_0 ctx), ((generatedRoot.w_245_0 ctx), ((generatedRoot.w_247_0 ctx), ((generatedRoot.w_322_0 ctx), ((generatedRoot.w_322_1 ctx), ((generatedRoot.w_322_2 ctx), ((generatedRoot.w_322_3 ctx), ((generatedRoot.w_79_4 ctx), ((generatedRoot.w_116_0 ctx), ((generatedRoot.w_79_5 ctx), ((generatedRoot.w_126_0 ctx), ((generatedRoot.w_140_0 ctx), ((generatedRoot.w_82_0 ctx), ((generatedRoot.w_345_0 ctx), ((generatedRoot.w_347_0 ctx), ((generatedRoot.w_351_0 ctx), ((generatedRoot.w_322_4 ctx), ((generatedRoot.w_79_13 ctx), ((generatedRoot.w_322_5 ctx), ()))))))))))))))))))))))))), w⟩ : sequential_generatedRoot_386.Ctx backend hashModel params i) = 0 := by
    show sequential_generatedRoot_386.w_6_0 (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((generatedRoot.w_26_0 ctx), ((generatedRoot.w_245_0 ctx), ((generatedRoot.w_247_0 ctx), ((generatedRoot.w_322_0 ctx), ((generatedRoot.w_322_1 ctx), ((generatedRoot.w_322_2 ctx), ((generatedRoot.w_322_3 ctx), ((generatedRoot.w_79_4 ctx), ((generatedRoot.w_116_0 ctx), ((generatedRoot.w_79_5 ctx), ((generatedRoot.w_126_0 ctx), ((generatedRoot.w_140_0 ctx), ((generatedRoot.w_82_0 ctx), ((generatedRoot.w_345_0 ctx), ((generatedRoot.w_347_0 ctx), ((generatedRoot.w_351_0 ctx), ((generatedRoot.w_322_4 ctx), ((generatedRoot.w_79_13 ctx), ((generatedRoot.w_322_5 ctx), ()))))))))))))))))))))))))), w⟩ : sequential_generatedRoot_386.Ctx backend hashModel params i) % 1 = 0
    exact Int.emod_one _
  have h55 : sequential_generatedRoot_386.w_55_0 (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((generatedRoot.w_26_0 ctx), ((generatedRoot.w_245_0 ctx), ((generatedRoot.w_247_0 ctx), ((generatedRoot.w_322_0 ctx), ((generatedRoot.w_322_1 ctx), ((generatedRoot.w_322_2 ctx), ((generatedRoot.w_322_3 ctx), ((generatedRoot.w_79_4 ctx), ((generatedRoot.w_116_0 ctx), ((generatedRoot.w_79_5 ctx), ((generatedRoot.w_126_0 ctx), ((generatedRoot.w_140_0 ctx), ((generatedRoot.w_82_0 ctx), ((generatedRoot.w_345_0 ctx), ((generatedRoot.w_347_0 ctx), ((generatedRoot.w_351_0 ctx), ((generatedRoot.w_322_4 ctx), ((generatedRoot.w_79_13 ctx), ((generatedRoot.w_322_5 ctx), ()))))))))))))))))))))))))), w⟩ : sequential_generatedRoot_386.Ctx backend hashModel params i) = 0 := by
    show sequential_generatedRoot_386.w_6_0 (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((generatedRoot.w_26_0 ctx), ((generatedRoot.w_245_0 ctx), ((generatedRoot.w_247_0 ctx), ((generatedRoot.w_322_0 ctx), ((generatedRoot.w_322_1 ctx), ((generatedRoot.w_322_2 ctx), ((generatedRoot.w_322_3 ctx), ((generatedRoot.w_79_4 ctx), ((generatedRoot.w_116_0 ctx), ((generatedRoot.w_79_5 ctx), ((generatedRoot.w_126_0 ctx), ((generatedRoot.w_140_0 ctx), ((generatedRoot.w_82_0 ctx), ((generatedRoot.w_345_0 ctx), ((generatedRoot.w_347_0 ctx), ((generatedRoot.w_351_0 ctx), ((generatedRoot.w_322_4 ctx), ((generatedRoot.w_79_13 ctx), ((generatedRoot.w_322_5 ctx), ()))))))))))))))))))))))))), w⟩ : sequential_generatedRoot_386.Ctx backend hashModel params i) % 1 = 0
    exact Int.emod_one _
  have hpub0 : generatedRoot.w_116_0 ctx = generatedRoot.w_79_10 ctx 0 :=
    familyGetStatic_eq (k := 0) (by norm_num) F0.h116_0
  have hpub1 : generatedRoot.w_126_0 ctx = generatedRoot.w_79_11 ctx 0 :=
    familyGetStatic_eq (k := 0) (by norm_num) F1.h126_0
  refine ⟨?_, ?_⟩
  · have hlab := S.label 0
    rw [hle] at hlab
    have h17 : sequential_generatedRoot_386.w_17_0 (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((generatedRoot.w_26_0 ctx), ((generatedRoot.w_245_0 ctx), ((generatedRoot.w_247_0 ctx), ((generatedRoot.w_322_0 ctx), ((generatedRoot.w_322_1 ctx), ((generatedRoot.w_322_2 ctx), ((generatedRoot.w_322_3 ctx), ((generatedRoot.w_79_4 ctx), ((generatedRoot.w_116_0 ctx), ((generatedRoot.w_79_5 ctx), ((generatedRoot.w_126_0 ctx), ((generatedRoot.w_140_0 ctx), ((generatedRoot.w_82_0 ctx), ((generatedRoot.w_345_0 ctx), ((generatedRoot.w_347_0 ctx), ((generatedRoot.w_351_0 ctx), ((generatedRoot.w_322_4 ctx), ((generatedRoot.w_79_13 ctx), ((generatedRoot.w_322_5 ctx), ()))))))))))))))))))))))))), w⟩ : sequential_generatedRoot_386.Ctx backend hashModel params i) = generatedRoot.w_79_4 ctx 0 := by
      rw [familyGetDynamic_at L0.h17_0, h16]
      rfl
    have h21 : sequential_generatedRoot_386.w_21_0 (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((generatedRoot.w_26_0 ctx), ((generatedRoot.w_245_0 ctx), ((generatedRoot.w_247_0 ctx), ((generatedRoot.w_322_0 ctx), ((generatedRoot.w_322_1 ctx), ((generatedRoot.w_322_2 ctx), ((generatedRoot.w_322_3 ctx), ((generatedRoot.w_79_4 ctx), ((generatedRoot.w_116_0 ctx), ((generatedRoot.w_79_5 ctx), ((generatedRoot.w_126_0 ctx), ((generatedRoot.w_140_0 ctx), ((generatedRoot.w_82_0 ctx), ((generatedRoot.w_345_0 ctx), ((generatedRoot.w_347_0 ctx), ((generatedRoot.w_351_0 ctx), ((generatedRoot.w_322_4 ctx), ((generatedRoot.w_79_13 ctx), ((generatedRoot.w_322_5 ctx), ()))))))))))))))))))))))))), w⟩ : sequential_generatedRoot_386.Ctx backend hashModel params i) = generatedRoot.w_79_5 ctx 0 := by
      rw [familyGetDynamic_at L0.h21_0, h16]
      rfl
    have h19 := L0.h19_0
    have h23 := L0.h23_0
    rw [h17] at h19
    rw [h21] at h23
    have e18 : sequential_generatedRoot_386.w_18_0 (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((generatedRoot.w_26_0 ctx), ((generatedRoot.w_245_0 ctx), ((generatedRoot.w_247_0 ctx), ((generatedRoot.w_322_0 ctx), ((generatedRoot.w_322_1 ctx), ((generatedRoot.w_322_2 ctx), ((generatedRoot.w_322_3 ctx), ((generatedRoot.w_79_4 ctx), ((generatedRoot.w_116_0 ctx), ((generatedRoot.w_79_5 ctx), ((generatedRoot.w_126_0 ctx), ((generatedRoot.w_140_0 ctx), ((generatedRoot.w_82_0 ctx), ((generatedRoot.w_345_0 ctx), ((generatedRoot.w_347_0 ctx), ((generatedRoot.w_351_0 ctx), ((generatedRoot.w_322_4 ctx), ((generatedRoot.w_79_13 ctx), ((generatedRoot.w_322_5 ctx), ()))))))))))))))))))))))))), w⟩ : sequential_generatedRoot_386.Ctx backend hashModel params i) = generatedRoot.w_79_10 ctx 0 := hpub0
    have e22 : sequential_generatedRoot_386.w_22_0 (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((generatedRoot.w_26_0 ctx), ((generatedRoot.w_245_0 ctx), ((generatedRoot.w_247_0 ctx), ((generatedRoot.w_322_0 ctx), ((generatedRoot.w_322_1 ctx), ((generatedRoot.w_322_2 ctx), ((generatedRoot.w_322_3 ctx), ((generatedRoot.w_79_4 ctx), ((generatedRoot.w_116_0 ctx), ((generatedRoot.w_79_5 ctx), ((generatedRoot.w_126_0 ctx), ((generatedRoot.w_140_0 ctx), ((generatedRoot.w_82_0 ctx), ((generatedRoot.w_345_0 ctx), ((generatedRoot.w_347_0 ctx), ((generatedRoot.w_351_0 ctx), ((generatedRoot.w_322_4 ctx), ((generatedRoot.w_79_13 ctx), ((generatedRoot.w_322_5 ctx), ()))))))))))))))))))))))))), w⟩ : sequential_generatedRoot_386.Ctx backend hashModel params i) = generatedRoot.w_79_11 ctx 0 := hpub1
    rw [e18] at h19
    rw [e22] at h23
    exact slot_rows (lab := ![generatedRoot.w_79_4 ctx 0, generatedRoot.w_79_5 ctx 0])
      (pub := ![generatedRoot.w_79_10 ctx 0, generatedRoot.w_79_11 ctx 0]) hlab S.pub hmv h19 h23
  · have h56 : sequential_generatedRoot_386.w_56_0 (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((generatedRoot.w_26_0 ctx), ((generatedRoot.w_245_0 ctx), ((generatedRoot.w_247_0 ctx), ((generatedRoot.w_322_0 ctx), ((generatedRoot.w_322_1 ctx), ((generatedRoot.w_322_2 ctx), ((generatedRoot.w_322_3 ctx), ((generatedRoot.w_79_4 ctx), ((generatedRoot.w_116_0 ctx), ((generatedRoot.w_79_5 ctx), ((generatedRoot.w_126_0 ctx), ((generatedRoot.w_140_0 ctx), ((generatedRoot.w_82_0 ctx), ((generatedRoot.w_345_0 ctx), ((generatedRoot.w_347_0 ctx), ((generatedRoot.w_351_0 ctx), ((generatedRoot.w_322_4 ctx), ((generatedRoot.w_79_13 ctx), ((generatedRoot.w_322_5 ctx), ()))))))))))))))))))))))))), w⟩ : sequential_generatedRoot_386.Ctx backend hashModel params i) = generatedRoot.w_79_13 ctx 0 := by
      rw [familyGetDynamic_at L2.h56_0, h55]
      rfl
    have h58 := L2.h58_0
    rw [h56, hlp] at h58
    exact slot_payload rfl h58

/-- **Stage two of member `0`**: on the stage-one encoding of `X^a (t, 1) G`, the bucket encodes
`X^(slotExp e mv_k) X^a (t, 1) G` for the selected slot `k`. -/
theorem prf2_member0 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} (ctx : generatedRoot.Ctx backend hashModel params) {outputs : Int}
    (hbody : generatedRoot.body backend hashModel params ctx.inputs outputs ctx.witness)
    {L : MxxRuntime.RegularLayout modulus_0} (hL : backend.regularLayout modulus_0 8 = some L)
    (hexact : L.droppedModuli = 0) (hm : 1 * L.digitCount = 25)
    {G : ExactMatrix modulus_0 8 1 25} {sm tp : ErrorPoly 8} {z B e : Nat}
    {labelPayload : Fin 1 → ErrorPoly 8} {anchor : Fin 2 → ExactMatrix modulus_0 8 1 54}
    (S : lastInput ctx G sm tp z B labelPayload anchor) (hle : labelPayload 0 = Xe e)
    (hlp : generatedRoot.w_79_13 ctx 0 = fun _ _ ↦ reducePoly modulus_0 8 (Xe e))
    (hG : gadgetMatrixRuns backend 4096 25 G)
    (hmem : ∀ k, generatedRoot.w_245_0 ctx k = 0 ∨ generatedRoot.w_245_0 ctx k = 1)
    {a : Nat} {Bs : Nat}
    (hacc : Rel sm ![![generatedRoot.w_322_0 ctx, generatedRoot.w_322_1 ctx],
        ![generatedRoot.w_322_2 ctx, generatedRoot.w_322_3 ctx]]
      (fun j ↦ reducePoly modulus_0 8 (Xe a * unitPair tp j) • G)
      ![generatedRoot.w_322_4 ctx, generatedRoot.w_322_5 ctx] Bs)
    (sel : Nat → Int)
    (hrhs0 : ∀ j, reducePoly modulus_0 8 tp • site_generatedRoot_384.top ctx j +
      site_generatedRoot_384.bot ctx j = reducePoly modulus_0 8 ((sel 0 : ErrorPoly 8) * unitPair tp j) • G)
    (hrhs1 : ∀ (cur : (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × Unit) (w : sequential_generatedRoot_386.Witness) {o : (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × Unit},
      sequential_generatedRoot_386.body backend hashModel params 0 (cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((generatedRoot.w_26_0 ctx), ((generatedRoot.w_245_0 ctx), ((generatedRoot.w_247_0 ctx), ((generatedRoot.w_322_0 ctx), ((generatedRoot.w_322_1 ctx), ((generatedRoot.w_322_2 ctx), ((generatedRoot.w_322_3 ctx), ((generatedRoot.w_79_4 ctx), ((generatedRoot.w_116_0 ctx), ((generatedRoot.w_79_5 ctx), ((generatedRoot.w_126_0 ctx), ((generatedRoot.w_140_0 ctx), ((generatedRoot.w_82_0 ctx), ((generatedRoot.w_345_0 ctx), ((generatedRoot.w_347_0 ctx), ((generatedRoot.w_351_0 ctx), ((generatedRoot.w_322_4 ctx), ((generatedRoot.w_79_13 ctx), ((generatedRoot.w_322_5 ctx), ()))))))))))))))))))))))))) o w →
      ∀ j, reducePoly modulus_0 8 tp • site_sequential_generatedRoot_386_88.top (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((generatedRoot.w_26_0 ctx), ((generatedRoot.w_245_0 ctx), ((generatedRoot.w_247_0 ctx), ((generatedRoot.w_322_0 ctx), ((generatedRoot.w_322_1 ctx), ((generatedRoot.w_322_2 ctx), ((generatedRoot.w_322_3 ctx), ((generatedRoot.w_79_4 ctx), ((generatedRoot.w_116_0 ctx), ((generatedRoot.w_79_5 ctx), ((generatedRoot.w_126_0 ctx), ((generatedRoot.w_140_0 ctx), ((generatedRoot.w_82_0 ctx), ((generatedRoot.w_345_0 ctx), ((generatedRoot.w_347_0 ctx), ((generatedRoot.w_351_0 ctx), ((generatedRoot.w_322_4 ctx), ((generatedRoot.w_79_13 ctx), ((generatedRoot.w_322_5 ctx), ()))))))))))))))))))))))))), w⟩ : sequential_generatedRoot_386.Ctx backend hashModel params 0) j +
        site_sequential_generatedRoot_386_88.bot (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((generatedRoot.w_26_0 ctx), ((generatedRoot.w_245_0 ctx), ((generatedRoot.w_247_0 ctx), ((generatedRoot.w_322_0 ctx), ((generatedRoot.w_322_1 ctx), ((generatedRoot.w_322_2 ctx), ((generatedRoot.w_322_3 ctx), ((generatedRoot.w_79_4 ctx), ((generatedRoot.w_116_0 ctx), ((generatedRoot.w_79_5 ctx), ((generatedRoot.w_126_0 ctx), ((generatedRoot.w_140_0 ctx), ((generatedRoot.w_82_0 ctx), ((generatedRoot.w_345_0 ctx), ((generatedRoot.w_347_0 ctx), ((generatedRoot.w_351_0 ctx), ((generatedRoot.w_322_4 ctx), ((generatedRoot.w_79_13 ctx), ((generatedRoot.w_322_5 ctx), ()))))))))))))))))))))))))), w⟩ : sequential_generatedRoot_386.Ctx backend hashModel params 0) j =
        reducePoly modulus_0 8 ((sel 1 : ErrorPoly 8) * unitPair tp j) • G)
    {k : Fin 2} (hk : sel k = 1) (hother : ∀ i : Fin 2, i ≠ k → sel i = 0) :
    Rel sm ![![generatedRoot.w_386_0 ctx, generatedRoot.w_386_1 ctx],
        ![generatedRoot.w_386_2 ctx, generatedRoot.w_386_3 ctx]]
      (fun j ↦ reducePoly modulus_0 8 ((Xe (slotExp e (familyAtInt (generatedRoot.w_245_0 ctx)
        (generatedRoot.w_247_0 ctx + ((k : Nat) : Int)))) * Xe a) * unitPair tp j) • G)
      ![generatedRoot.w_386_4 ctx, generatedRoot.w_386_5 ctx]
      (2 * ((25 + 25) * 8 * (((25 + 25) * 8 * B * (L.base / 2) + 1 * Bs)) * (L.base / 2) + 8 * 1 * 0)) := by
  have F8 := (generatedRoot.facts ctx hbody).c8
  have e250 : generatedRoot.w_250_0 ctx = familyAtInt (generatedRoot.w_245_0 ctx)
      (generatedRoot.w_247_0 ctx + ((0 : Nat) : Int)) := by
    rw [familyGetDynamic_at F8.h250_0]
    congr 1
  have hmv0 := familyAtInt_bit hmem (generatedRoot.w_247_0 ctx + ((0 : Nat) : Int))
  rw [← e250] at hmv0
  obtain ⟨hpub, hpay⟩ := prf2_slot0 ctx hbody S hle hlp hmv0
  rw [e250] at hpub hpay
  refine bucket_sum_generatedRoot_386 ctx hbody hL hexact hm hG
    (α := fun n ↦ Xe (slotExp e (familyAtInt (generatedRoot.w_245_0 ctx)
      (generatedRoot.w_247_0 ctx + ((n : Nat) : Int))))) (K := 1) sel
    (fun _ ↦ smulGain_root_pow (n := 8) (by norm_num) _)
    (fun _ ↦ by rw [← pow_add]; exact polyNorm_Xe (n := 8) (by norm_num) _)
    hpub hacc hpay (eB := fun _ ↦ 0)
    (fun j ↦ by rw [reduceMatrix_zero', add_zero]; exact hrhs0 j) (fun _ ↦ coeffBound_zero')
    (fun i hi cur w o hb ↦ ?_) hk hother
  obtain rfl : i = 0 := by omega
  obtain ⟨h1, h3⟩ := prf2_slot_loop ctx hbody S hle hlp hmem cur w hb
  exact ⟨h1, hacc, h3, fun _ ↦ 0, fun _ ↦ coeffBound_zero',
    fun j ↦ by rw [reduceMatrix_zero', add_zero]; exact hrhs1 cur w hb j⟩

end Stage_evaluate
