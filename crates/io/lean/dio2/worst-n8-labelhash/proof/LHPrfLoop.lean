import LHPrfLast

/-!
# The PRF of the decoder smudge's members `1..7`

Member `m = i + 1` of the decoder smudge is iteration `i` of the member loop
`sequential_generatedRoot_451`; its PRF stages read the slots `16 x + 2 m + s` of the stage tables.
The lemmas here mirror `LHPrfLast` for a member-loop context `c4` whose inputs are the root's.
-/

set_option maxHeartbeats 4000000
set_option autoImplicit false

namespace Stage_evaluate

open Mxx.Primitives MxxRuntime MxxExponentLut LHProof

/-- The slot offset `2 m` of member `m = i + 1`. -/
theorem member_off {i : Nat} (hi : i < 7) :
    (2 * Int.fdiv ((1 + Int.ofNat i) + 0 * Int.fdiv 8 1) 8 + 2 * Int.fmod ((1 + Int.ofNat i) + 0 * Int.fdiv 8 1) 8) =
      2 * ((i + 1 : Nat) : Int) := by
  interval_cases i <;> decide

/-- The member loop's inputs are the root's. -/
theorem c4_in {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} (ctx : generatedRoot.Ctx backend hashModel params) {i : Nat}
    (c4 : sequential_generatedRoot_451.Ctx backend hashModel params i)
    (cur : (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × Unit) (hc4 : c4.inputs = (cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((generatedRoot.w_233_0 ctx), ((generatedRoot.w_235_0 ctx), ((generatedRoot.w_239_0 ctx), ((generatedRoot.w_241_0 ctx), ((generatedRoot.w_243_0 ctx), ((generatedRoot.w_26_0 ctx), ((generatedRoot.w_26_0 ctx), ((generatedRoot.w_245_0 ctx), ((generatedRoot.w_247_0 ctx), ((generatedRoot.w_251_0 ctx), ((generatedRoot.w_253_0 ctx), ((generatedRoot.w_26_0 ctx), ((generatedRoot.w_79_4 ctx), ((generatedRoot.w_116_0 ctx), ((generatedRoot.w_79_5 ctx), ((generatedRoot.w_126_0 ctx), ((generatedRoot.w_140_0 ctx), ((generatedRoot.w_82_0 ctx), ((generatedRoot.w_279_0 ctx), ((generatedRoot.w_281_0 ctx), ((generatedRoot.w_285_0 ctx), ((generatedRoot.w_290_0 ctx), ((generatedRoot.w_79_13 ctx), ((generatedRoot.w_302_0 ctx), ((generatedRoot.w_345_0 ctx), ((generatedRoot.w_347_0 ctx), ((generatedRoot.w_351_0 ctx), ((generatedRoot.w_79_8 ctx), ((generatedRoot.w_79_9 ctx), ())))))))))))))))))))))))))))))))))))) :
    sequential_generatedRoot_451.w_2_0 c4 = generatedRoot.w_233_0 ctx ∧
      sequential_generatedRoot_451.w_3_0 c4 = generatedRoot.w_235_0 ctx ∧
      sequential_generatedRoot_451.w_7_0 c4 = generatedRoot.w_239_0 ctx ∧
      sequential_generatedRoot_451.w_9_0 c4 = generatedRoot.w_241_0 ctx ∧
      sequential_generatedRoot_451.w_11_0 c4 = generatedRoot.w_243_0 ctx ∧
      sequential_generatedRoot_451.w_13_0 c4 = generatedRoot.w_26_0 ctx ∧
      sequential_generatedRoot_451.w_14_0 c4 = generatedRoot.w_26_0 ctx ∧
      sequential_generatedRoot_451.w_15_0 c4 = generatedRoot.w_245_0 ctx ∧
      sequential_generatedRoot_451.w_16_0 c4 = generatedRoot.w_247_0 ctx ∧
      sequential_generatedRoot_451.w_20_0 c4 = generatedRoot.w_251_0 ctx ∧
      sequential_generatedRoot_451.w_21_0 c4 = generatedRoot.w_253_0 ctx ∧
      sequential_generatedRoot_451.w_25_0 c4 = generatedRoot.w_26_0 ctx ∧
      sequential_generatedRoot_451.w_29_0 c4 = generatedRoot.w_79_4 ctx ∧
      sequential_generatedRoot_451.w_33_0 c4 = generatedRoot.w_116_0 ctx ∧
      sequential_generatedRoot_451.w_35_0 c4 = generatedRoot.w_79_5 ctx ∧
      sequential_generatedRoot_451.w_37_0 c4 = generatedRoot.w_126_0 ctx ∧
      sequential_generatedRoot_451.w_51_0 c4 = generatedRoot.w_140_0 ctx ∧
      sequential_generatedRoot_451.w_52_0 c4 = generatedRoot.w_82_0 ctx ∧
      sequential_generatedRoot_451.w_54_0 c4 = generatedRoot.w_279_0 ctx ∧
      sequential_generatedRoot_451.w_55_0 c4 = generatedRoot.w_281_0 ctx ∧
      sequential_generatedRoot_451.w_59_0 c4 = generatedRoot.w_285_0 ctx ∧
      sequential_generatedRoot_451.w_64_0 c4 = generatedRoot.w_290_0 ctx ∧
      sequential_generatedRoot_451.w_68_0 c4 = generatedRoot.w_79_13 ctx ∧
      sequential_generatedRoot_451.w_77_0 c4 = generatedRoot.w_302_0 ctx ∧
      sequential_generatedRoot_451.w_120_0 c4 = generatedRoot.w_345_0 ctx ∧
      sequential_generatedRoot_451.w_121_0 c4 = generatedRoot.w_347_0 ctx ∧
      sequential_generatedRoot_451.w_125_0 c4 = generatedRoot.w_351_0 ctx ∧
      sequential_generatedRoot_451.w_161_0 c4 = generatedRoot.w_79_8 ctx ∧
      sequential_generatedRoot_451.w_162_0 c4 = generatedRoot.w_79_9 ctx := by
  simp only [sequential_generatedRoot_451.w_2_0, sequential_generatedRoot_451.w_3_0, sequential_generatedRoot_451.w_7_0, sequential_generatedRoot_451.w_9_0, sequential_generatedRoot_451.w_11_0, sequential_generatedRoot_451.w_13_0, sequential_generatedRoot_451.w_14_0, sequential_generatedRoot_451.w_15_0, sequential_generatedRoot_451.w_16_0, sequential_generatedRoot_451.w_20_0, sequential_generatedRoot_451.w_21_0, sequential_generatedRoot_451.w_25_0, sequential_generatedRoot_451.w_29_0, sequential_generatedRoot_451.w_33_0, sequential_generatedRoot_451.w_35_0, sequential_generatedRoot_451.w_37_0, sequential_generatedRoot_451.w_51_0, sequential_generatedRoot_451.w_52_0, sequential_generatedRoot_451.w_54_0, sequential_generatedRoot_451.w_55_0, sequential_generatedRoot_451.w_59_0, sequential_generatedRoot_451.w_64_0, sequential_generatedRoot_451.w_68_0, sequential_generatedRoot_451.w_77_0, sequential_generatedRoot_451.w_120_0, sequential_generatedRoot_451.w_121_0, sequential_generatedRoot_451.w_125_0, sequential_generatedRoot_451.w_161_0, sequential_generatedRoot_451.w_162_0, hc4, and_self]

/-- The slot inputs of stage one of member `i + 1`, slot `0` (`site_sequential_generatedRoot_451_75`). -/
theorem prf1L_slot0 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} (ctx : generatedRoot.Ctx backend hashModel params) {outputs : Int}
    (hbody : generatedRoot.body backend hashModel params ctx.inputs outputs ctx.witness)
    {G : ExactMatrix modulus_0 8 1 25} {sm tp : ErrorPoly 8} {z B e : Nat}
    {labelPayload : Fin 1 → ErrorPoly 8} {anchor : Fin 2 → ExactMatrix modulus_0 8 1 54}
    (S : lastInput ctx G sm tp z B labelPayload anchor) (hle : labelPayload 0 = Xe e)
    (hlp : generatedRoot.w_79_13 ctx 0 = fun _ _ ↦ reducePoly modulus_0 8 (Xe e))
    (hmem : ∀ k, generatedRoot.w_251_0 ctx k = 0 ∨ generatedRoot.w_251_0 ctx k = 1)
    {i : Nat} (hi : i < 7) (c4 : sequential_generatedRoot_451.Ctx backend hashModel params i)
    (cur : (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × Unit) (hc4 : c4.inputs = (cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((generatedRoot.w_233_0 ctx), ((generatedRoot.w_235_0 ctx), ((generatedRoot.w_239_0 ctx), ((generatedRoot.w_241_0 ctx), ((generatedRoot.w_243_0 ctx), ((generatedRoot.w_26_0 ctx), ((generatedRoot.w_26_0 ctx), ((generatedRoot.w_245_0 ctx), ((generatedRoot.w_247_0 ctx), ((generatedRoot.w_251_0 ctx), ((generatedRoot.w_253_0 ctx), ((generatedRoot.w_26_0 ctx), ((generatedRoot.w_79_4 ctx), ((generatedRoot.w_116_0 ctx), ((generatedRoot.w_79_5 ctx), ((generatedRoot.w_126_0 ctx), ((generatedRoot.w_140_0 ctx), ((generatedRoot.w_82_0 ctx), ((generatedRoot.w_279_0 ctx), ((generatedRoot.w_281_0 ctx), ((generatedRoot.w_285_0 ctx), ((generatedRoot.w_290_0 ctx), ((generatedRoot.w_79_13 ctx), ((generatedRoot.w_302_0 ctx), ((generatedRoot.w_345_0 ctx), ((generatedRoot.w_347_0 ctx), ((generatedRoot.w_351_0 ctx), ((generatedRoot.w_79_8 ctx), ((generatedRoot.w_79_9 ctx), ()))))))))))))))))))))))))))))))))))))
    {o : (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × Unit}
    (hb : sequential_generatedRoot_451.body backend hashModel params i c4.inputs o c4.witness) :
    Rel sm (site_sequential_generatedRoot_451_75.Aa c4)
        (fun j ↦ reducePoly modulus_0 8 (Xe (slotExp e (familyAtInt (generatedRoot.w_251_0 ctx)
          (generatedRoot.w_253_0 ctx + 2 * ((i + 1 : Nat) : Int) + ((0 : Nat) : Int)))) * unitPair sm j) • G)
        (site_sequential_generatedRoot_451_75.ca c4) B ∧
      Rel sm (site_sequential_generatedRoot_451_75.As c4) (fun j ↦ reducePoly modulus_0 8 (Xe 0 * unitPair tp j) • G)
        (site_sequential_generatedRoot_451_75.cs c4) B ∧
      site_sequential_generatedRoot_451_75.payload c4 =
        fun _ _ ↦ reducePoly modulus_0 8 (Xe (slotExp e (familyAtInt (generatedRoot.w_251_0 ctx)
          (generatedRoot.w_253_0 ctx + 2 * ((i + 1 : Nat) : Int) + ((0 : Nat) : Int))))) := by
  have i20 : sequential_generatedRoot_451.w_20_0 c4 = generatedRoot.w_251_0 ctx := by
    simp only [sequential_generatedRoot_451.w_20_0, hc4]
  have i21 : sequential_generatedRoot_451.w_21_0 c4 = generatedRoot.w_253_0 ctx := by
    simp only [sequential_generatedRoot_451.w_21_0, hc4]
  have i29 : sequential_generatedRoot_451.w_29_0 c4 = generatedRoot.w_79_4 ctx := by
    simp only [sequential_generatedRoot_451.w_29_0, hc4]
  have i33 : sequential_generatedRoot_451.w_33_0 c4 = generatedRoot.w_116_0 ctx := by
    simp only [sequential_generatedRoot_451.w_33_0, hc4]
  have i35 : sequential_generatedRoot_451.w_35_0 c4 = generatedRoot.w_79_5 ctx := by
    simp only [sequential_generatedRoot_451.w_35_0, hc4]
  have i37 : sequential_generatedRoot_451.w_37_0 c4 = generatedRoot.w_126_0 ctx := by
    simp only [sequential_generatedRoot_451.w_37_0, hc4]
  have i64 : sequential_generatedRoot_451.w_64_0 c4 = generatedRoot.w_290_0 ctx := by
    simp only [sequential_generatedRoot_451.w_64_0, hc4]
  have i68 : sequential_generatedRoot_451.w_68_0 c4 = generatedRoot.w_79_13 ctx := by
    simp only [sequential_generatedRoot_451.w_68_0, hc4]
  have i77 : sequential_generatedRoot_451.w_77_0 c4 = generatedRoot.w_302_0 ctx := by
    simp only [sequential_generatedRoot_451.w_77_0, hc4]
  have i14 : sequential_generatedRoot_451.w_14_0 c4 = generatedRoot.w_26_0 ctx := by
    simp only [sequential_generatedRoot_451.w_14_0, hc4]
  have i25 : sequential_generatedRoot_451.w_25_0 c4 = generatedRoot.w_26_0 ctx := by
    simp only [sequential_generatedRoot_451.w_25_0, hc4]
  have F := generatedRoot.facts ctx hbody
  have F0 := F.c0
  have F1 := F.c1
  have F10 := F.c10
  have F11 := F.c11
  have L := sequential_generatedRoot_451.facts _ hb
  have L0 := L.c0
  have L1 := L.c1
  have L3 := L.c3
  have e24 : sequential_generatedRoot_451.w_24_0 c4 = familyAtInt (generatedRoot.w_251_0 ctx)
      (generatedRoot.w_253_0 ctx + 2 * ((i + 1 : Nat) : Int) + ((0 : Nat) : Int)) := by
    rw [familyGetDynamic_at L0.h24_0, i20]
    congr 1
    show sequential_generatedRoot_451.w_21_0 c4 + sequential_generatedRoot_451.w_22_0 c4 = _
    rw [i21, show sequential_generatedRoot_451.w_22_0 c4 = 2 * ((i + 1 : Nat) : Int) from member_off hi]
    simp
  rw [← e24]
  have hmv := familyAtInt_bit hmem (generatedRoot.w_253_0 ctx + 2 * ((i + 1 : Nat) : Int) + ((0 : Nat) : Int))
  rw [← e24] at hmv
  have h31 : sequential_generatedRoot_451.w_31_0 c4 = 0 := by
    show sequential_generatedRoot_451.w_24_0 c4 % 1 = 0
    exact Int.emod_one _
  have h70 : sequential_generatedRoot_451.w_70_0 c4 = 0 := by
    show sequential_generatedRoot_451.w_24_0 c4 % 1 = 0
    exact Int.emod_one _
  have hpub0 : generatedRoot.w_116_0 ctx = generatedRoot.w_79_10 ctx 0 :=
    familyGetStatic_eq (k := 0) (by norm_num) F0.h116_0
  have hpub1 : generatedRoot.w_126_0 ctx = generatedRoot.w_79_11 ctx 0 :=
    familyGetStatic_eq (k := 0) (by norm_num) F1.h126_0
  refine ⟨?_, ?_, ?_⟩
  · have hlab := S.label 0
    rw [hle] at hlab
    have h32 : sequential_generatedRoot_451.w_32_0 c4 = generatedRoot.w_79_4 ctx 0 := by
      rw [familyGetDynamic_at L0.h32_0, h31, i29]
      rfl
    have h36 : sequential_generatedRoot_451.w_36_0 c4 = generatedRoot.w_79_5 ctx 0 := by
      rw [familyGetDynamic_at L1.h36_0, h31, i35]
      rfl
    have h34 := L1.h34_0
    have h38 := L1.h38_0
    rw [h32] at h34
    rw [h36] at h38
    have e33 : sequential_generatedRoot_451.w_33_0 c4 = generatedRoot.w_79_10 ctx 0 := i33.trans hpub0
    have e37 : sequential_generatedRoot_451.w_37_0 c4 = generatedRoot.w_79_11 ctx 0 := i37.trans hpub1
    rw [e33] at h34
    rw [e37] at h38
    have hA : site_sequential_generatedRoot_451_75.Aa c4 = rootKey hashModel (generatedRoot.w_26_0 ctx)
        tagLabel [.bytes wMember, .integer (sequential_generatedRoot_451.w_24_0 c4)] 1 := by
      simp only [site_sequential_generatedRoot_451_75.Aa, i14]
      rfl
    rw [hA]
    exact slot_rows (lab := ![generatedRoot.w_79_4 ctx 0, generatedRoot.w_79_5 ctx 0])
      (pub := ![generatedRoot.w_79_10 ctx 0, generatedRoot.w_79_11 ctx 0]) hlab S.pub hmv h34 h38
  · have hA : site_sequential_generatedRoot_451_75.As c4 = rootKey hashModel (generatedRoot.w_26_0 ctx)
        tagOnePrivate [] 1 := by
      simp only [site_sequential_generatedRoot_451_75.As, i25]
      rfl
    rw [hA]
    have hr : site_sequential_generatedRoot_451_75.cs c4 =
        ![generatedRoot.w_79_0 ctx 0, generatedRoot.w_79_1 ctx 0] := by
      simp only [site_sequential_generatedRoot_451_75.cs]
      rw [i64, i77,
        familyGetStatic_eq (k := 0) (by norm_num) F10.h290_0,
        familyGetStatic_eq (k := 0) (by norm_num) F11.h302_0]
      rfl
    rw [hr]
    simpa [Xe] using S.priv
  · have h71 : sequential_generatedRoot_451.w_71_0 c4 = generatedRoot.w_79_13 ctx 0 := by
      rw [familyGetDynamic_at L3.h71_0, h70, i68]
      rfl
    have h73 := L3.h73_0
    rw [h71, hlp] at h73
    exact slot_payload rfl h73

theorem member_off' {n i : Nat} (hn : n < 7) :
    ((1 + Int.ofNat i) + 2 * Int.fdiv ((1 + Int.ofNat n) + 0 * Int.fdiv 8 1) 8 +
      2 * Int.fmod ((1 + Int.ofNat n) + 0 * Int.fdiv 8 1) 8) =
      2 * ((n + 1 : Nat) : Int) + ((i + 1 : Nat) : Int) := by
  have h := member_off hn
  rw [add_assoc, h]
  simp only [Int.ofNat_eq_coe]
  push_cast
  ring

/-- The slot inputs of stage one of member `n + 1`, slot `i + 1` (`site_scope_1394_57`). -/
theorem prf1L_slot_loop {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} (ctx : generatedRoot.Ctx backend hashModel params) {outputs : Int}
    (hbody : generatedRoot.body backend hashModel params ctx.inputs outputs ctx.witness)
    {G : ExactMatrix modulus_0 8 1 25} {sm tp : ErrorPoly 8} {z B e : Nat}
    {labelPayload : Fin 1 → ErrorPoly 8} {anchor : Fin 2 → ExactMatrix modulus_0 8 1 54}
    (S : lastInput ctx G sm tp z B labelPayload anchor) (hle : labelPayload 0 = Xe e)
    (hlp : generatedRoot.w_79_13 ctx 0 = fun _ _ ↦ reducePoly modulus_0 8 (Xe e))
    (hmem : ∀ k, generatedRoot.w_251_0 ctx k = 0 ∨ generatedRoot.w_251_0 ctx k = 1)
    {n : Nat} (hn : n < 7) (c4 : sequential_generatedRoot_451.Ctx backend hashModel params n)
    (cur4 : (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × Unit) (hc4 : c4.inputs = (cur4.1, (cur4.2.1, (cur4.2.2.1, (cur4.2.2.2.1, (cur4.2.2.2.2.1, (cur4.2.2.2.2.2.1, ((generatedRoot.w_233_0 ctx), ((generatedRoot.w_235_0 ctx), ((generatedRoot.w_239_0 ctx), ((generatedRoot.w_241_0 ctx), ((generatedRoot.w_243_0 ctx), ((generatedRoot.w_26_0 ctx), ((generatedRoot.w_26_0 ctx), ((generatedRoot.w_245_0 ctx), ((generatedRoot.w_247_0 ctx), ((generatedRoot.w_251_0 ctx), ((generatedRoot.w_253_0 ctx), ((generatedRoot.w_26_0 ctx), ((generatedRoot.w_79_4 ctx), ((generatedRoot.w_116_0 ctx), ((generatedRoot.w_79_5 ctx), ((generatedRoot.w_126_0 ctx), ((generatedRoot.w_140_0 ctx), ((generatedRoot.w_82_0 ctx), ((generatedRoot.w_279_0 ctx), ((generatedRoot.w_281_0 ctx), ((generatedRoot.w_285_0 ctx), ((generatedRoot.w_290_0 ctx), ((generatedRoot.w_79_13 ctx), ((generatedRoot.w_302_0 ctx), ((generatedRoot.w_345_0 ctx), ((generatedRoot.w_347_0 ctx), ((generatedRoot.w_351_0 ctx), ((generatedRoot.w_79_8 ctx), ((generatedRoot.w_79_9 ctx), ()))))))))))))))))))))))))))))))))))))
    {i : Nat} (cur : (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × Unit) (w : scope_1394.Witness) {o : (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × Unit}
    (hb : scope_1394.body backend hashModel params n i (cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((sequential_generatedRoot_451.w_14_0 c4), ((sequential_generatedRoot_451.w_20_0 c4), ((sequential_generatedRoot_451.w_21_0 c4), ((sequential_generatedRoot_451.w_25_0 c4), ((sequential_generatedRoot_451.w_29_0 c4), ((sequential_generatedRoot_451.w_33_0 c4), ((sequential_generatedRoot_451.w_35_0 c4), ((sequential_generatedRoot_451.w_37_0 c4), ((sequential_generatedRoot_451.w_51_0 c4), ((sequential_generatedRoot_451.w_52_0 c4), ((sequential_generatedRoot_451.w_54_0 c4), ((sequential_generatedRoot_451.w_55_0 c4), ((sequential_generatedRoot_451.w_59_0 c4), ((sequential_generatedRoot_451.w_64_0 c4), ((sequential_generatedRoot_451.w_68_0 c4), ((sequential_generatedRoot_451.w_77_0 c4), ())))))))))))))))))))))) o w) :
    Rel sm (site_scope_1394_57.Aa (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((sequential_generatedRoot_451.w_14_0 c4), ((sequential_generatedRoot_451.w_20_0 c4), ((sequential_generatedRoot_451.w_21_0 c4), ((sequential_generatedRoot_451.w_25_0 c4), ((sequential_generatedRoot_451.w_29_0 c4), ((sequential_generatedRoot_451.w_33_0 c4), ((sequential_generatedRoot_451.w_35_0 c4), ((sequential_generatedRoot_451.w_37_0 c4), ((sequential_generatedRoot_451.w_51_0 c4), ((sequential_generatedRoot_451.w_52_0 c4), ((sequential_generatedRoot_451.w_54_0 c4), ((sequential_generatedRoot_451.w_55_0 c4), ((sequential_generatedRoot_451.w_59_0 c4), ((sequential_generatedRoot_451.w_64_0 c4), ((sequential_generatedRoot_451.w_68_0 c4), ((sequential_generatedRoot_451.w_77_0 c4), ())))))))))))))))))))))), w⟩ : scope_1394.Ctx backend hashModel params n i))
        (fun j ↦ reducePoly modulus_0 8 (Xe (slotExp e (familyAtInt (generatedRoot.w_251_0 ctx)
          (generatedRoot.w_253_0 ctx + 2 * ((n + 1 : Nat) : Int) + ((i + 1 : Nat) : Int)))) * unitPair sm j) • G)
        (site_scope_1394_57.ca (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((sequential_generatedRoot_451.w_14_0 c4), ((sequential_generatedRoot_451.w_20_0 c4), ((sequential_generatedRoot_451.w_21_0 c4), ((sequential_generatedRoot_451.w_25_0 c4), ((sequential_generatedRoot_451.w_29_0 c4), ((sequential_generatedRoot_451.w_33_0 c4), ((sequential_generatedRoot_451.w_35_0 c4), ((sequential_generatedRoot_451.w_37_0 c4), ((sequential_generatedRoot_451.w_51_0 c4), ((sequential_generatedRoot_451.w_52_0 c4), ((sequential_generatedRoot_451.w_54_0 c4), ((sequential_generatedRoot_451.w_55_0 c4), ((sequential_generatedRoot_451.w_59_0 c4), ((sequential_generatedRoot_451.w_64_0 c4), ((sequential_generatedRoot_451.w_68_0 c4), ((sequential_generatedRoot_451.w_77_0 c4), ())))))))))))))))))))))), w⟩ : scope_1394.Ctx backend hashModel params n i)) B ∧
      Rel sm (site_scope_1394_57.As (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((sequential_generatedRoot_451.w_14_0 c4), ((sequential_generatedRoot_451.w_20_0 c4), ((sequential_generatedRoot_451.w_21_0 c4), ((sequential_generatedRoot_451.w_25_0 c4), ((sequential_generatedRoot_451.w_29_0 c4), ((sequential_generatedRoot_451.w_33_0 c4), ((sequential_generatedRoot_451.w_35_0 c4), ((sequential_generatedRoot_451.w_37_0 c4), ((sequential_generatedRoot_451.w_51_0 c4), ((sequential_generatedRoot_451.w_52_0 c4), ((sequential_generatedRoot_451.w_54_0 c4), ((sequential_generatedRoot_451.w_55_0 c4), ((sequential_generatedRoot_451.w_59_0 c4), ((sequential_generatedRoot_451.w_64_0 c4), ((sequential_generatedRoot_451.w_68_0 c4), ((sequential_generatedRoot_451.w_77_0 c4), ())))))))))))))))))))))), w⟩ : scope_1394.Ctx backend hashModel params n i))
        (fun j ↦ reducePoly modulus_0 8 (Xe 0 * unitPair tp j) • G)
        (site_scope_1394_57.cs (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((sequential_generatedRoot_451.w_14_0 c4), ((sequential_generatedRoot_451.w_20_0 c4), ((sequential_generatedRoot_451.w_21_0 c4), ((sequential_generatedRoot_451.w_25_0 c4), ((sequential_generatedRoot_451.w_29_0 c4), ((sequential_generatedRoot_451.w_33_0 c4), ((sequential_generatedRoot_451.w_35_0 c4), ((sequential_generatedRoot_451.w_37_0 c4), ((sequential_generatedRoot_451.w_51_0 c4), ((sequential_generatedRoot_451.w_52_0 c4), ((sequential_generatedRoot_451.w_54_0 c4), ((sequential_generatedRoot_451.w_55_0 c4), ((sequential_generatedRoot_451.w_59_0 c4), ((sequential_generatedRoot_451.w_64_0 c4), ((sequential_generatedRoot_451.w_68_0 c4), ((sequential_generatedRoot_451.w_77_0 c4), ())))))))))))))))))))))), w⟩ : scope_1394.Ctx backend hashModel params n i)) B ∧
      site_scope_1394_57.payload (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((sequential_generatedRoot_451.w_14_0 c4), ((sequential_generatedRoot_451.w_20_0 c4), ((sequential_generatedRoot_451.w_21_0 c4), ((sequential_generatedRoot_451.w_25_0 c4), ((sequential_generatedRoot_451.w_29_0 c4), ((sequential_generatedRoot_451.w_33_0 c4), ((sequential_generatedRoot_451.w_35_0 c4), ((sequential_generatedRoot_451.w_37_0 c4), ((sequential_generatedRoot_451.w_51_0 c4), ((sequential_generatedRoot_451.w_52_0 c4), ((sequential_generatedRoot_451.w_54_0 c4), ((sequential_generatedRoot_451.w_55_0 c4), ((sequential_generatedRoot_451.w_59_0 c4), ((sequential_generatedRoot_451.w_64_0 c4), ((sequential_generatedRoot_451.w_68_0 c4), ((sequential_generatedRoot_451.w_77_0 c4), ())))))))))))))))))))))), w⟩ : scope_1394.Ctx backend hashModel params n i) =
        fun _ _ ↦ reducePoly modulus_0 8 (Xe (slotExp e (familyAtInt (generatedRoot.w_251_0 ctx)
          (generatedRoot.w_253_0 ctx + 2 * ((n + 1 : Nat) : Int) + ((i + 1 : Nat) : Int))))) := by
  obtain ⟨i2, i3, i7, i9, i11, i13, i14, i15, i16, i20, i21, i25, i29, i33, i35, i37, i51, i52, i54, i55, i59, i64, i68, i77, i120, i121, i125, i161, i162⟩ := c4_in ctx c4 cur4 hc4
  have F := generatedRoot.facts ctx hbody
  have F0 := F.c0
  have F1 := F.c1
  have F10 := F.c10
  have F11 := F.c11
  have L := scope_1394.facts (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((sequential_generatedRoot_451.w_14_0 c4), ((sequential_generatedRoot_451.w_20_0 c4), ((sequential_generatedRoot_451.w_21_0 c4), ((sequential_generatedRoot_451.w_25_0 c4), ((sequential_generatedRoot_451.w_29_0 c4), ((sequential_generatedRoot_451.w_33_0 c4), ((sequential_generatedRoot_451.w_35_0 c4), ((sequential_generatedRoot_451.w_37_0 c4), ((sequential_generatedRoot_451.w_51_0 c4), ((sequential_generatedRoot_451.w_52_0 c4), ((sequential_generatedRoot_451.w_54_0 c4), ((sequential_generatedRoot_451.w_55_0 c4), ((sequential_generatedRoot_451.w_59_0 c4), ((sequential_generatedRoot_451.w_64_0 c4), ((sequential_generatedRoot_451.w_68_0 c4), ((sequential_generatedRoot_451.w_77_0 c4), ())))))))))))))))))))))), w⟩ : scope_1394.Ctx backend hashModel params n i) hb
  have L0 := L.c0
  have L2 := L.c2
  have e6 : scope_1394.w_6_0 (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((sequential_generatedRoot_451.w_14_0 c4), ((sequential_generatedRoot_451.w_20_0 c4), ((sequential_generatedRoot_451.w_21_0 c4), ((sequential_generatedRoot_451.w_25_0 c4), ((sequential_generatedRoot_451.w_29_0 c4), ((sequential_generatedRoot_451.w_33_0 c4), ((sequential_generatedRoot_451.w_35_0 c4), ((sequential_generatedRoot_451.w_37_0 c4), ((sequential_generatedRoot_451.w_51_0 c4), ((sequential_generatedRoot_451.w_52_0 c4), ((sequential_generatedRoot_451.w_54_0 c4), ((sequential_generatedRoot_451.w_55_0 c4), ((sequential_generatedRoot_451.w_59_0 c4), ((sequential_generatedRoot_451.w_64_0 c4), ((sequential_generatedRoot_451.w_68_0 c4), ((sequential_generatedRoot_451.w_77_0 c4), ())))))))))))))))))))))), w⟩ : scope_1394.Ctx backend hashModel params n i) = familyAtInt (generatedRoot.w_251_0 ctx) (generatedRoot.w_253_0 ctx + 2 * ((n + 1 : Nat) : Int) + ((i + 1 : Nat) : Int)) := by
    rw [familyGetDynamic_at L0.h6_0, show scope_1394.w_2_0 (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((sequential_generatedRoot_451.w_14_0 c4), ((sequential_generatedRoot_451.w_20_0 c4), ((sequential_generatedRoot_451.w_21_0 c4), ((sequential_generatedRoot_451.w_25_0 c4), ((sequential_generatedRoot_451.w_29_0 c4), ((sequential_generatedRoot_451.w_33_0 c4), ((sequential_generatedRoot_451.w_35_0 c4), ((sequential_generatedRoot_451.w_37_0 c4), ((sequential_generatedRoot_451.w_51_0 c4), ((sequential_generatedRoot_451.w_52_0 c4), ((sequential_generatedRoot_451.w_54_0 c4), ((sequential_generatedRoot_451.w_55_0 c4), ((sequential_generatedRoot_451.w_59_0 c4), ((sequential_generatedRoot_451.w_64_0 c4), ((sequential_generatedRoot_451.w_68_0 c4), ((sequential_generatedRoot_451.w_77_0 c4), ())))))))))))))))))))))), w⟩ : scope_1394.Ctx backend hashModel params n i) = generatedRoot.w_251_0 ctx from i20]
    congr 1
    show sequential_generatedRoot_451.w_21_0 c4 + scope_1394.w_4_0 (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((sequential_generatedRoot_451.w_14_0 c4), ((sequential_generatedRoot_451.w_20_0 c4), ((sequential_generatedRoot_451.w_21_0 c4), ((sequential_generatedRoot_451.w_25_0 c4), ((sequential_generatedRoot_451.w_29_0 c4), ((sequential_generatedRoot_451.w_33_0 c4), ((sequential_generatedRoot_451.w_35_0 c4), ((sequential_generatedRoot_451.w_37_0 c4), ((sequential_generatedRoot_451.w_51_0 c4), ((sequential_generatedRoot_451.w_52_0 c4), ((sequential_generatedRoot_451.w_54_0 c4), ((sequential_generatedRoot_451.w_55_0 c4), ((sequential_generatedRoot_451.w_59_0 c4), ((sequential_generatedRoot_451.w_64_0 c4), ((sequential_generatedRoot_451.w_68_0 c4), ((sequential_generatedRoot_451.w_77_0 c4), ())))))))))))))))))))))), w⟩ : scope_1394.Ctx backend hashModel params n i) = _
    rw [show scope_1394.w_4_0 (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((sequential_generatedRoot_451.w_14_0 c4), ((sequential_generatedRoot_451.w_20_0 c4), ((sequential_generatedRoot_451.w_21_0 c4), ((sequential_generatedRoot_451.w_25_0 c4), ((sequential_generatedRoot_451.w_29_0 c4), ((sequential_generatedRoot_451.w_33_0 c4), ((sequential_generatedRoot_451.w_35_0 c4), ((sequential_generatedRoot_451.w_37_0 c4), ((sequential_generatedRoot_451.w_51_0 c4), ((sequential_generatedRoot_451.w_52_0 c4), ((sequential_generatedRoot_451.w_54_0 c4), ((sequential_generatedRoot_451.w_55_0 c4), ((sequential_generatedRoot_451.w_59_0 c4), ((sequential_generatedRoot_451.w_64_0 c4), ((sequential_generatedRoot_451.w_68_0 c4), ((sequential_generatedRoot_451.w_77_0 c4), ())))))))))))))))))))))), w⟩ : scope_1394.Ctx backend hashModel params n i) = 2 * ((n + 1 : Nat) : Int) + ((i + 1 : Nat) : Int) from member_off' hn, i21]
    ring
  rw [← e6]
  have hmv := familyAtInt_bit hmem (generatedRoot.w_253_0 ctx + 2 * ((n + 1 : Nat) : Int) + ((i + 1 : Nat) : Int))
  rw [← e6] at hmv
  have h13 : scope_1394.w_13_0 (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((sequential_generatedRoot_451.w_14_0 c4), ((sequential_generatedRoot_451.w_20_0 c4), ((sequential_generatedRoot_451.w_21_0 c4), ((sequential_generatedRoot_451.w_25_0 c4), ((sequential_generatedRoot_451.w_29_0 c4), ((sequential_generatedRoot_451.w_33_0 c4), ((sequential_generatedRoot_451.w_35_0 c4), ((sequential_generatedRoot_451.w_37_0 c4), ((sequential_generatedRoot_451.w_51_0 c4), ((sequential_generatedRoot_451.w_52_0 c4), ((sequential_generatedRoot_451.w_54_0 c4), ((sequential_generatedRoot_451.w_55_0 c4), ((sequential_generatedRoot_451.w_59_0 c4), ((sequential_generatedRoot_451.w_64_0 c4), ((sequential_generatedRoot_451.w_68_0 c4), ((sequential_generatedRoot_451.w_77_0 c4), ())))))))))))))))))))))), w⟩ : scope_1394.Ctx backend hashModel params n i) = 0 := by
    show scope_1394.w_6_0 (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((sequential_generatedRoot_451.w_14_0 c4), ((sequential_generatedRoot_451.w_20_0 c4), ((sequential_generatedRoot_451.w_21_0 c4), ((sequential_generatedRoot_451.w_25_0 c4), ((sequential_generatedRoot_451.w_29_0 c4), ((sequential_generatedRoot_451.w_33_0 c4), ((sequential_generatedRoot_451.w_35_0 c4), ((sequential_generatedRoot_451.w_37_0 c4), ((sequential_generatedRoot_451.w_51_0 c4), ((sequential_generatedRoot_451.w_52_0 c4), ((sequential_generatedRoot_451.w_54_0 c4), ((sequential_generatedRoot_451.w_55_0 c4), ((sequential_generatedRoot_451.w_59_0 c4), ((sequential_generatedRoot_451.w_64_0 c4), ((sequential_generatedRoot_451.w_68_0 c4), ((sequential_generatedRoot_451.w_77_0 c4), ())))))))))))))))))))))), w⟩ : scope_1394.Ctx backend hashModel params n i) % 1 = 0
    exact Int.emod_one _
  have h52 : scope_1394.w_52_0 (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((sequential_generatedRoot_451.w_14_0 c4), ((sequential_generatedRoot_451.w_20_0 c4), ((sequential_generatedRoot_451.w_21_0 c4), ((sequential_generatedRoot_451.w_25_0 c4), ((sequential_generatedRoot_451.w_29_0 c4), ((sequential_generatedRoot_451.w_33_0 c4), ((sequential_generatedRoot_451.w_35_0 c4), ((sequential_generatedRoot_451.w_37_0 c4), ((sequential_generatedRoot_451.w_51_0 c4), ((sequential_generatedRoot_451.w_52_0 c4), ((sequential_generatedRoot_451.w_54_0 c4), ((sequential_generatedRoot_451.w_55_0 c4), ((sequential_generatedRoot_451.w_59_0 c4), ((sequential_generatedRoot_451.w_64_0 c4), ((sequential_generatedRoot_451.w_68_0 c4), ((sequential_generatedRoot_451.w_77_0 c4), ())))))))))))))))))))))), w⟩ : scope_1394.Ctx backend hashModel params n i) = 0 := by
    show scope_1394.w_6_0 (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((sequential_generatedRoot_451.w_14_0 c4), ((sequential_generatedRoot_451.w_20_0 c4), ((sequential_generatedRoot_451.w_21_0 c4), ((sequential_generatedRoot_451.w_25_0 c4), ((sequential_generatedRoot_451.w_29_0 c4), ((sequential_generatedRoot_451.w_33_0 c4), ((sequential_generatedRoot_451.w_35_0 c4), ((sequential_generatedRoot_451.w_37_0 c4), ((sequential_generatedRoot_451.w_51_0 c4), ((sequential_generatedRoot_451.w_52_0 c4), ((sequential_generatedRoot_451.w_54_0 c4), ((sequential_generatedRoot_451.w_55_0 c4), ((sequential_generatedRoot_451.w_59_0 c4), ((sequential_generatedRoot_451.w_64_0 c4), ((sequential_generatedRoot_451.w_68_0 c4), ((sequential_generatedRoot_451.w_77_0 c4), ())))))))))))))))))))))), w⟩ : scope_1394.Ctx backend hashModel params n i) % 1 = 0
    exact Int.emod_one _
  have hpub0 : generatedRoot.w_116_0 ctx = generatedRoot.w_79_10 ctx 0 :=
    familyGetStatic_eq (k := 0) (by norm_num) F0.h116_0
  have hpub1 : generatedRoot.w_126_0 ctx = generatedRoot.w_79_11 ctx 0 :=
    familyGetStatic_eq (k := 0) (by norm_num) F1.h126_0
  refine ⟨?_, ?_, ?_⟩
  · have hlab := S.label 0
    rw [hle] at hlab
    have h14 : scope_1394.w_14_0 (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((sequential_generatedRoot_451.w_14_0 c4), ((sequential_generatedRoot_451.w_20_0 c4), ((sequential_generatedRoot_451.w_21_0 c4), ((sequential_generatedRoot_451.w_25_0 c4), ((sequential_generatedRoot_451.w_29_0 c4), ((sequential_generatedRoot_451.w_33_0 c4), ((sequential_generatedRoot_451.w_35_0 c4), ((sequential_generatedRoot_451.w_37_0 c4), ((sequential_generatedRoot_451.w_51_0 c4), ((sequential_generatedRoot_451.w_52_0 c4), ((sequential_generatedRoot_451.w_54_0 c4), ((sequential_generatedRoot_451.w_55_0 c4), ((sequential_generatedRoot_451.w_59_0 c4), ((sequential_generatedRoot_451.w_64_0 c4), ((sequential_generatedRoot_451.w_68_0 c4), ((sequential_generatedRoot_451.w_77_0 c4), ())))))))))))))))))))))), w⟩ : scope_1394.Ctx backend hashModel params n i) = generatedRoot.w_79_4 ctx 0 := by
      rw [familyGetDynamic_at L0.h14_0, h13, show scope_1394.w_11_0 (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((sequential_generatedRoot_451.w_14_0 c4), ((sequential_generatedRoot_451.w_20_0 c4), ((sequential_generatedRoot_451.w_21_0 c4), ((sequential_generatedRoot_451.w_25_0 c4), ((sequential_generatedRoot_451.w_29_0 c4), ((sequential_generatedRoot_451.w_33_0 c4), ((sequential_generatedRoot_451.w_35_0 c4), ((sequential_generatedRoot_451.w_37_0 c4), ((sequential_generatedRoot_451.w_51_0 c4), ((sequential_generatedRoot_451.w_52_0 c4), ((sequential_generatedRoot_451.w_54_0 c4), ((sequential_generatedRoot_451.w_55_0 c4), ((sequential_generatedRoot_451.w_59_0 c4), ((sequential_generatedRoot_451.w_64_0 c4), ((sequential_generatedRoot_451.w_68_0 c4), ((sequential_generatedRoot_451.w_77_0 c4), ())))))))))))))))))))))), w⟩ : scope_1394.Ctx backend hashModel params n i) = generatedRoot.w_79_4 ctx from i29]
      rfl
    have h18 : scope_1394.w_18_0 (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((sequential_generatedRoot_451.w_14_0 c4), ((sequential_generatedRoot_451.w_20_0 c4), ((sequential_generatedRoot_451.w_21_0 c4), ((sequential_generatedRoot_451.w_25_0 c4), ((sequential_generatedRoot_451.w_29_0 c4), ((sequential_generatedRoot_451.w_33_0 c4), ((sequential_generatedRoot_451.w_35_0 c4), ((sequential_generatedRoot_451.w_37_0 c4), ((sequential_generatedRoot_451.w_51_0 c4), ((sequential_generatedRoot_451.w_52_0 c4), ((sequential_generatedRoot_451.w_54_0 c4), ((sequential_generatedRoot_451.w_55_0 c4), ((sequential_generatedRoot_451.w_59_0 c4), ((sequential_generatedRoot_451.w_64_0 c4), ((sequential_generatedRoot_451.w_68_0 c4), ((sequential_generatedRoot_451.w_77_0 c4), ())))))))))))))))))))))), w⟩ : scope_1394.Ctx backend hashModel params n i) = generatedRoot.w_79_5 ctx 0 := by
      rw [familyGetDynamic_at L0.h18_0, h13, show scope_1394.w_17_0 (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((sequential_generatedRoot_451.w_14_0 c4), ((sequential_generatedRoot_451.w_20_0 c4), ((sequential_generatedRoot_451.w_21_0 c4), ((sequential_generatedRoot_451.w_25_0 c4), ((sequential_generatedRoot_451.w_29_0 c4), ((sequential_generatedRoot_451.w_33_0 c4), ((sequential_generatedRoot_451.w_35_0 c4), ((sequential_generatedRoot_451.w_37_0 c4), ((sequential_generatedRoot_451.w_51_0 c4), ((sequential_generatedRoot_451.w_52_0 c4), ((sequential_generatedRoot_451.w_54_0 c4), ((sequential_generatedRoot_451.w_55_0 c4), ((sequential_generatedRoot_451.w_59_0 c4), ((sequential_generatedRoot_451.w_64_0 c4), ((sequential_generatedRoot_451.w_68_0 c4), ((sequential_generatedRoot_451.w_77_0 c4), ())))))))))))))))))))))), w⟩ : scope_1394.Ctx backend hashModel params n i) = generatedRoot.w_79_5 ctx from i35]
      rfl
    have h16 := L0.h16_0
    have h20 := L0.h20_0
    rw [h14] at h16
    rw [h18] at h20
    have e15 : scope_1394.w_15_0 (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((sequential_generatedRoot_451.w_14_0 c4), ((sequential_generatedRoot_451.w_20_0 c4), ((sequential_generatedRoot_451.w_21_0 c4), ((sequential_generatedRoot_451.w_25_0 c4), ((sequential_generatedRoot_451.w_29_0 c4), ((sequential_generatedRoot_451.w_33_0 c4), ((sequential_generatedRoot_451.w_35_0 c4), ((sequential_generatedRoot_451.w_37_0 c4), ((sequential_generatedRoot_451.w_51_0 c4), ((sequential_generatedRoot_451.w_52_0 c4), ((sequential_generatedRoot_451.w_54_0 c4), ((sequential_generatedRoot_451.w_55_0 c4), ((sequential_generatedRoot_451.w_59_0 c4), ((sequential_generatedRoot_451.w_64_0 c4), ((sequential_generatedRoot_451.w_68_0 c4), ((sequential_generatedRoot_451.w_77_0 c4), ())))))))))))))))))))))), w⟩ : scope_1394.Ctx backend hashModel params n i) = generatedRoot.w_79_10 ctx 0 := i33.trans hpub0
    have e19 : scope_1394.w_19_0 (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((sequential_generatedRoot_451.w_14_0 c4), ((sequential_generatedRoot_451.w_20_0 c4), ((sequential_generatedRoot_451.w_21_0 c4), ((sequential_generatedRoot_451.w_25_0 c4), ((sequential_generatedRoot_451.w_29_0 c4), ((sequential_generatedRoot_451.w_33_0 c4), ((sequential_generatedRoot_451.w_35_0 c4), ((sequential_generatedRoot_451.w_37_0 c4), ((sequential_generatedRoot_451.w_51_0 c4), ((sequential_generatedRoot_451.w_52_0 c4), ((sequential_generatedRoot_451.w_54_0 c4), ((sequential_generatedRoot_451.w_55_0 c4), ((sequential_generatedRoot_451.w_59_0 c4), ((sequential_generatedRoot_451.w_64_0 c4), ((sequential_generatedRoot_451.w_68_0 c4), ((sequential_generatedRoot_451.w_77_0 c4), ())))))))))))))))))))))), w⟩ : scope_1394.Ctx backend hashModel params n i) = generatedRoot.w_79_11 ctx 0 := i37.trans hpub1
    rw [e15] at h16
    rw [e19] at h20
    have hA : site_scope_1394_57.Aa (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((sequential_generatedRoot_451.w_14_0 c4), ((sequential_generatedRoot_451.w_20_0 c4), ((sequential_generatedRoot_451.w_21_0 c4), ((sequential_generatedRoot_451.w_25_0 c4), ((sequential_generatedRoot_451.w_29_0 c4), ((sequential_generatedRoot_451.w_33_0 c4), ((sequential_generatedRoot_451.w_35_0 c4), ((sequential_generatedRoot_451.w_37_0 c4), ((sequential_generatedRoot_451.w_51_0 c4), ((sequential_generatedRoot_451.w_52_0 c4), ((sequential_generatedRoot_451.w_54_0 c4), ((sequential_generatedRoot_451.w_55_0 c4), ((sequential_generatedRoot_451.w_59_0 c4), ((sequential_generatedRoot_451.w_64_0 c4), ((sequential_generatedRoot_451.w_68_0 c4), ((sequential_generatedRoot_451.w_77_0 c4), ())))))))))))))))))))))), w⟩ : scope_1394.Ctx backend hashModel params n i) = rootKey hashModel (generatedRoot.w_26_0 ctx)
        tagLabel [.bytes wMember, .integer (scope_1394.w_6_0 (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((sequential_generatedRoot_451.w_14_0 c4), ((sequential_generatedRoot_451.w_20_0 c4), ((sequential_generatedRoot_451.w_21_0 c4), ((sequential_generatedRoot_451.w_25_0 c4), ((sequential_generatedRoot_451.w_29_0 c4), ((sequential_generatedRoot_451.w_33_0 c4), ((sequential_generatedRoot_451.w_35_0 c4), ((sequential_generatedRoot_451.w_37_0 c4), ((sequential_generatedRoot_451.w_51_0 c4), ((sequential_generatedRoot_451.w_52_0 c4), ((sequential_generatedRoot_451.w_54_0 c4), ((sequential_generatedRoot_451.w_55_0 c4), ((sequential_generatedRoot_451.w_59_0 c4), ((sequential_generatedRoot_451.w_64_0 c4), ((sequential_generatedRoot_451.w_68_0 c4), ((sequential_generatedRoot_451.w_77_0 c4), ())))))))))))))))))))))), w⟩ : scope_1394.Ctx backend hashModel params n i))] 1 := by
      simp only [site_scope_1394_57.Aa, show scope_1394.w_1_0 (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((sequential_generatedRoot_451.w_14_0 c4), ((sequential_generatedRoot_451.w_20_0 c4), ((sequential_generatedRoot_451.w_21_0 c4), ((sequential_generatedRoot_451.w_25_0 c4), ((sequential_generatedRoot_451.w_29_0 c4), ((sequential_generatedRoot_451.w_33_0 c4), ((sequential_generatedRoot_451.w_35_0 c4), ((sequential_generatedRoot_451.w_37_0 c4), ((sequential_generatedRoot_451.w_51_0 c4), ((sequential_generatedRoot_451.w_52_0 c4), ((sequential_generatedRoot_451.w_54_0 c4), ((sequential_generatedRoot_451.w_55_0 c4), ((sequential_generatedRoot_451.w_59_0 c4), ((sequential_generatedRoot_451.w_64_0 c4), ((sequential_generatedRoot_451.w_68_0 c4), ((sequential_generatedRoot_451.w_77_0 c4), ())))))))))))))))))))))), w⟩ : scope_1394.Ctx backend hashModel params n i) = generatedRoot.w_26_0 ctx from i14]
      rfl
    rw [hA]
    exact slot_rows (lab := ![generatedRoot.w_79_4 ctx 0, generatedRoot.w_79_5 ctx 0])
      (pub := ![generatedRoot.w_79_10 ctx 0, generatedRoot.w_79_11 ctx 0]) hlab S.pub hmv h16 h20
  · have hA : site_scope_1394_57.As (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((sequential_generatedRoot_451.w_14_0 c4), ((sequential_generatedRoot_451.w_20_0 c4), ((sequential_generatedRoot_451.w_21_0 c4), ((sequential_generatedRoot_451.w_25_0 c4), ((sequential_generatedRoot_451.w_29_0 c4), ((sequential_generatedRoot_451.w_33_0 c4), ((sequential_generatedRoot_451.w_35_0 c4), ((sequential_generatedRoot_451.w_37_0 c4), ((sequential_generatedRoot_451.w_51_0 c4), ((sequential_generatedRoot_451.w_52_0 c4), ((sequential_generatedRoot_451.w_54_0 c4), ((sequential_generatedRoot_451.w_55_0 c4), ((sequential_generatedRoot_451.w_59_0 c4), ((sequential_generatedRoot_451.w_64_0 c4), ((sequential_generatedRoot_451.w_68_0 c4), ((sequential_generatedRoot_451.w_77_0 c4), ())))))))))))))))))))))), w⟩ : scope_1394.Ctx backend hashModel params n i) = rootKey hashModel (generatedRoot.w_26_0 ctx)
        tagOnePrivate [] 1 := by
      simp only [site_scope_1394_57.As, show scope_1394.w_7_0 (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((sequential_generatedRoot_451.w_14_0 c4), ((sequential_generatedRoot_451.w_20_0 c4), ((sequential_generatedRoot_451.w_21_0 c4), ((sequential_generatedRoot_451.w_25_0 c4), ((sequential_generatedRoot_451.w_29_0 c4), ((sequential_generatedRoot_451.w_33_0 c4), ((sequential_generatedRoot_451.w_35_0 c4), ((sequential_generatedRoot_451.w_37_0 c4), ((sequential_generatedRoot_451.w_51_0 c4), ((sequential_generatedRoot_451.w_52_0 c4), ((sequential_generatedRoot_451.w_54_0 c4), ((sequential_generatedRoot_451.w_55_0 c4), ((sequential_generatedRoot_451.w_59_0 c4), ((sequential_generatedRoot_451.w_64_0 c4), ((sequential_generatedRoot_451.w_68_0 c4), ((sequential_generatedRoot_451.w_77_0 c4), ())))))))))))))))))))))), w⟩ : scope_1394.Ctx backend hashModel params n i) = generatedRoot.w_26_0 ctx from i25]
      rfl
    rw [hA]
    have hr : site_scope_1394_57.cs (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((sequential_generatedRoot_451.w_14_0 c4), ((sequential_generatedRoot_451.w_20_0 c4), ((sequential_generatedRoot_451.w_21_0 c4), ((sequential_generatedRoot_451.w_25_0 c4), ((sequential_generatedRoot_451.w_29_0 c4), ((sequential_generatedRoot_451.w_33_0 c4), ((sequential_generatedRoot_451.w_35_0 c4), ((sequential_generatedRoot_451.w_37_0 c4), ((sequential_generatedRoot_451.w_51_0 c4), ((sequential_generatedRoot_451.w_52_0 c4), ((sequential_generatedRoot_451.w_54_0 c4), ((sequential_generatedRoot_451.w_55_0 c4), ((sequential_generatedRoot_451.w_59_0 c4), ((sequential_generatedRoot_451.w_64_0 c4), ((sequential_generatedRoot_451.w_68_0 c4), ((sequential_generatedRoot_451.w_77_0 c4), ())))))))))))))))))))))), w⟩ : scope_1394.Ctx backend hashModel params n i) = ![generatedRoot.w_79_0 ctx 0, generatedRoot.w_79_1 ctx 0] := by
      simp only [site_scope_1394_57.cs]
      rw [show scope_1394.w_46_0 (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((sequential_generatedRoot_451.w_14_0 c4), ((sequential_generatedRoot_451.w_20_0 c4), ((sequential_generatedRoot_451.w_21_0 c4), ((sequential_generatedRoot_451.w_25_0 c4), ((sequential_generatedRoot_451.w_29_0 c4), ((sequential_generatedRoot_451.w_33_0 c4), ((sequential_generatedRoot_451.w_35_0 c4), ((sequential_generatedRoot_451.w_37_0 c4), ((sequential_generatedRoot_451.w_51_0 c4), ((sequential_generatedRoot_451.w_52_0 c4), ((sequential_generatedRoot_451.w_54_0 c4), ((sequential_generatedRoot_451.w_55_0 c4), ((sequential_generatedRoot_451.w_59_0 c4), ((sequential_generatedRoot_451.w_64_0 c4), ((sequential_generatedRoot_451.w_68_0 c4), ((sequential_generatedRoot_451.w_77_0 c4), ())))))))))))))))))))))), w⟩ : scope_1394.Ctx backend hashModel params n i) = generatedRoot.w_290_0 ctx from i64,
        show scope_1394.w_59_0 (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((sequential_generatedRoot_451.w_14_0 c4), ((sequential_generatedRoot_451.w_20_0 c4), ((sequential_generatedRoot_451.w_21_0 c4), ((sequential_generatedRoot_451.w_25_0 c4), ((sequential_generatedRoot_451.w_29_0 c4), ((sequential_generatedRoot_451.w_33_0 c4), ((sequential_generatedRoot_451.w_35_0 c4), ((sequential_generatedRoot_451.w_37_0 c4), ((sequential_generatedRoot_451.w_51_0 c4), ((sequential_generatedRoot_451.w_52_0 c4), ((sequential_generatedRoot_451.w_54_0 c4), ((sequential_generatedRoot_451.w_55_0 c4), ((sequential_generatedRoot_451.w_59_0 c4), ((sequential_generatedRoot_451.w_64_0 c4), ((sequential_generatedRoot_451.w_68_0 c4), ((sequential_generatedRoot_451.w_77_0 c4), ())))))))))))))))))))))), w⟩ : scope_1394.Ctx backend hashModel params n i) = generatedRoot.w_302_0 ctx from i77,
        familyGetStatic_eq (k := 0) (by norm_num) F10.h290_0,
        familyGetStatic_eq (k := 0) (by norm_num) F11.h302_0]
      rfl
    rw [hr]
    simpa [Xe] using S.priv
  · have h53 : scope_1394.w_53_0 (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((sequential_generatedRoot_451.w_14_0 c4), ((sequential_generatedRoot_451.w_20_0 c4), ((sequential_generatedRoot_451.w_21_0 c4), ((sequential_generatedRoot_451.w_25_0 c4), ((sequential_generatedRoot_451.w_29_0 c4), ((sequential_generatedRoot_451.w_33_0 c4), ((sequential_generatedRoot_451.w_35_0 c4), ((sequential_generatedRoot_451.w_37_0 c4), ((sequential_generatedRoot_451.w_51_0 c4), ((sequential_generatedRoot_451.w_52_0 c4), ((sequential_generatedRoot_451.w_54_0 c4), ((sequential_generatedRoot_451.w_55_0 c4), ((sequential_generatedRoot_451.w_59_0 c4), ((sequential_generatedRoot_451.w_64_0 c4), ((sequential_generatedRoot_451.w_68_0 c4), ((sequential_generatedRoot_451.w_77_0 c4), ())))))))))))))))))))))), w⟩ : scope_1394.Ctx backend hashModel params n i) = generatedRoot.w_79_13 ctx 0 := by
      rw [familyGetDynamic_at L2.h53_0, h52, show scope_1394.w_50_0 (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((sequential_generatedRoot_451.w_14_0 c4), ((sequential_generatedRoot_451.w_20_0 c4), ((sequential_generatedRoot_451.w_21_0 c4), ((sequential_generatedRoot_451.w_25_0 c4), ((sequential_generatedRoot_451.w_29_0 c4), ((sequential_generatedRoot_451.w_33_0 c4), ((sequential_generatedRoot_451.w_35_0 c4), ((sequential_generatedRoot_451.w_37_0 c4), ((sequential_generatedRoot_451.w_51_0 c4), ((sequential_generatedRoot_451.w_52_0 c4), ((sequential_generatedRoot_451.w_54_0 c4), ((sequential_generatedRoot_451.w_55_0 c4), ((sequential_generatedRoot_451.w_59_0 c4), ((sequential_generatedRoot_451.w_64_0 c4), ((sequential_generatedRoot_451.w_68_0 c4), ((sequential_generatedRoot_451.w_77_0 c4), ())))))))))))))))))))))), w⟩ : scope_1394.Ctx backend hashModel params n i) = generatedRoot.w_79_13 ctx from i68]
      rfl
    have h55 := L2.h55_0
    rw [h53, hlp] at h55
    exact slot_payload rfl h55

/-- The slot inputs of stage two of member `i + 1`, slot `0` (`site_sequential_generatedRoot_451_139`). -/
theorem prf2L_slot0 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} (ctx : generatedRoot.Ctx backend hashModel params) {outputs : Int}
    (hbody : generatedRoot.body backend hashModel params ctx.inputs outputs ctx.witness)
    {G : ExactMatrix modulus_0 8 1 25} {sm tp : ErrorPoly 8} {z B e : Nat}
    {labelPayload : Fin 1 → ErrorPoly 8} {anchor : Fin 2 → ExactMatrix modulus_0 8 1 54}
    (S : lastInput ctx G sm tp z B labelPayload anchor) (hle : labelPayload 0 = Xe e)
    (hlp : generatedRoot.w_79_13 ctx 0 = fun _ _ ↦ reducePoly modulus_0 8 (Xe e))
    (hmem : ∀ k, generatedRoot.w_245_0 ctx k = 0 ∨ generatedRoot.w_245_0 ctx k = 1)
    {i : Nat} (hi : i < 7) (c4 : sequential_generatedRoot_451.Ctx backend hashModel params i)
    (cur : (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × Unit) (hc4 : c4.inputs = (cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((generatedRoot.w_233_0 ctx), ((generatedRoot.w_235_0 ctx), ((generatedRoot.w_239_0 ctx), ((generatedRoot.w_241_0 ctx), ((generatedRoot.w_243_0 ctx), ((generatedRoot.w_26_0 ctx), ((generatedRoot.w_26_0 ctx), ((generatedRoot.w_245_0 ctx), ((generatedRoot.w_247_0 ctx), ((generatedRoot.w_251_0 ctx), ((generatedRoot.w_253_0 ctx), ((generatedRoot.w_26_0 ctx), ((generatedRoot.w_79_4 ctx), ((generatedRoot.w_116_0 ctx), ((generatedRoot.w_79_5 ctx), ((generatedRoot.w_126_0 ctx), ((generatedRoot.w_140_0 ctx), ((generatedRoot.w_82_0 ctx), ((generatedRoot.w_279_0 ctx), ((generatedRoot.w_281_0 ctx), ((generatedRoot.w_285_0 ctx), ((generatedRoot.w_290_0 ctx), ((generatedRoot.w_79_13 ctx), ((generatedRoot.w_302_0 ctx), ((generatedRoot.w_345_0 ctx), ((generatedRoot.w_347_0 ctx), ((generatedRoot.w_351_0 ctx), ((generatedRoot.w_79_8 ctx), ((generatedRoot.w_79_9 ctx), ()))))))))))))))))))))))))))))))))))))
    {o : (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × Unit}
    (hb : sequential_generatedRoot_451.body backend hashModel params i c4.inputs o c4.witness) :
    Rel sm (site_sequential_generatedRoot_451_139.Aa c4)
        (fun j ↦ reducePoly modulus_0 8 (Xe (slotExp e (familyAtInt (generatedRoot.w_245_0 ctx)
          (generatedRoot.w_247_0 ctx + 2 * ((i + 1 : Nat) : Int) + ((0 : Nat) : Int)))) * unitPair sm j) • G)
        (site_sequential_generatedRoot_451_139.ca c4) B ∧
      site_sequential_generatedRoot_451_139.payload c4 =
        fun _ _ ↦ reducePoly modulus_0 8 (Xe (slotExp e (familyAtInt (generatedRoot.w_245_0 ctx)
          (generatedRoot.w_247_0 ctx + 2 * ((i + 1 : Nat) : Int) + ((0 : Nat) : Int))))) := by
  obtain ⟨i2, i3, i7, i9, i11, i13, i14, i15, i16, i20, i21, i25, i29, i33, i35, i37, i51, i52, i54, i55, i59, i64, i68, i77, i120, i121, i125, i161, i162⟩ := c4_in ctx c4 cur hc4
  have F := generatedRoot.facts ctx hbody
  have F0 := F.c0
  have F1 := F.c1
  have L := sequential_generatedRoot_451.facts _ hb
  have L0 := L.c0
  have L5 := L.c5
  have L7 := L.c7
  have e19 : sequential_generatedRoot_451.w_19_0 c4 = familyAtInt (generatedRoot.w_245_0 ctx) (generatedRoot.w_247_0 ctx + 2 * ((i + 1 : Nat) : Int) + ((0 : Nat) : Int)) := by
    rw [familyGetDynamic_at L0.h19_0, i15]
    congr 1
    show sequential_generatedRoot_451.w_16_0 c4 + sequential_generatedRoot_451.w_17_0 c4 = _
    rw [show sequential_generatedRoot_451.w_17_0 c4 = 2 * ((i + 1 : Nat) : Int) from member_off hi, i16]
    simp
  rw [← e19]
  have hmv := familyAtInt_bit hmem (generatedRoot.w_247_0 ctx + 2 * ((i + 1 : Nat) : Int) + ((0 : Nat) : Int))
  rw [← e19] at hmv
  have h102 : sequential_generatedRoot_451.w_102_0 c4 = 0 := by
    show sequential_generatedRoot_451.w_19_0 c4 % 1 = 0
    exact Int.emod_one _
  have h134 : sequential_generatedRoot_451.w_134_0 c4 = 0 := by
    show sequential_generatedRoot_451.w_19_0 c4 % 1 = 0
    exact Int.emod_one _
  have hpub0 : generatedRoot.w_116_0 ctx = generatedRoot.w_79_10 ctx 0 :=
    familyGetStatic_eq (k := 0) (by norm_num) F0.h116_0
  have hpub1 : generatedRoot.w_126_0 ctx = generatedRoot.w_79_11 ctx 0 :=
    familyGetStatic_eq (k := 0) (by norm_num) F1.h126_0
  refine ⟨?_, ?_⟩
  · have hlab := S.label 0
    rw [hle] at hlab
    have h103 : sequential_generatedRoot_451.w_103_0 c4 = generatedRoot.w_79_4 ctx 0 := by
      rw [familyGetDynamic_at L5.h103_0, h102, i29]
      rfl
    have h105 : sequential_generatedRoot_451.w_105_0 c4 = generatedRoot.w_79_5 ctx 0 := by
      rw [familyGetDynamic_at L5.h105_0, h102, i35]
      rfl
    have h104 := L5.h104_0
    have h106 := L5.h106_0
    rw [h103] at h104
    rw [h105] at h106
    have e33 : sequential_generatedRoot_451.w_33_0 c4 = generatedRoot.w_79_10 ctx 0 := i33.trans hpub0
    have e37 : sequential_generatedRoot_451.w_37_0 c4 = generatedRoot.w_79_11 ctx 0 := i37.trans hpub1
    rw [e33] at h104
    rw [e37] at h106
    have hA : site_sequential_generatedRoot_451_139.Aa c4 = rootKey hashModel (generatedRoot.w_26_0 ctx)
        tagLabel [.bytes wMember, .integer (sequential_generatedRoot_451.w_19_0 c4)] 1 := by
      simp only [site_sequential_generatedRoot_451_139.Aa, i14]
      rfl
    rw [hA]
    exact slot_rows (lab := ![generatedRoot.w_79_4 ctx 0, generatedRoot.w_79_5 ctx 0])
      (pub := ![generatedRoot.w_79_10 ctx 0, generatedRoot.w_79_11 ctx 0]) hlab S.pub hmv h104 h106
  · have h135 : sequential_generatedRoot_451.w_135_0 c4 = generatedRoot.w_79_13 ctx 0 := by
      rw [familyGetDynamic_at L7.h135_0, h134, i68]
      rfl
    have h137 := L7.h137_0
    rw [h135, hlp] at h137
    exact slot_payload rfl h137

/-- The slot inputs of stage two of member `n + 1`, slot `i + 1` (`site_scope_1397_60`). -/
theorem prf2L_slot_loop {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} (ctx : generatedRoot.Ctx backend hashModel params) {outputs : Int}
    (hbody : generatedRoot.body backend hashModel params ctx.inputs outputs ctx.witness)
    {G : ExactMatrix modulus_0 8 1 25} {sm tp : ErrorPoly 8} {z B e : Nat}
    {labelPayload : Fin 1 → ErrorPoly 8} {anchor : Fin 2 → ExactMatrix modulus_0 8 1 54}
    (S : lastInput ctx G sm tp z B labelPayload anchor) (hle : labelPayload 0 = Xe e)
    (hlp : generatedRoot.w_79_13 ctx 0 = fun _ _ ↦ reducePoly modulus_0 8 (Xe e))
    (hmem : ∀ k, generatedRoot.w_245_0 ctx k = 0 ∨ generatedRoot.w_245_0 ctx k = 1)
    {n : Nat} (hn : n < 7) (c4 : sequential_generatedRoot_451.Ctx backend hashModel params n)
    (cur4 : (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × Unit) (hc4 : c4.inputs = (cur4.1, (cur4.2.1, (cur4.2.2.1, (cur4.2.2.2.1, (cur4.2.2.2.2.1, (cur4.2.2.2.2.2.1, ((generatedRoot.w_233_0 ctx), ((generatedRoot.w_235_0 ctx), ((generatedRoot.w_239_0 ctx), ((generatedRoot.w_241_0 ctx), ((generatedRoot.w_243_0 ctx), ((generatedRoot.w_26_0 ctx), ((generatedRoot.w_26_0 ctx), ((generatedRoot.w_245_0 ctx), ((generatedRoot.w_247_0 ctx), ((generatedRoot.w_251_0 ctx), ((generatedRoot.w_253_0 ctx), ((generatedRoot.w_26_0 ctx), ((generatedRoot.w_79_4 ctx), ((generatedRoot.w_116_0 ctx), ((generatedRoot.w_79_5 ctx), ((generatedRoot.w_126_0 ctx), ((generatedRoot.w_140_0 ctx), ((generatedRoot.w_82_0 ctx), ((generatedRoot.w_279_0 ctx), ((generatedRoot.w_281_0 ctx), ((generatedRoot.w_285_0 ctx), ((generatedRoot.w_290_0 ctx), ((generatedRoot.w_79_13 ctx), ((generatedRoot.w_302_0 ctx), ((generatedRoot.w_345_0 ctx), ((generatedRoot.w_347_0 ctx), ((generatedRoot.w_351_0 ctx), ((generatedRoot.w_79_8 ctx), ((generatedRoot.w_79_9 ctx), ()))))))))))))))))))))))))))))))))))))
    {i : Nat} (cur : (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × Unit) (w : scope_1397.Witness) {o : (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × Unit}
    (hb : scope_1397.body backend hashModel params n i (cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((sequential_generatedRoot_451.w_14_0 c4), ((sequential_generatedRoot_451.w_15_0 c4), ((sequential_generatedRoot_451.w_16_0 c4), ((sequential_generatedRoot_451.w_97_0 c4), ((sequential_generatedRoot_451.w_97_1 c4), ((sequential_generatedRoot_451.w_97_2 c4), ((sequential_generatedRoot_451.w_97_3 c4), ((sequential_generatedRoot_451.w_29_0 c4), ((sequential_generatedRoot_451.w_33_0 c4), ((sequential_generatedRoot_451.w_35_0 c4), ((sequential_generatedRoot_451.w_37_0 c4), ((sequential_generatedRoot_451.w_51_0 c4), ((sequential_generatedRoot_451.w_52_0 c4), ((sequential_generatedRoot_451.w_120_0 c4), ((sequential_generatedRoot_451.w_121_0 c4), ((sequential_generatedRoot_451.w_125_0 c4), ((sequential_generatedRoot_451.w_97_4 c4), ((sequential_generatedRoot_451.w_68_0 c4), ((sequential_generatedRoot_451.w_97_5 c4), ()))))))))))))))))))))))))) o w) :
    Rel sm (site_scope_1397_60.Aa (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((sequential_generatedRoot_451.w_14_0 c4), ((sequential_generatedRoot_451.w_15_0 c4), ((sequential_generatedRoot_451.w_16_0 c4), ((sequential_generatedRoot_451.w_97_0 c4), ((sequential_generatedRoot_451.w_97_1 c4), ((sequential_generatedRoot_451.w_97_2 c4), ((sequential_generatedRoot_451.w_97_3 c4), ((sequential_generatedRoot_451.w_29_0 c4), ((sequential_generatedRoot_451.w_33_0 c4), ((sequential_generatedRoot_451.w_35_0 c4), ((sequential_generatedRoot_451.w_37_0 c4), ((sequential_generatedRoot_451.w_51_0 c4), ((sequential_generatedRoot_451.w_52_0 c4), ((sequential_generatedRoot_451.w_120_0 c4), ((sequential_generatedRoot_451.w_121_0 c4), ((sequential_generatedRoot_451.w_125_0 c4), ((sequential_generatedRoot_451.w_97_4 c4), ((sequential_generatedRoot_451.w_68_0 c4), ((sequential_generatedRoot_451.w_97_5 c4), ()))))))))))))))))))))))))), w⟩ : scope_1397.Ctx backend hashModel params n i))
        (fun j ↦ reducePoly modulus_0 8 (Xe (slotExp e (familyAtInt (generatedRoot.w_245_0 ctx)
          (generatedRoot.w_247_0 ctx + 2 * ((n + 1 : Nat) : Int) + ((i + 1 : Nat) : Int)))) * unitPair sm j) • G)
        (site_scope_1397_60.ca (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((sequential_generatedRoot_451.w_14_0 c4), ((sequential_generatedRoot_451.w_15_0 c4), ((sequential_generatedRoot_451.w_16_0 c4), ((sequential_generatedRoot_451.w_97_0 c4), ((sequential_generatedRoot_451.w_97_1 c4), ((sequential_generatedRoot_451.w_97_2 c4), ((sequential_generatedRoot_451.w_97_3 c4), ((sequential_generatedRoot_451.w_29_0 c4), ((sequential_generatedRoot_451.w_33_0 c4), ((sequential_generatedRoot_451.w_35_0 c4), ((sequential_generatedRoot_451.w_37_0 c4), ((sequential_generatedRoot_451.w_51_0 c4), ((sequential_generatedRoot_451.w_52_0 c4), ((sequential_generatedRoot_451.w_120_0 c4), ((sequential_generatedRoot_451.w_121_0 c4), ((sequential_generatedRoot_451.w_125_0 c4), ((sequential_generatedRoot_451.w_97_4 c4), ((sequential_generatedRoot_451.w_68_0 c4), ((sequential_generatedRoot_451.w_97_5 c4), ()))))))))))))))))))))))))), w⟩ : scope_1397.Ctx backend hashModel params n i)) B ∧
      site_scope_1397_60.payload (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((sequential_generatedRoot_451.w_14_0 c4), ((sequential_generatedRoot_451.w_15_0 c4), ((sequential_generatedRoot_451.w_16_0 c4), ((sequential_generatedRoot_451.w_97_0 c4), ((sequential_generatedRoot_451.w_97_1 c4), ((sequential_generatedRoot_451.w_97_2 c4), ((sequential_generatedRoot_451.w_97_3 c4), ((sequential_generatedRoot_451.w_29_0 c4), ((sequential_generatedRoot_451.w_33_0 c4), ((sequential_generatedRoot_451.w_35_0 c4), ((sequential_generatedRoot_451.w_37_0 c4), ((sequential_generatedRoot_451.w_51_0 c4), ((sequential_generatedRoot_451.w_52_0 c4), ((sequential_generatedRoot_451.w_120_0 c4), ((sequential_generatedRoot_451.w_121_0 c4), ((sequential_generatedRoot_451.w_125_0 c4), ((sequential_generatedRoot_451.w_97_4 c4), ((sequential_generatedRoot_451.w_68_0 c4), ((sequential_generatedRoot_451.w_97_5 c4), ()))))))))))))))))))))))))), w⟩ : scope_1397.Ctx backend hashModel params n i) =
        fun _ _ ↦ reducePoly modulus_0 8 (Xe (slotExp e (familyAtInt (generatedRoot.w_245_0 ctx)
          (generatedRoot.w_247_0 ctx + 2 * ((n + 1 : Nat) : Int) + ((i + 1 : Nat) : Int))))) := by
  obtain ⟨i2, i3, i7, i9, i11, i13, i14, i15, i16, i20, i21, i25, i29, i33, i35, i37, i51, i52, i54, i55, i59, i64, i68, i77, i120, i121, i125, i161, i162⟩ := c4_in ctx c4 cur4 hc4
  have F := generatedRoot.facts ctx hbody
  have F0 := F.c0
  have F1 := F.c1
  have L := scope_1397.facts (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((sequential_generatedRoot_451.w_14_0 c4), ((sequential_generatedRoot_451.w_15_0 c4), ((sequential_generatedRoot_451.w_16_0 c4), ((sequential_generatedRoot_451.w_97_0 c4), ((sequential_generatedRoot_451.w_97_1 c4), ((sequential_generatedRoot_451.w_97_2 c4), ((sequential_generatedRoot_451.w_97_3 c4), ((sequential_generatedRoot_451.w_29_0 c4), ((sequential_generatedRoot_451.w_33_0 c4), ((sequential_generatedRoot_451.w_35_0 c4), ((sequential_generatedRoot_451.w_37_0 c4), ((sequential_generatedRoot_451.w_51_0 c4), ((sequential_generatedRoot_451.w_52_0 c4), ((sequential_generatedRoot_451.w_120_0 c4), ((sequential_generatedRoot_451.w_121_0 c4), ((sequential_generatedRoot_451.w_125_0 c4), ((sequential_generatedRoot_451.w_97_4 c4), ((sequential_generatedRoot_451.w_68_0 c4), ((sequential_generatedRoot_451.w_97_5 c4), ()))))))))))))))))))))))))), w⟩ : scope_1397.Ctx backend hashModel params n i) hb
  have L0 := L.c0
  have L2 := L.c2
  have e6 : scope_1397.w_6_0 (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((sequential_generatedRoot_451.w_14_0 c4), ((sequential_generatedRoot_451.w_15_0 c4), ((sequential_generatedRoot_451.w_16_0 c4), ((sequential_generatedRoot_451.w_97_0 c4), ((sequential_generatedRoot_451.w_97_1 c4), ((sequential_generatedRoot_451.w_97_2 c4), ((sequential_generatedRoot_451.w_97_3 c4), ((sequential_generatedRoot_451.w_29_0 c4), ((sequential_generatedRoot_451.w_33_0 c4), ((sequential_generatedRoot_451.w_35_0 c4), ((sequential_generatedRoot_451.w_37_0 c4), ((sequential_generatedRoot_451.w_51_0 c4), ((sequential_generatedRoot_451.w_52_0 c4), ((sequential_generatedRoot_451.w_120_0 c4), ((sequential_generatedRoot_451.w_121_0 c4), ((sequential_generatedRoot_451.w_125_0 c4), ((sequential_generatedRoot_451.w_97_4 c4), ((sequential_generatedRoot_451.w_68_0 c4), ((sequential_generatedRoot_451.w_97_5 c4), ()))))))))))))))))))))))))), w⟩ : scope_1397.Ctx backend hashModel params n i) = familyAtInt (generatedRoot.w_245_0 ctx) (generatedRoot.w_247_0 ctx + 2 * ((n + 1 : Nat) : Int) + ((i + 1 : Nat) : Int)) := by
    rw [familyGetDynamic_at L0.h6_0, show scope_1397.w_2_0 (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((sequential_generatedRoot_451.w_14_0 c4), ((sequential_generatedRoot_451.w_15_0 c4), ((sequential_generatedRoot_451.w_16_0 c4), ((sequential_generatedRoot_451.w_97_0 c4), ((sequential_generatedRoot_451.w_97_1 c4), ((sequential_generatedRoot_451.w_97_2 c4), ((sequential_generatedRoot_451.w_97_3 c4), ((sequential_generatedRoot_451.w_29_0 c4), ((sequential_generatedRoot_451.w_33_0 c4), ((sequential_generatedRoot_451.w_35_0 c4), ((sequential_generatedRoot_451.w_37_0 c4), ((sequential_generatedRoot_451.w_51_0 c4), ((sequential_generatedRoot_451.w_52_0 c4), ((sequential_generatedRoot_451.w_120_0 c4), ((sequential_generatedRoot_451.w_121_0 c4), ((sequential_generatedRoot_451.w_125_0 c4), ((sequential_generatedRoot_451.w_97_4 c4), ((sequential_generatedRoot_451.w_68_0 c4), ((sequential_generatedRoot_451.w_97_5 c4), ()))))))))))))))))))))))))), w⟩ : scope_1397.Ctx backend hashModel params n i) = generatedRoot.w_245_0 ctx from i15]
    congr 1
    show sequential_generatedRoot_451.w_16_0 c4 + scope_1397.w_4_0 (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((sequential_generatedRoot_451.w_14_0 c4), ((sequential_generatedRoot_451.w_15_0 c4), ((sequential_generatedRoot_451.w_16_0 c4), ((sequential_generatedRoot_451.w_97_0 c4), ((sequential_generatedRoot_451.w_97_1 c4), ((sequential_generatedRoot_451.w_97_2 c4), ((sequential_generatedRoot_451.w_97_3 c4), ((sequential_generatedRoot_451.w_29_0 c4), ((sequential_generatedRoot_451.w_33_0 c4), ((sequential_generatedRoot_451.w_35_0 c4), ((sequential_generatedRoot_451.w_37_0 c4), ((sequential_generatedRoot_451.w_51_0 c4), ((sequential_generatedRoot_451.w_52_0 c4), ((sequential_generatedRoot_451.w_120_0 c4), ((sequential_generatedRoot_451.w_121_0 c4), ((sequential_generatedRoot_451.w_125_0 c4), ((sequential_generatedRoot_451.w_97_4 c4), ((sequential_generatedRoot_451.w_68_0 c4), ((sequential_generatedRoot_451.w_97_5 c4), ()))))))))))))))))))))))))), w⟩ : scope_1397.Ctx backend hashModel params n i) = _
    rw [show scope_1397.w_4_0 (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((sequential_generatedRoot_451.w_14_0 c4), ((sequential_generatedRoot_451.w_15_0 c4), ((sequential_generatedRoot_451.w_16_0 c4), ((sequential_generatedRoot_451.w_97_0 c4), ((sequential_generatedRoot_451.w_97_1 c4), ((sequential_generatedRoot_451.w_97_2 c4), ((sequential_generatedRoot_451.w_97_3 c4), ((sequential_generatedRoot_451.w_29_0 c4), ((sequential_generatedRoot_451.w_33_0 c4), ((sequential_generatedRoot_451.w_35_0 c4), ((sequential_generatedRoot_451.w_37_0 c4), ((sequential_generatedRoot_451.w_51_0 c4), ((sequential_generatedRoot_451.w_52_0 c4), ((sequential_generatedRoot_451.w_120_0 c4), ((sequential_generatedRoot_451.w_121_0 c4), ((sequential_generatedRoot_451.w_125_0 c4), ((sequential_generatedRoot_451.w_97_4 c4), ((sequential_generatedRoot_451.w_68_0 c4), ((sequential_generatedRoot_451.w_97_5 c4), ()))))))))))))))))))))))))), w⟩ : scope_1397.Ctx backend hashModel params n i) = 2 * ((n + 1 : Nat) : Int) + ((i + 1 : Nat) : Int) from member_off' hn, i16]
    ring
  rw [← e6]
  have hmv := familyAtInt_bit hmem (generatedRoot.w_247_0 ctx + 2 * ((n + 1 : Nat) : Int) + ((i + 1 : Nat) : Int))
  rw [← e6] at hmv
  have h16 : scope_1397.w_16_0 (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((sequential_generatedRoot_451.w_14_0 c4), ((sequential_generatedRoot_451.w_15_0 c4), ((sequential_generatedRoot_451.w_16_0 c4), ((sequential_generatedRoot_451.w_97_0 c4), ((sequential_generatedRoot_451.w_97_1 c4), ((sequential_generatedRoot_451.w_97_2 c4), ((sequential_generatedRoot_451.w_97_3 c4), ((sequential_generatedRoot_451.w_29_0 c4), ((sequential_generatedRoot_451.w_33_0 c4), ((sequential_generatedRoot_451.w_35_0 c4), ((sequential_generatedRoot_451.w_37_0 c4), ((sequential_generatedRoot_451.w_51_0 c4), ((sequential_generatedRoot_451.w_52_0 c4), ((sequential_generatedRoot_451.w_120_0 c4), ((sequential_generatedRoot_451.w_121_0 c4), ((sequential_generatedRoot_451.w_125_0 c4), ((sequential_generatedRoot_451.w_97_4 c4), ((sequential_generatedRoot_451.w_68_0 c4), ((sequential_generatedRoot_451.w_97_5 c4), ()))))))))))))))))))))))))), w⟩ : scope_1397.Ctx backend hashModel params n i) = 0 := by
    show scope_1397.w_6_0 (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((sequential_generatedRoot_451.w_14_0 c4), ((sequential_generatedRoot_451.w_15_0 c4), ((sequential_generatedRoot_451.w_16_0 c4), ((sequential_generatedRoot_451.w_97_0 c4), ((sequential_generatedRoot_451.w_97_1 c4), ((sequential_generatedRoot_451.w_97_2 c4), ((sequential_generatedRoot_451.w_97_3 c4), ((sequential_generatedRoot_451.w_29_0 c4), ((sequential_generatedRoot_451.w_33_0 c4), ((sequential_generatedRoot_451.w_35_0 c4), ((sequential_generatedRoot_451.w_37_0 c4), ((sequential_generatedRoot_451.w_51_0 c4), ((sequential_generatedRoot_451.w_52_0 c4), ((sequential_generatedRoot_451.w_120_0 c4), ((sequential_generatedRoot_451.w_121_0 c4), ((sequential_generatedRoot_451.w_125_0 c4), ((sequential_generatedRoot_451.w_97_4 c4), ((sequential_generatedRoot_451.w_68_0 c4), ((sequential_generatedRoot_451.w_97_5 c4), ()))))))))))))))))))))))))), w⟩ : scope_1397.Ctx backend hashModel params n i) % 1 = 0
    exact Int.emod_one _
  have h55 : scope_1397.w_55_0 (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((sequential_generatedRoot_451.w_14_0 c4), ((sequential_generatedRoot_451.w_15_0 c4), ((sequential_generatedRoot_451.w_16_0 c4), ((sequential_generatedRoot_451.w_97_0 c4), ((sequential_generatedRoot_451.w_97_1 c4), ((sequential_generatedRoot_451.w_97_2 c4), ((sequential_generatedRoot_451.w_97_3 c4), ((sequential_generatedRoot_451.w_29_0 c4), ((sequential_generatedRoot_451.w_33_0 c4), ((sequential_generatedRoot_451.w_35_0 c4), ((sequential_generatedRoot_451.w_37_0 c4), ((sequential_generatedRoot_451.w_51_0 c4), ((sequential_generatedRoot_451.w_52_0 c4), ((sequential_generatedRoot_451.w_120_0 c4), ((sequential_generatedRoot_451.w_121_0 c4), ((sequential_generatedRoot_451.w_125_0 c4), ((sequential_generatedRoot_451.w_97_4 c4), ((sequential_generatedRoot_451.w_68_0 c4), ((sequential_generatedRoot_451.w_97_5 c4), ()))))))))))))))))))))))))), w⟩ : scope_1397.Ctx backend hashModel params n i) = 0 := by
    show scope_1397.w_6_0 (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((sequential_generatedRoot_451.w_14_0 c4), ((sequential_generatedRoot_451.w_15_0 c4), ((sequential_generatedRoot_451.w_16_0 c4), ((sequential_generatedRoot_451.w_97_0 c4), ((sequential_generatedRoot_451.w_97_1 c4), ((sequential_generatedRoot_451.w_97_2 c4), ((sequential_generatedRoot_451.w_97_3 c4), ((sequential_generatedRoot_451.w_29_0 c4), ((sequential_generatedRoot_451.w_33_0 c4), ((sequential_generatedRoot_451.w_35_0 c4), ((sequential_generatedRoot_451.w_37_0 c4), ((sequential_generatedRoot_451.w_51_0 c4), ((sequential_generatedRoot_451.w_52_0 c4), ((sequential_generatedRoot_451.w_120_0 c4), ((sequential_generatedRoot_451.w_121_0 c4), ((sequential_generatedRoot_451.w_125_0 c4), ((sequential_generatedRoot_451.w_97_4 c4), ((sequential_generatedRoot_451.w_68_0 c4), ((sequential_generatedRoot_451.w_97_5 c4), ()))))))))))))))))))))))))), w⟩ : scope_1397.Ctx backend hashModel params n i) % 1 = 0
    exact Int.emod_one _
  have hpub0 : generatedRoot.w_116_0 ctx = generatedRoot.w_79_10 ctx 0 :=
    familyGetStatic_eq (k := 0) (by norm_num) F0.h116_0
  have hpub1 : generatedRoot.w_126_0 ctx = generatedRoot.w_79_11 ctx 0 :=
    familyGetStatic_eq (k := 0) (by norm_num) F1.h126_0
  refine ⟨?_, ?_⟩
  · have hlab := S.label 0
    rw [hle] at hlab
    have h17 : scope_1397.w_17_0 (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((sequential_generatedRoot_451.w_14_0 c4), ((sequential_generatedRoot_451.w_15_0 c4), ((sequential_generatedRoot_451.w_16_0 c4), ((sequential_generatedRoot_451.w_97_0 c4), ((sequential_generatedRoot_451.w_97_1 c4), ((sequential_generatedRoot_451.w_97_2 c4), ((sequential_generatedRoot_451.w_97_3 c4), ((sequential_generatedRoot_451.w_29_0 c4), ((sequential_generatedRoot_451.w_33_0 c4), ((sequential_generatedRoot_451.w_35_0 c4), ((sequential_generatedRoot_451.w_37_0 c4), ((sequential_generatedRoot_451.w_51_0 c4), ((sequential_generatedRoot_451.w_52_0 c4), ((sequential_generatedRoot_451.w_120_0 c4), ((sequential_generatedRoot_451.w_121_0 c4), ((sequential_generatedRoot_451.w_125_0 c4), ((sequential_generatedRoot_451.w_97_4 c4), ((sequential_generatedRoot_451.w_68_0 c4), ((sequential_generatedRoot_451.w_97_5 c4), ()))))))))))))))))))))))))), w⟩ : scope_1397.Ctx backend hashModel params n i) = generatedRoot.w_79_4 ctx 0 := by
      rw [familyGetDynamic_at L0.h17_0, h16, show scope_1397.w_14_0 (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((sequential_generatedRoot_451.w_14_0 c4), ((sequential_generatedRoot_451.w_15_0 c4), ((sequential_generatedRoot_451.w_16_0 c4), ((sequential_generatedRoot_451.w_97_0 c4), ((sequential_generatedRoot_451.w_97_1 c4), ((sequential_generatedRoot_451.w_97_2 c4), ((sequential_generatedRoot_451.w_97_3 c4), ((sequential_generatedRoot_451.w_29_0 c4), ((sequential_generatedRoot_451.w_33_0 c4), ((sequential_generatedRoot_451.w_35_0 c4), ((sequential_generatedRoot_451.w_37_0 c4), ((sequential_generatedRoot_451.w_51_0 c4), ((sequential_generatedRoot_451.w_52_0 c4), ((sequential_generatedRoot_451.w_120_0 c4), ((sequential_generatedRoot_451.w_121_0 c4), ((sequential_generatedRoot_451.w_125_0 c4), ((sequential_generatedRoot_451.w_97_4 c4), ((sequential_generatedRoot_451.w_68_0 c4), ((sequential_generatedRoot_451.w_97_5 c4), ()))))))))))))))))))))))))), w⟩ : scope_1397.Ctx backend hashModel params n i) = generatedRoot.w_79_4 ctx from i29]
      rfl
    have h21 : scope_1397.w_21_0 (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((sequential_generatedRoot_451.w_14_0 c4), ((sequential_generatedRoot_451.w_15_0 c4), ((sequential_generatedRoot_451.w_16_0 c4), ((sequential_generatedRoot_451.w_97_0 c4), ((sequential_generatedRoot_451.w_97_1 c4), ((sequential_generatedRoot_451.w_97_2 c4), ((sequential_generatedRoot_451.w_97_3 c4), ((sequential_generatedRoot_451.w_29_0 c4), ((sequential_generatedRoot_451.w_33_0 c4), ((sequential_generatedRoot_451.w_35_0 c4), ((sequential_generatedRoot_451.w_37_0 c4), ((sequential_generatedRoot_451.w_51_0 c4), ((sequential_generatedRoot_451.w_52_0 c4), ((sequential_generatedRoot_451.w_120_0 c4), ((sequential_generatedRoot_451.w_121_0 c4), ((sequential_generatedRoot_451.w_125_0 c4), ((sequential_generatedRoot_451.w_97_4 c4), ((sequential_generatedRoot_451.w_68_0 c4), ((sequential_generatedRoot_451.w_97_5 c4), ()))))))))))))))))))))))))), w⟩ : scope_1397.Ctx backend hashModel params n i) = generatedRoot.w_79_5 ctx 0 := by
      rw [familyGetDynamic_at L0.h21_0, h16, show scope_1397.w_20_0 (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((sequential_generatedRoot_451.w_14_0 c4), ((sequential_generatedRoot_451.w_15_0 c4), ((sequential_generatedRoot_451.w_16_0 c4), ((sequential_generatedRoot_451.w_97_0 c4), ((sequential_generatedRoot_451.w_97_1 c4), ((sequential_generatedRoot_451.w_97_2 c4), ((sequential_generatedRoot_451.w_97_3 c4), ((sequential_generatedRoot_451.w_29_0 c4), ((sequential_generatedRoot_451.w_33_0 c4), ((sequential_generatedRoot_451.w_35_0 c4), ((sequential_generatedRoot_451.w_37_0 c4), ((sequential_generatedRoot_451.w_51_0 c4), ((sequential_generatedRoot_451.w_52_0 c4), ((sequential_generatedRoot_451.w_120_0 c4), ((sequential_generatedRoot_451.w_121_0 c4), ((sequential_generatedRoot_451.w_125_0 c4), ((sequential_generatedRoot_451.w_97_4 c4), ((sequential_generatedRoot_451.w_68_0 c4), ((sequential_generatedRoot_451.w_97_5 c4), ()))))))))))))))))))))))))), w⟩ : scope_1397.Ctx backend hashModel params n i) = generatedRoot.w_79_5 ctx from i35]
      rfl
    have h19 := L0.h19_0
    have h23 := L0.h23_0
    rw [h17] at h19
    rw [h21] at h23
    have e18 : scope_1397.w_18_0 (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((sequential_generatedRoot_451.w_14_0 c4), ((sequential_generatedRoot_451.w_15_0 c4), ((sequential_generatedRoot_451.w_16_0 c4), ((sequential_generatedRoot_451.w_97_0 c4), ((sequential_generatedRoot_451.w_97_1 c4), ((sequential_generatedRoot_451.w_97_2 c4), ((sequential_generatedRoot_451.w_97_3 c4), ((sequential_generatedRoot_451.w_29_0 c4), ((sequential_generatedRoot_451.w_33_0 c4), ((sequential_generatedRoot_451.w_35_0 c4), ((sequential_generatedRoot_451.w_37_0 c4), ((sequential_generatedRoot_451.w_51_0 c4), ((sequential_generatedRoot_451.w_52_0 c4), ((sequential_generatedRoot_451.w_120_0 c4), ((sequential_generatedRoot_451.w_121_0 c4), ((sequential_generatedRoot_451.w_125_0 c4), ((sequential_generatedRoot_451.w_97_4 c4), ((sequential_generatedRoot_451.w_68_0 c4), ((sequential_generatedRoot_451.w_97_5 c4), ()))))))))))))))))))))))))), w⟩ : scope_1397.Ctx backend hashModel params n i) = generatedRoot.w_79_10 ctx 0 := i33.trans hpub0
    have e22 : scope_1397.w_22_0 (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((sequential_generatedRoot_451.w_14_0 c4), ((sequential_generatedRoot_451.w_15_0 c4), ((sequential_generatedRoot_451.w_16_0 c4), ((sequential_generatedRoot_451.w_97_0 c4), ((sequential_generatedRoot_451.w_97_1 c4), ((sequential_generatedRoot_451.w_97_2 c4), ((sequential_generatedRoot_451.w_97_3 c4), ((sequential_generatedRoot_451.w_29_0 c4), ((sequential_generatedRoot_451.w_33_0 c4), ((sequential_generatedRoot_451.w_35_0 c4), ((sequential_generatedRoot_451.w_37_0 c4), ((sequential_generatedRoot_451.w_51_0 c4), ((sequential_generatedRoot_451.w_52_0 c4), ((sequential_generatedRoot_451.w_120_0 c4), ((sequential_generatedRoot_451.w_121_0 c4), ((sequential_generatedRoot_451.w_125_0 c4), ((sequential_generatedRoot_451.w_97_4 c4), ((sequential_generatedRoot_451.w_68_0 c4), ((sequential_generatedRoot_451.w_97_5 c4), ()))))))))))))))))))))))))), w⟩ : scope_1397.Ctx backend hashModel params n i) = generatedRoot.w_79_11 ctx 0 := i37.trans hpub1
    rw [e18] at h19
    rw [e22] at h23
    have hA : site_scope_1397_60.Aa (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((sequential_generatedRoot_451.w_14_0 c4), ((sequential_generatedRoot_451.w_15_0 c4), ((sequential_generatedRoot_451.w_16_0 c4), ((sequential_generatedRoot_451.w_97_0 c4), ((sequential_generatedRoot_451.w_97_1 c4), ((sequential_generatedRoot_451.w_97_2 c4), ((sequential_generatedRoot_451.w_97_3 c4), ((sequential_generatedRoot_451.w_29_0 c4), ((sequential_generatedRoot_451.w_33_0 c4), ((sequential_generatedRoot_451.w_35_0 c4), ((sequential_generatedRoot_451.w_37_0 c4), ((sequential_generatedRoot_451.w_51_0 c4), ((sequential_generatedRoot_451.w_52_0 c4), ((sequential_generatedRoot_451.w_120_0 c4), ((sequential_generatedRoot_451.w_121_0 c4), ((sequential_generatedRoot_451.w_125_0 c4), ((sequential_generatedRoot_451.w_97_4 c4), ((sequential_generatedRoot_451.w_68_0 c4), ((sequential_generatedRoot_451.w_97_5 c4), ()))))))))))))))))))))))))), w⟩ : scope_1397.Ctx backend hashModel params n i) = rootKey hashModel (generatedRoot.w_26_0 ctx)
        tagLabel [.bytes wMember, .integer (scope_1397.w_6_0 (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((sequential_generatedRoot_451.w_14_0 c4), ((sequential_generatedRoot_451.w_15_0 c4), ((sequential_generatedRoot_451.w_16_0 c4), ((sequential_generatedRoot_451.w_97_0 c4), ((sequential_generatedRoot_451.w_97_1 c4), ((sequential_generatedRoot_451.w_97_2 c4), ((sequential_generatedRoot_451.w_97_3 c4), ((sequential_generatedRoot_451.w_29_0 c4), ((sequential_generatedRoot_451.w_33_0 c4), ((sequential_generatedRoot_451.w_35_0 c4), ((sequential_generatedRoot_451.w_37_0 c4), ((sequential_generatedRoot_451.w_51_0 c4), ((sequential_generatedRoot_451.w_52_0 c4), ((sequential_generatedRoot_451.w_120_0 c4), ((sequential_generatedRoot_451.w_121_0 c4), ((sequential_generatedRoot_451.w_125_0 c4), ((sequential_generatedRoot_451.w_97_4 c4), ((sequential_generatedRoot_451.w_68_0 c4), ((sequential_generatedRoot_451.w_97_5 c4), ()))))))))))))))))))))))))), w⟩ : scope_1397.Ctx backend hashModel params n i))] 1 := by
      simp only [site_scope_1397_60.Aa, show scope_1397.w_1_0 (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((sequential_generatedRoot_451.w_14_0 c4), ((sequential_generatedRoot_451.w_15_0 c4), ((sequential_generatedRoot_451.w_16_0 c4), ((sequential_generatedRoot_451.w_97_0 c4), ((sequential_generatedRoot_451.w_97_1 c4), ((sequential_generatedRoot_451.w_97_2 c4), ((sequential_generatedRoot_451.w_97_3 c4), ((sequential_generatedRoot_451.w_29_0 c4), ((sequential_generatedRoot_451.w_33_0 c4), ((sequential_generatedRoot_451.w_35_0 c4), ((sequential_generatedRoot_451.w_37_0 c4), ((sequential_generatedRoot_451.w_51_0 c4), ((sequential_generatedRoot_451.w_52_0 c4), ((sequential_generatedRoot_451.w_120_0 c4), ((sequential_generatedRoot_451.w_121_0 c4), ((sequential_generatedRoot_451.w_125_0 c4), ((sequential_generatedRoot_451.w_97_4 c4), ((sequential_generatedRoot_451.w_68_0 c4), ((sequential_generatedRoot_451.w_97_5 c4), ()))))))))))))))))))))))))), w⟩ : scope_1397.Ctx backend hashModel params n i) = generatedRoot.w_26_0 ctx from i14]
      rfl
    rw [hA]
    exact slot_rows (lab := ![generatedRoot.w_79_4 ctx 0, generatedRoot.w_79_5 ctx 0])
      (pub := ![generatedRoot.w_79_10 ctx 0, generatedRoot.w_79_11 ctx 0]) hlab S.pub hmv h19 h23
  · have h56 : scope_1397.w_56_0 (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((sequential_generatedRoot_451.w_14_0 c4), ((sequential_generatedRoot_451.w_15_0 c4), ((sequential_generatedRoot_451.w_16_0 c4), ((sequential_generatedRoot_451.w_97_0 c4), ((sequential_generatedRoot_451.w_97_1 c4), ((sequential_generatedRoot_451.w_97_2 c4), ((sequential_generatedRoot_451.w_97_3 c4), ((sequential_generatedRoot_451.w_29_0 c4), ((sequential_generatedRoot_451.w_33_0 c4), ((sequential_generatedRoot_451.w_35_0 c4), ((sequential_generatedRoot_451.w_37_0 c4), ((sequential_generatedRoot_451.w_51_0 c4), ((sequential_generatedRoot_451.w_52_0 c4), ((sequential_generatedRoot_451.w_120_0 c4), ((sequential_generatedRoot_451.w_121_0 c4), ((sequential_generatedRoot_451.w_125_0 c4), ((sequential_generatedRoot_451.w_97_4 c4), ((sequential_generatedRoot_451.w_68_0 c4), ((sequential_generatedRoot_451.w_97_5 c4), ()))))))))))))))))))))))))), w⟩ : scope_1397.Ctx backend hashModel params n i) = generatedRoot.w_79_13 ctx 0 := by
      rw [familyGetDynamic_at L2.h56_0, h55, show scope_1397.w_53_0 (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((sequential_generatedRoot_451.w_14_0 c4), ((sequential_generatedRoot_451.w_15_0 c4), ((sequential_generatedRoot_451.w_16_0 c4), ((sequential_generatedRoot_451.w_97_0 c4), ((sequential_generatedRoot_451.w_97_1 c4), ((sequential_generatedRoot_451.w_97_2 c4), ((sequential_generatedRoot_451.w_97_3 c4), ((sequential_generatedRoot_451.w_29_0 c4), ((sequential_generatedRoot_451.w_33_0 c4), ((sequential_generatedRoot_451.w_35_0 c4), ((sequential_generatedRoot_451.w_37_0 c4), ((sequential_generatedRoot_451.w_51_0 c4), ((sequential_generatedRoot_451.w_52_0 c4), ((sequential_generatedRoot_451.w_120_0 c4), ((sequential_generatedRoot_451.w_121_0 c4), ((sequential_generatedRoot_451.w_125_0 c4), ((sequential_generatedRoot_451.w_97_4 c4), ((sequential_generatedRoot_451.w_68_0 c4), ((sequential_generatedRoot_451.w_97_5 c4), ()))))))))))))))))))))))))), w⟩ : scope_1397.Ctx backend hashModel params n i) = generatedRoot.w_79_13 ctx from i68]
      rfl
    have h58 := L2.h58_0
    rw [h56, hlp] at h58
    exact slot_payload rfl h58

/-- **Stage one of member `n + 1`** (`bucket_sum_sequential_generatedRoot_451_97`). -/
theorem prf1L_member {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} (ctx : generatedRoot.Ctx backend hashModel params) {outputs : Int}
    (hbody : generatedRoot.body backend hashModel params ctx.inputs outputs ctx.witness)
    {L : MxxRuntime.RegularLayout modulus_0} (hL : backend.regularLayout modulus_0 8 = some L)
    (hexact : L.droppedModuli = 0) (hm : 1 * L.digitCount = 25)
    {G : ExactMatrix modulus_0 8 1 25} {sm tp : ErrorPoly 8} {z B e : Nat}
    {labelPayload : Fin 1 → ErrorPoly 8} {anchor : Fin 2 → ExactMatrix modulus_0 8 1 54}
    (S : lastInput ctx G sm tp z B labelPayload anchor) (hle : labelPayload 0 = Xe e)
    (hlp : generatedRoot.w_79_13 ctx 0 = fun _ _ ↦ reducePoly modulus_0 8 (Xe e))
    (hG : gadgetMatrixRuns backend 4096 25 G)
    (hmem : ∀ k, generatedRoot.w_251_0 ctx k = 0 ∨ generatedRoot.w_251_0 ctx k = 1)
    {n : Nat} (hn : n < 7) (c4 : sequential_generatedRoot_451.Ctx backend hashModel params n)
    (cur4 : (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × Unit) (hc4 : c4.inputs = (cur4.1, (cur4.2.1, (cur4.2.2.1, (cur4.2.2.2.1, (cur4.2.2.2.2.1, (cur4.2.2.2.2.2.1, ((generatedRoot.w_233_0 ctx), ((generatedRoot.w_235_0 ctx), ((generatedRoot.w_239_0 ctx), ((generatedRoot.w_241_0 ctx), ((generatedRoot.w_243_0 ctx), ((generatedRoot.w_26_0 ctx), ((generatedRoot.w_26_0 ctx), ((generatedRoot.w_245_0 ctx), ((generatedRoot.w_247_0 ctx), ((generatedRoot.w_251_0 ctx), ((generatedRoot.w_253_0 ctx), ((generatedRoot.w_26_0 ctx), ((generatedRoot.w_79_4 ctx), ((generatedRoot.w_116_0 ctx), ((generatedRoot.w_79_5 ctx), ((generatedRoot.w_126_0 ctx), ((generatedRoot.w_140_0 ctx), ((generatedRoot.w_82_0 ctx), ((generatedRoot.w_279_0 ctx), ((generatedRoot.w_281_0 ctx), ((generatedRoot.w_285_0 ctx), ((generatedRoot.w_290_0 ctx), ((generatedRoot.w_79_13 ctx), ((generatedRoot.w_302_0 ctx), ((generatedRoot.w_345_0 ctx), ((generatedRoot.w_347_0 ctx), ((generatedRoot.w_351_0 ctx), ((generatedRoot.w_79_8 ctx), ((generatedRoot.w_79_9 ctx), ()))))))))))))))))))))))))))))))))))))
    {o4 : (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × Unit}
    (hb4 : sequential_generatedRoot_451.body backend hashModel params n c4.inputs o4 c4.witness)
    (sel : Nat → Int)
    (hrhs0 : ∀ j, reducePoly modulus_0 8 tp • site_sequential_generatedRoot_451_95.top c4 j +
      site_sequential_generatedRoot_451_95.bot c4 j = reducePoly modulus_0 8 ((sel 0 : ErrorPoly 8) * unitPair tp j) • G)
    (hrhs1 : ∀ (cur : (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × Unit) (w : scope_1394.Witness) {o : (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × Unit},
      scope_1394.body backend hashModel params n 0 (cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((sequential_generatedRoot_451.w_14_0 c4), ((sequential_generatedRoot_451.w_20_0 c4), ((sequential_generatedRoot_451.w_21_0 c4), ((sequential_generatedRoot_451.w_25_0 c4), ((sequential_generatedRoot_451.w_29_0 c4), ((sequential_generatedRoot_451.w_33_0 c4), ((sequential_generatedRoot_451.w_35_0 c4), ((sequential_generatedRoot_451.w_37_0 c4), ((sequential_generatedRoot_451.w_51_0 c4), ((sequential_generatedRoot_451.w_52_0 c4), ((sequential_generatedRoot_451.w_54_0 c4), ((sequential_generatedRoot_451.w_55_0 c4), ((sequential_generatedRoot_451.w_59_0 c4), ((sequential_generatedRoot_451.w_64_0 c4), ((sequential_generatedRoot_451.w_68_0 c4), ((sequential_generatedRoot_451.w_77_0 c4), ())))))))))))))))))))))) o w →
      ∀ j, reducePoly modulus_0 8 tp • site_scope_1394_85.top (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((sequential_generatedRoot_451.w_14_0 c4), ((sequential_generatedRoot_451.w_20_0 c4), ((sequential_generatedRoot_451.w_21_0 c4), ((sequential_generatedRoot_451.w_25_0 c4), ((sequential_generatedRoot_451.w_29_0 c4), ((sequential_generatedRoot_451.w_33_0 c4), ((sequential_generatedRoot_451.w_35_0 c4), ((sequential_generatedRoot_451.w_37_0 c4), ((sequential_generatedRoot_451.w_51_0 c4), ((sequential_generatedRoot_451.w_52_0 c4), ((sequential_generatedRoot_451.w_54_0 c4), ((sequential_generatedRoot_451.w_55_0 c4), ((sequential_generatedRoot_451.w_59_0 c4), ((sequential_generatedRoot_451.w_64_0 c4), ((sequential_generatedRoot_451.w_68_0 c4), ((sequential_generatedRoot_451.w_77_0 c4), ())))))))))))))))))))))), w⟩ : scope_1394.Ctx backend hashModel params n 0) j +
        site_scope_1394_85.bot (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((sequential_generatedRoot_451.w_14_0 c4), ((sequential_generatedRoot_451.w_20_0 c4), ((sequential_generatedRoot_451.w_21_0 c4), ((sequential_generatedRoot_451.w_25_0 c4), ((sequential_generatedRoot_451.w_29_0 c4), ((sequential_generatedRoot_451.w_33_0 c4), ((sequential_generatedRoot_451.w_35_0 c4), ((sequential_generatedRoot_451.w_37_0 c4), ((sequential_generatedRoot_451.w_51_0 c4), ((sequential_generatedRoot_451.w_52_0 c4), ((sequential_generatedRoot_451.w_54_0 c4), ((sequential_generatedRoot_451.w_55_0 c4), ((sequential_generatedRoot_451.w_59_0 c4), ((sequential_generatedRoot_451.w_64_0 c4), ((sequential_generatedRoot_451.w_68_0 c4), ((sequential_generatedRoot_451.w_77_0 c4), ())))))))))))))))))))))), w⟩ : scope_1394.Ctx backend hashModel params n 0) j =
        reducePoly modulus_0 8 ((sel 1 : ErrorPoly 8) * unitPair tp j) • G)
    {k : Fin 2} (hk : sel k = 1) (hother : ∀ i : Fin 2, i ≠ k → sel i = 0) :
    Rel sm ![![sequential_generatedRoot_451.w_97_0 c4, sequential_generatedRoot_451.w_97_1 c4],
        ![sequential_generatedRoot_451.w_97_2 c4, sequential_generatedRoot_451.w_97_3 c4]]
      (fun j ↦ reducePoly modulus_0 8 ((Xe (slotExp e (familyAtInt (generatedRoot.w_251_0 ctx)
        (generatedRoot.w_253_0 ctx + 2 * ((n + 1 : Nat) : Int) + ((k : Nat) : Int)))) * Xe 0) * unitPair tp j) • G)
      ![sequential_generatedRoot_451.w_97_4 c4, sequential_generatedRoot_451.w_97_5 c4]
      (2 * ((25 + 25) * 8 * (((25 + 25) * 8 * B * (L.base / 2) + 1 * B)) * (L.base / 2) + 8 * 1 * 0)) := by
  obtain ⟨hpub, hacc, hpay⟩ := prf1L_slot0 ctx hbody S hle hlp hmem hn c4 cur4 hc4 hb4
  refine bucket_sum_sequential_generatedRoot_451_97 c4 hb4 hL hexact hm hG
    (α := fun m ↦ Xe (slotExp e (familyAtInt (generatedRoot.w_251_0 ctx)
      (generatedRoot.w_253_0 ctx + 2 * ((n + 1 : Nat) : Int) + ((m : Nat) : Int))))) (K := 1) sel
    (fun _ ↦ smulGain_root_pow (n := 8) (by norm_num) _)
    (fun _ ↦ by simp only [Xe, pow_zero, mul_one]; exact polyNorm_Xe (n := 8) (by norm_num) _)
    hpub hacc hpay (eB := fun _ ↦ 0)
    (fun j ↦ by rw [reduceMatrix_zero', add_zero]; exact hrhs0 j) (fun _ ↦ coeffBound_zero')
    (fun i hi cur w o hb ↦ ?_) hk hother
  obtain rfl : i = 0 := by omega
  obtain ⟨h1, h2, h3⟩ := prf1L_slot_loop ctx hbody S hle hlp hmem hn c4 cur4 hc4 cur w hb
  exact ⟨h1, h2, h3, fun _ ↦ 0, fun _ ↦ coeffBound_zero',
    fun j ↦ by rw [reduceMatrix_zero', add_zero]; exact hrhs1 cur w hb j⟩

/-- **Stage two of member `n + 1`** (`bucket_sum_sequential_generatedRoot_451_160`). -/
theorem prf2L_member {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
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
    {n : Nat} (hn : n < 7) (c4 : sequential_generatedRoot_451.Ctx backend hashModel params n)
    (cur4 : (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × Unit) (hc4 : c4.inputs = (cur4.1, (cur4.2.1, (cur4.2.2.1, (cur4.2.2.2.1, (cur4.2.2.2.2.1, (cur4.2.2.2.2.2.1, ((generatedRoot.w_233_0 ctx), ((generatedRoot.w_235_0 ctx), ((generatedRoot.w_239_0 ctx), ((generatedRoot.w_241_0 ctx), ((generatedRoot.w_243_0 ctx), ((generatedRoot.w_26_0 ctx), ((generatedRoot.w_26_0 ctx), ((generatedRoot.w_245_0 ctx), ((generatedRoot.w_247_0 ctx), ((generatedRoot.w_251_0 ctx), ((generatedRoot.w_253_0 ctx), ((generatedRoot.w_26_0 ctx), ((generatedRoot.w_79_4 ctx), ((generatedRoot.w_116_0 ctx), ((generatedRoot.w_79_5 ctx), ((generatedRoot.w_126_0 ctx), ((generatedRoot.w_140_0 ctx), ((generatedRoot.w_82_0 ctx), ((generatedRoot.w_279_0 ctx), ((generatedRoot.w_281_0 ctx), ((generatedRoot.w_285_0 ctx), ((generatedRoot.w_290_0 ctx), ((generatedRoot.w_79_13 ctx), ((generatedRoot.w_302_0 ctx), ((generatedRoot.w_345_0 ctx), ((generatedRoot.w_347_0 ctx), ((generatedRoot.w_351_0 ctx), ((generatedRoot.w_79_8 ctx), ((generatedRoot.w_79_9 ctx), ()))))))))))))))))))))))))))))))))))))
    {o4 : (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × Unit}
    (hb4 : sequential_generatedRoot_451.body backend hashModel params n c4.inputs o4 c4.witness)
    {a Bs : Nat}
    (hacc : Rel sm ![![sequential_generatedRoot_451.w_97_0 c4, sequential_generatedRoot_451.w_97_1 c4],
        ![sequential_generatedRoot_451.w_97_2 c4, sequential_generatedRoot_451.w_97_3 c4]]
      (fun j ↦ reducePoly modulus_0 8 (Xe a * unitPair tp j) • G)
      ![sequential_generatedRoot_451.w_97_4 c4, sequential_generatedRoot_451.w_97_5 c4] Bs)
    (sel : Nat → Int)
    (hrhs0 : ∀ j, reducePoly modulus_0 8 tp • site_sequential_generatedRoot_451_158.top c4 j +
      site_sequential_generatedRoot_451_158.bot c4 j = reducePoly modulus_0 8 ((sel 0 : ErrorPoly 8) * unitPair tp j) • G)
    (hrhs1 : ∀ (cur : (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × Unit) (w : scope_1397.Witness) {o : (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × Unit},
      scope_1397.body backend hashModel params n 0 (cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((sequential_generatedRoot_451.w_14_0 c4), ((sequential_generatedRoot_451.w_15_0 c4), ((sequential_generatedRoot_451.w_16_0 c4), ((sequential_generatedRoot_451.w_97_0 c4), ((sequential_generatedRoot_451.w_97_1 c4), ((sequential_generatedRoot_451.w_97_2 c4), ((sequential_generatedRoot_451.w_97_3 c4), ((sequential_generatedRoot_451.w_29_0 c4), ((sequential_generatedRoot_451.w_33_0 c4), ((sequential_generatedRoot_451.w_35_0 c4), ((sequential_generatedRoot_451.w_37_0 c4), ((sequential_generatedRoot_451.w_51_0 c4), ((sequential_generatedRoot_451.w_52_0 c4), ((sequential_generatedRoot_451.w_120_0 c4), ((sequential_generatedRoot_451.w_121_0 c4), ((sequential_generatedRoot_451.w_125_0 c4), ((sequential_generatedRoot_451.w_97_4 c4), ((sequential_generatedRoot_451.w_68_0 c4), ((sequential_generatedRoot_451.w_97_5 c4), ()))))))))))))))))))))))))) o w →
      ∀ j, reducePoly modulus_0 8 tp • site_scope_1397_88.top (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((sequential_generatedRoot_451.w_14_0 c4), ((sequential_generatedRoot_451.w_15_0 c4), ((sequential_generatedRoot_451.w_16_0 c4), ((sequential_generatedRoot_451.w_97_0 c4), ((sequential_generatedRoot_451.w_97_1 c4), ((sequential_generatedRoot_451.w_97_2 c4), ((sequential_generatedRoot_451.w_97_3 c4), ((sequential_generatedRoot_451.w_29_0 c4), ((sequential_generatedRoot_451.w_33_0 c4), ((sequential_generatedRoot_451.w_35_0 c4), ((sequential_generatedRoot_451.w_37_0 c4), ((sequential_generatedRoot_451.w_51_0 c4), ((sequential_generatedRoot_451.w_52_0 c4), ((sequential_generatedRoot_451.w_120_0 c4), ((sequential_generatedRoot_451.w_121_0 c4), ((sequential_generatedRoot_451.w_125_0 c4), ((sequential_generatedRoot_451.w_97_4 c4), ((sequential_generatedRoot_451.w_68_0 c4), ((sequential_generatedRoot_451.w_97_5 c4), ()))))))))))))))))))))))))), w⟩ : scope_1397.Ctx backend hashModel params n 0) j +
        site_scope_1397_88.bot (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((sequential_generatedRoot_451.w_14_0 c4), ((sequential_generatedRoot_451.w_15_0 c4), ((sequential_generatedRoot_451.w_16_0 c4), ((sequential_generatedRoot_451.w_97_0 c4), ((sequential_generatedRoot_451.w_97_1 c4), ((sequential_generatedRoot_451.w_97_2 c4), ((sequential_generatedRoot_451.w_97_3 c4), ((sequential_generatedRoot_451.w_29_0 c4), ((sequential_generatedRoot_451.w_33_0 c4), ((sequential_generatedRoot_451.w_35_0 c4), ((sequential_generatedRoot_451.w_37_0 c4), ((sequential_generatedRoot_451.w_51_0 c4), ((sequential_generatedRoot_451.w_52_0 c4), ((sequential_generatedRoot_451.w_120_0 c4), ((sequential_generatedRoot_451.w_121_0 c4), ((sequential_generatedRoot_451.w_125_0 c4), ((sequential_generatedRoot_451.w_97_4 c4), ((sequential_generatedRoot_451.w_68_0 c4), ((sequential_generatedRoot_451.w_97_5 c4), ()))))))))))))))))))))))))), w⟩ : scope_1397.Ctx backend hashModel params n 0) j =
        reducePoly modulus_0 8 ((sel 1 : ErrorPoly 8) * unitPair tp j) • G)
    {k : Fin 2} (hk : sel k = 1) (hother : ∀ i : Fin 2, i ≠ k → sel i = 0) :
    Rel sm ![![sequential_generatedRoot_451.w_160_0 c4, sequential_generatedRoot_451.w_160_1 c4],
        ![sequential_generatedRoot_451.w_160_2 c4, sequential_generatedRoot_451.w_160_3 c4]]
      (fun j ↦ reducePoly modulus_0 8 ((Xe (slotExp e (familyAtInt (generatedRoot.w_245_0 ctx)
        (generatedRoot.w_247_0 ctx + 2 * ((n + 1 : Nat) : Int) + ((k : Nat) : Int)))) * Xe a) * unitPair tp j) • G)
      ![sequential_generatedRoot_451.w_160_4 c4, sequential_generatedRoot_451.w_160_5 c4]
      (2 * ((25 + 25) * 8 * (((25 + 25) * 8 * B * (L.base / 2) + 1 * Bs)) * (L.base / 2) + 8 * 1 * 0)) := by
  obtain ⟨hpub, hpay⟩ := prf2L_slot0 ctx hbody S hle hlp hmem hn c4 cur4 hc4 hb4
  refine bucket_sum_sequential_generatedRoot_451_160 c4 hb4 hL hexact hm hG
    (α := fun m ↦ Xe (slotExp e (familyAtInt (generatedRoot.w_245_0 ctx)
      (generatedRoot.w_247_0 ctx + 2 * ((n + 1 : Nat) : Int) + ((m : Nat) : Int))))) (K := 1) sel
    (fun _ ↦ smulGain_root_pow (n := 8) (by norm_num) _)
    (fun _ ↦ by rw [← pow_add]; exact polyNorm_Xe (n := 8) (by norm_num) _)
    hpub hacc hpay (eB := fun _ ↦ 0)
    (fun j ↦ by rw [reduceMatrix_zero', add_zero]; exact hrhs0 j) (fun _ ↦ coeffBound_zero')
    (fun i hi cur w o hb ↦ ?_) hk hother
  obtain rfl : i = 0 := by omega
  obtain ⟨h1, h3⟩ := prf2L_slot_loop ctx hbody S hle hlp hmem hn c4 cur4 hc4 cur w hb
  exact ⟨h1, hacc, h3, fun _ ↦ 0, fun _ ↦ coeffBound_zero',
    fun j ↦ by rw [reduceMatrix_zero', add_zero]; exact hrhs1 cur w hb j⟩

end Stage_evaluate
