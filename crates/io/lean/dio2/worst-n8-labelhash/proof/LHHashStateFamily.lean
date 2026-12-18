import LHHashStateEncoding
import LHRefreshOutput

/-! Generated uniform encrypted hash-state family. -/
set_option autoImplicit false
set_option maxHeartbeats 4000000
set_option maxRecDepth 200000
namespace Stage_evaluate
open Mxx.Primitives MxxRuntime MxxExponentLut LHProof
/-- Every actual hash-state member encodes its signed-two clear payload. -/
theorem hash_state_family {backend : BackendContext} {model : HashModel} {params : Params}
    {step : Nat} (cS : sequential_generatedRoot_79.Ctx backend model params step) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params step cS.inputs out cS.witness)
    {sm : ErrorPoly 8} {G : ExactMatrix modulus_0 8 1 25} (μ : Fin 8 → ErrorPoly 8)
    {L : RegularLayout modulus_0} (hL : backend.regularLayout modulus_0 8 = some L)
    (hexact : L.droppedModuli = 0) (hm : 1 * L.digitCount = 25)
    (hG : gadgetMatrixRuns backend 4096 25 G)
    (hμ : ∀ i, μ i = 1 ∨ μ i = -1)
    (hclear : ∀ i, sequential_generatedRoot_79.w_525_0 cS i = fun _ _ ↦ reducePoly modulus_0 8 (μ i))
    (hchain : ∀ i : Fin 8, Rel sm (rootKey model (sequential_generatedRoot_79.w_520_0 cS) tagChain
      [.bytes wMember, .integer (Int.ofNat i)] (Int.ofNat step))
      (fun j ↦ reducePoly modulus_0 8 (μ i * unitPair sm j) • G)
      ![sequential_generatedRoot_79.w_521_0 cS i, sequential_generatedRoot_79.w_523_0 cS i] 1)
    (hpub : Rel sm (rootKey model (sequential_generatedRoot_79.w_520_0 cS) tagLabel
      [.bytes wMember, .integer 1] (Int.ofNat step))
      (fun j ↦ reducePoly modulus_0 8 (unitPair sm j) • G)
      ![sequential_generatedRoot_79.w_522_0 cS, sequential_generatedRoot_79.w_524_0 cS] 1) (i : Fin 1600) :
    ∃ α : ErrorPoly 8, (α = 1 ∨ α = -1) ∧
      Rel sm ![![sequential_generatedRoot_79.w_526_0 cS i, sequential_generatedRoot_79.w_526_1 cS i], ![sequential_generatedRoot_79.w_526_2 cS i, sequential_generatedRoot_79.w_526_3 cS i]] (fun j ↦ reducePoly modulus_0 8 ((2 * α) * unitPair sm j) • G)
        ![sequential_generatedRoot_79.w_526_4 cS i, sequential_generatedRoot_79.w_526_5 cS i] (4 * ((25 + 25) * 8 * (L.base / 2)) + 4) ∧
      sequential_generatedRoot_79.w_526_6 cS i = fun _ _ ↦ reducePoly modulus_0 8 (2 * α) := by
  obtain ⟨w, hw⟩ := (sequential_generatedRoot_79.facts cS hbS).c26.h526_6 i
  let c : parallel_sequential_generatedRoot_79_526.Ctx backend model params step i := ⟨((sequential_generatedRoot_79.w_520_0 cS), ((sequential_generatedRoot_79.w_7_0 cS), ((sequential_generatedRoot_79.w_521_0 cS), ((sequential_generatedRoot_79.w_522_0 cS), ((sequential_generatedRoot_79.w_523_0 cS), ((sequential_generatedRoot_79.w_524_0 cS), ((sequential_generatedRoot_79.w_525_0 cS), ()))))))), w⟩
  have hbc : parallel_sequential_generatedRoot_79_526.body backend model params step i c.inputs _ c.witness := hw
  obtain ⟨α, hα, hrel, hpayload⟩ := hash_state_encoding c hbc μ hL hexact hm hG
    hμ hclear hchain hpub
  have ho := (parallel_sequential_generatedRoot_79_526.facts c hbc).c20.hout
  have hout : (sequential_generatedRoot_79.w_526_0 cS i, (sequential_generatedRoot_79.w_526_1 cS i, (sequential_generatedRoot_79.w_526_2 cS i, (sequential_generatedRoot_79.w_526_3 cS i, (sequential_generatedRoot_79.w_526_4 cS i, (sequential_generatedRoot_79.w_526_5 cS i, (sequential_generatedRoot_79.w_526_6 cS i, ()))))))) =
      (parallel_sequential_generatedRoot_79_526.w_267_0 c, (parallel_sequential_generatedRoot_79_526.w_279_0 c, (parallel_sequential_generatedRoot_79_526.w_291_0 c, (parallel_sequential_generatedRoot_79_526.w_303_0 c, (parallel_sequential_generatedRoot_79_526.w_413_0 c, (parallel_sequential_generatedRoot_79_526.w_439_0 c, (parallel_sequential_generatedRoot_79_526.w_478_0 c, ()))))))) := by
    exact ho
  refine ⟨α, hα, ?_, ?_⟩
  · have h0 := congrArg (fun v ↦ v.1) hout
    have h1 := congrArg (fun v ↦ v.2.1) hout
    have h2 := congrArg (fun v ↦ v.2.2.1) hout
    have h3 := congrArg (fun v ↦ v.2.2.2.1) hout
    have h4 := congrArg (fun v ↦ v.2.2.2.2.1) hout
    have h5 := congrArg (fun v ↦ v.2.2.2.2.2.1) hout
    dsimp only at h0 h1 h2 h3 h4 h5
    rw [h0, h1, h2, h3, h4, h5]
    exact hrel
  · have h6 := congrArg (fun v ↦ v.2.2.2.2.2.2.1) hout
    dsimp only at h6
    rw [h6]
    exact hpayload
end Stage_evaluate
