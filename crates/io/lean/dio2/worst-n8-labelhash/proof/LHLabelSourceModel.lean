import LHHashSource
import LHInitialSampler
import LHCombRows

/-! Generated shared normalized label source before entering decoder loops. -/
set_option autoImplicit false
set_option maxHeartbeats 4000000
namespace Stage_evaluate
open Mxx.Primitives MxxRuntime MxxExponentLut LHProof Mxx.ExponentLut.Refresh
/-- Actual parent labelSourceRight key entries. -/
noncomputable def labelSourceRight {backend : BackendContext} {model : HashModel} {params : Params}
    (cS : sequential_generatedRoot_79.Ctx backend model params 0) : Fin 2 → Fin 2 → ExactMatrix modulus_0 8 1 25 :=
  ![![sequential_generatedRoot_79.w_301_1 cS,
      rootKey model (sequential_generatedRoot_79.w_345_0 cS) tagLabel
        [.bytes wMember, .integer 1] 0 0 1],
    ![sequential_generatedRoot_79.w_301_3 cS,
      rootKey model (sequential_generatedRoot_79.w_345_0 cS) tagLabel
        [.bytes wMember, .integer 1] 0 1 1]]

/-- Actual parent labelSourceRaw key entries. -/
noncomputable def labelSourceRaw {backend : BackendContext} {model : HashModel} {params : Params}
    (cS : sequential_generatedRoot_79.Ctx backend model params 0) : Fin 2 → Fin 2 → ExactMatrix modulus_0 8 1 25 :=
  ![![sequential_generatedRoot_79.w_706_0 cS 0, sequential_generatedRoot_79.w_706_1 cS 0], ![sequential_generatedRoot_79.w_706_2 cS 0, sequential_generatedRoot_79.w_706_3 cS 0]]

/-- Shared actual-parent normalized source keys. -/
noncomputable def labelSourceKey {backend : BackendContext} {model : HashModel} {params : Params}
    (cS : sequential_generatedRoot_79.Ctx backend model params 0)
    (L : RegularLayout modulus_0) (hm : 1 * L.digitCount = 25) :
    Fin 2 → Fin 2 → ExactMatrix modulus_0 8 1 25 :=
  fun k j ↦ MxxExponentLut.pairMul (labelSourceRaw cS k) (stackDigits (decOf L hm)
    ((219089036031829445592811799854487743320524387605977847215365204910691587089 : ExactPoly modulus_0 8) • labelSourceRight cS 0 j)
    ((219089036031829445592811799854487743320524387605977847215365204910691587089 : ExactPoly modulus_0 8) • labelSourceRight cS 1 j))

/-- Shared actual-parent normalized source rows. -/
noncomputable def labelSourceRows {backend : BackendContext} {model : HashModel} {params : Params}
    (cS : sequential_generatedRoot_79.Ctx backend model params 0)
    (L : RegularLayout modulus_0) (hm : 1 * L.digitCount = 25) (ν : ErrorPoly 8) :
    Fin 2 → ExactMatrix modulus_0 8 1 25 :=
  fun j ↦ MxxExponentLut.pairMul
    ![sequential_generatedRoot_79.w_706_4 cS 0, sequential_generatedRoot_79.w_706_5 cS 0]
    (stackDigits (decOf L hm)
    ((219089036031829445592811799854487743320524387605977847215365204910691587089 : ExactPoly modulus_0 8) • labelSourceRight cS 0 j)
    ((219089036031829445592811799854487743320524387605977847215365204910691587089 : ExactPoly modulus_0 8) • labelSourceRight cS 1 j)) + matrixMulScalarRight
      (![sequential_generatedRoot_79.w_301_5 cS, sequential_generatedRoot_79.w_307_0 cS] j)
      (fun _ _ ↦ reducePoly modulus_0 8 ν)

/-- The actual parent wires give one common normalized source error for every decoder call. -/
theorem label_source_model {backend : BackendContext} {model : HashModel} {params : Params}
    (cS : sequential_generatedRoot_79.Ctx backend model params 0) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model params 0 cS.inputs out cS.witness)
    {L : RegularLayout modulus_0} (hL : backend.regularLayout modulus_0 8 = some L)
    (hexact : L.droppedModuli = 0) (hm : 1 * L.digitCount = 25)
    {G : ExactMatrix modulus_0 8 1 25} (hG : gadgetMatrixRuns backend 4096 25 G)
    {sm tp newMask ν : ErrorPoly 8} {z Ba : Nat}
    {payload : Fin 1 → ErrorPoly 8} {anchor : Fin 2 → ExactMatrix modulus_0 8 1 54}
    (S : refreshInput cS G sm tp z 1 payload anchor)
    {eg : ErrorMatrix 8 1 25} (heg : CoeffBound eg initialSamplerBound)
    (hrow : sequential_generatedRoot_79.w_301_5 cS = maskPart (reducePoly modulus_0 8 sm)
      ![sequential_generatedRoot_79.w_301_1 cS, sequential_generatedRoot_79.w_301_3 cS] -
      reducePoly modulus_0 8 newMask • G + reduceMatrix modulus_0 8 1 25 eg)
    (HA : Rel sm (labelSourceRaw cS)
      (fun j ↦ reducePoly modulus_0 8 ((256*ν)*unitPair sm j) • G)
      ![sequential_generatedRoot_79.w_706_4 cS 0, sequential_generatedRoot_79.w_706_5 cS 0] Ba)
    (hν : SmulGain ν 1) :
    Rel sm (labelSourceKey cS L hm)
      (fun j ↦ reducePoly modulus_0 8 (ν * unitPair newMask j) • G)
      (labelSourceRows cS L hm ν)
      ((25+25)*8*Ba*(L.base/2)+initialSamplerBound) := by
  obtain ⟨ep, hep, hp⟩ := comb_pub_row cS hbS S
  have HS : Rel sm (labelSourceRight cS)
      (fun j ↦ reducePoly modulus_0 8 (unitPair newMask j) • G)
      ![sequential_generatedRoot_79.w_301_5 cS, sequential_generatedRoot_79.w_307_0 cS]
      initialSamplerBound := by
    refine ⟨![eg, ep], ?_, ?_⟩
    · intro j
      fin_cases j
      · exact heg
      · exact coeffBound_mono hep (by decide)
    · intro j
      fin_cases j
      · simpa [labelSourceRight, unitPair, maskPart] using hrow
      · simpa [labelSourceRight, unitPair, maskPart] using hp
  have hscale := scaled_nat_message (q := modulus_0) 256 219089036031829445592811799854487743320524387605977847215365204910691587089 31 (by decide) ν
  have H := mul_public_scaled_cols (by norm_num : 0 < 8) (by decide : 1 < modulus_0)
    L hL hexact hm hG hscale hν HA HS
    (payload := fun _ _ ↦ reducePoly modulus_0 8 ν) rfl
    (A' := labelSourceKey cS L hm) (c' := labelSourceRows cS L hm ν)
    (fun _ _ ↦ rfl) (fun _ ↦ rfl)
  apply H.target_eq
  funext j
  simp only [map_mul, smul_smul]
end Stage_evaluate
