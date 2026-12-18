import LHHashLabelEncoding
import LHHashStateRun

/-! Generated actual encrypted label-hash run with its bounded monomial target. -/
set_option autoImplicit false
set_option maxHeartbeats 4000000
set_option maxRecDepth 200000
namespace Stage_evaluate
open Mxx.Primitives MxxRuntime MxxExponentLut LHProof
/-- The actual raw label ciphertext encodes the same bounded monomial as publication. -/
theorem hash_label_run_with_raw {model : HashModel} {external : GeneratedClaim.ExternalInputs}
    {execution : GeneratedClaim.Execution}
    (octx : Stage_obfuscate.generatedRoot.Ctx Backend.backend model GeneratedClaim.stage_0_params)
    (hin : octx.inputs = obfInputs external execution)
    (hob : Stage_obfuscate.generatedRoot.body Backend.backend model GeneratedClaim.stage_0_params
      octx.inputs execution.«stage_0» octx.witness)
    (witness : generatedRoot.Witness)
    (hbroot : generatedRoot.body Backend.backend model GeneratedClaim.stage_1_params
      (evalInputs external execution) execution.«stage_1» witness)
    (cS : sequential_generatedRoot_79.Ctx Backend.backend model GeneratedClaim.stage_1_params 0)
    (hctx : cS.inputs = refreshStepInputs (evalCtx (model := model) external execution witness))
    {out : sequential_generatedRoot_79.OutputType}
    (hbS : sequential_generatedRoot_79.body Backend.backend model GeneratedClaim.stage_1_params
      0 cS.inputs out cS.witness)
    {G : ExactMatrix modulus_0 8 1 25} {sm tp : ErrorPoly 8}
    (hs : Stage_obfuscate.generatedRoot.w_37_0 octx 0 0 = reducePoly modulus_0 8 sm)
    {L : RegularLayout modulus_0} (hL : Backend.backend.regularLayout modulus_0 8 = some L)
    (hexact : L.droppedModuli = 0) (hm : 1 * L.digitCount = 25)
    (hG : gadgetMatrixRuns Backend.backend 4096 25 G)
    {z : Nat} {payload : Fin 1 → ErrorPoly 8}
    {anchor : Fin 2 → ExactMatrix modulus_0 8 1 54}
    (S : refreshInput cS G sm tp z 1 payload anchor) :
    ∃ e : Nat, e < 16 ∧ Rel sm ![![sequential_generatedRoot_79.w_706_0 cS 0, sequential_generatedRoot_79.w_706_1 cS 0], ![sequential_generatedRoot_79.w_706_2 cS 0, sequential_generatedRoot_79.w_706_3 cS 0]]
      (fun j ↦ reducePoly modulus_0 8 ((256 * Xe e) * unitPair sm j) • G)
      ![sequential_generatedRoot_79.w_706_4 cS 0, sequential_generatedRoot_79.w_706_5 cS 0] (331760 * ((25+25)*8*(4*((25+25)*8*(L.base/2)) + 4)*(L.base/2)) + 20736) ∧
      sequential_generatedRoot_79.w_706_6 cS 0 = (fun _ _ ↦ reducePoly modulus_0 8 (256 * Xe e)) ∧
      sequential_generatedRoot_79.w_787_0 cS 0 = (fun _ _ ↦ reducePoly modulus_0 8 (Xe e)) := by
  classical
  choose μ hsign hstate hclear using fun i ↦ hash_state_run octx hin hob witness hbroot
    cS hctx hbS hs hL hexact hm hG S i
  obtain ⟨c, hinHash, hbc⟩ := hash_context706 cS hbS
  have hcs : ∀ i, Rel sm
      ![![parallel_sequential_generatedRoot_79_706.w_46_0 c i, parallel_sequential_generatedRoot_79_706.w_95_0 c i],
        ![parallel_sequential_generatedRoot_79_706.w_107_0 c i, parallel_sequential_generatedRoot_79_706.w_109_0 c i]]
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      ![parallel_sequential_generatedRoot_79_706.w_111_0 c i, parallel_sequential_generatedRoot_79_706.w_113_0 c i]
      (4*((25+25)*8*(L.base/2)) + 4) := by
    intro i
    simpa only [parallel_sequential_generatedRoot_79_706.w_46_0, parallel_sequential_generatedRoot_79_706.w_95_0, parallel_sequential_generatedRoot_79_706.w_107_0, parallel_sequential_generatedRoot_79_706.w_109_0, parallel_sequential_generatedRoot_79_706.w_111_0, parallel_sequential_generatedRoot_79_706.w_113_0, hinHash,
      hashInputs706] using hstate i
  have hcp : ∀ i, parallel_sequential_generatedRoot_79_706.w_4991_0 c i =
      fun _ _ ↦ reducePoly modulus_0 8 (2 * μ i) := by
    intro i
    simpa only [parallel_sequential_generatedRoot_79_706.w_4991_0, hinHash, hashInputs706] using hclear i
  have hpub : Rel sm (rootKey model (parallel_sequential_generatedRoot_79_706.w_12_0 c) tagLabel
      [.bytes wMember, .integer 1] 0)
      (fun j ↦ reducePoly modulus_0 8 (unitPair sm j) • G)
      ![parallel_sequential_generatedRoot_79_706.w_4933_0 c, parallel_sequential_generatedRoot_79_706.w_5919_0 c] 1 := by
    simp only [parallel_sequential_generatedRoot_79_706.w_12_0, parallel_sequential_generatedRoot_79_706.w_4933_0, parallel_sequential_generatedRoot_79_706.w_5919_0, hinHash, hashInputs706]
    have hseed : sequential_generatedRoot_79.w_519_0 cS = sequential_generatedRoot_79.w_345_0 cS := by
      simp only [sequential_generatedRoot_79.w_519_0, sequential_generatedRoot_79.w_345_0, hctx, refreshStepInputs]
    have h0 := hash_family_at (sequential_generatedRoot_79.facts cS hbS).c37.h704_0 0 rfl
    have h1 := hash_family_at (sequential_generatedRoot_79.facts cS hbS).c37.h705_0 0 rfl
    rw [hseed, h0, h1]
    exact S.pub
  obtain ⟨ρ, Hρ, Pρ⟩ := hash_label_encoding c hbc μ hcs hcp hsign hL hexact hm hG hpub
  have ho := (parallel_sequential_generatedRoot_79_706.facts c hbc).c414.hout
  have ho0 : sequential_generatedRoot_79.w_706_0 cS 0 = parallel_sequential_generatedRoot_79_706.w_4868_0 c := by
    exact congrArg (fun v ↦ v.1) ho
  have ho1 : sequential_generatedRoot_79.w_706_1 cS 0 = parallel_sequential_generatedRoot_79_706.w_4885_0 c := by
    exact congrArg (fun v ↦ v.2.1) ho
  have ho2 : sequential_generatedRoot_79.w_706_2 cS 0 = parallel_sequential_generatedRoot_79_706.w_4902_0 c := by
    exact congrArg (fun v ↦ v.2.2.1) ho
  have ho3 : sequential_generatedRoot_79.w_706_3 cS 0 = parallel_sequential_generatedRoot_79_706.w_4919_0 c := by
    exact congrArg (fun v ↦ v.2.2.2.1) ho
  have ho4 : sequential_generatedRoot_79.w_706_4 cS 0 = parallel_sequential_generatedRoot_79_706.w_5916_0 c := by
    exact congrArg (fun v ↦ v.2.2.2.2.1) ho
  have ho5 : sequential_generatedRoot_79.w_706_5 cS 0 = parallel_sequential_generatedRoot_79_706.w_6515_0 c := by
    exact congrArg (fun v ↦ v.2.2.2.2.2.1) ho
  have ho6 : sequential_generatedRoot_79.w_706_6 cS 0 = parallel_sequential_generatedRoot_79_706.w_6812_0 c := by
    exact congrArg (fun v ↦ v.2.2.2.2.2.2.1) ho
  obtain ⟨e, he, hraw⟩ := hash_clear_raw
    (evalCtx (model := model) external execution witness) hbroot cS hctx hbS
  have hpoly : reducePoly modulus_0 8 ρ = reducePoly modulus_0 8 (256 * Xe e) := by
    have hh := congrArg (fun m ↦ m 0 0) ((ho6.trans Pρ).symm.trans hraw)
    simpa only [map_mul, map_ofNat, reducePoly_Xe] using hh
  refine ⟨e, he, ?_, ?_, ?_⟩
  · rw [ho0, ho1, ho2, ho3, ho4, ho5]
    apply Hρ.target_eq
    funext j r column
    simp only [Matrix.smul_apply, smul_eq_mul, map_mul, hpoly]
  · simpa only [map_mul, map_ofNat, reducePoly_Xe] using hraw
  · exact hash_pack_publish ((sequential_generatedRoot_79.facts cS hbS).c40.h787_0 (0 : Fin 1)) e hraw

/-- The actual raw label ciphertext encodes the same bounded monomial as publication. -/
theorem hash_label_run {model : HashModel} {external : GeneratedClaim.ExternalInputs}
    {execution : GeneratedClaim.Execution}
    (octx : Stage_obfuscate.generatedRoot.Ctx Backend.backend model GeneratedClaim.stage_0_params)
    (hin : octx.inputs = obfInputs external execution)
    (hob : Stage_obfuscate.generatedRoot.body Backend.backend model GeneratedClaim.stage_0_params
      octx.inputs execution.«stage_0» octx.witness)
    (witness : generatedRoot.Witness)
    (hbroot : generatedRoot.body Backend.backend model GeneratedClaim.stage_1_params
      (evalInputs external execution) execution.«stage_1» witness)
    (cS : sequential_generatedRoot_79.Ctx Backend.backend model GeneratedClaim.stage_1_params 0)
    (hctx : cS.inputs = refreshStepInputs (evalCtx (model := model) external execution witness))
    {out : sequential_generatedRoot_79.OutputType}
    (hbS : sequential_generatedRoot_79.body Backend.backend model GeneratedClaim.stage_1_params
      0 cS.inputs out cS.witness)
    {G : ExactMatrix modulus_0 8 1 25} {sm tp : ErrorPoly 8}
    (hs : Stage_obfuscate.generatedRoot.w_37_0 octx 0 0 = reducePoly modulus_0 8 sm)
    {L : RegularLayout modulus_0} (hL : Backend.backend.regularLayout modulus_0 8 = some L)
    (hexact : L.droppedModuli = 0) (hm : 1 * L.digitCount = 25)
    (hG : gadgetMatrixRuns Backend.backend 4096 25 G)
    {z : Nat} {payload : Fin 1 → ErrorPoly 8}
    {anchor : Fin 2 → ExactMatrix modulus_0 8 1 54}
    (S : refreshInput cS G sm tp z 1 payload anchor) :
    ∃ e : Nat, e < 16 ∧ Rel sm ![![sequential_generatedRoot_79.w_706_0 cS 0, sequential_generatedRoot_79.w_706_1 cS 0], ![sequential_generatedRoot_79.w_706_2 cS 0, sequential_generatedRoot_79.w_706_3 cS 0]]
      (fun j ↦ reducePoly modulus_0 8 ((256 * Xe e) * unitPair sm j) • G)
      ![sequential_generatedRoot_79.w_706_4 cS 0, sequential_generatedRoot_79.w_706_5 cS 0] (331760 * ((25+25)*8*(4*((25+25)*8*(L.base/2)) + 4)*(L.base/2)) + 20736) ∧
      sequential_generatedRoot_79.w_787_0 cS 0 = fun _ _ ↦ reducePoly modulus_0 8 (Xe e) := by
  obtain ⟨e, he, H, _, hp⟩ := hash_label_run_with_raw octx hin hob witness hbroot
    cS hctx hbS hs hL hexact hm hG S
  exact ⟨e, he, H, hp⟩
end Stage_evaluate
