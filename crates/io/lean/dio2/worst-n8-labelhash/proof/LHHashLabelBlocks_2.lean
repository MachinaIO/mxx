import LHHashLabelProducts_8
import LHHashLabelProducts_9
import LHHashLabelProducts_10
import LHHashLabelProducts_11
import LHHashLabelLinear_2

/-! Generated actual encrypted label block assembly. -/
set_option autoImplicit false
set_option maxHeartbeats 4000000
set_option maxRecDepth 200000
namespace Stage_evaluate
open Mxx.Primitives MxxRuntime MxxExponentLut LHProof
/-- Actual label block 2, including its chi sum and packing operation. -/
theorem hash_label_block_2 {backend : BackendContext} {model : HashModel} {params : Params}
    {step member : Nat} (c : parallel_sequential_generatedRoot_79_706.Ctx backend model params step member) {out : _}
    (hb : parallel_sequential_generatedRoot_79_706.body backend model params step member c.inputs out c.witness)
    {sm : ErrorPoly 8} {G : ExactMatrix modulus_0 8 1 25} {B : Nat}
    (μ : Fin 1600 → ErrorPoly 8)
    (hstate : ∀ i, Rel sm
      ![![parallel_sequential_generatedRoot_79_706.w_46_0 c i, parallel_sequential_generatedRoot_79_706.w_95_0 c i],
        ![parallel_sequential_generatedRoot_79_706.w_107_0 c i, parallel_sequential_generatedRoot_79_706.w_109_0 c i]]
      (fun j ↦ reducePoly modulus_0 8 ((2 * μ i) * unitPair sm j) • G)
      ![parallel_sequential_generatedRoot_79_706.w_111_0 c i, parallel_sequential_generatedRoot_79_706.w_113_0 c i] B)
    (hclear : ∀ i, parallel_sequential_generatedRoot_79_706.w_4991_0 c i = fun _ _ ↦ reducePoly modulus_0 8 (2 * μ i))
    (hμ : ∀ i, μ i = 1 ∨ μ i = -1)
    {L : RegularLayout modulus_0} (hL : backend.regularLayout modulus_0 8 = some L)
    (hexact : L.droppedModuli = 0) (hm : 1 * L.digitCount = 25)
    (hG : gadgetMatrixRuns backend 4096 25 G)
    {ν : ErrorPoly 8} {I : Nat}
    (hinput : Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5465.sourceKey c)
      (fun j ↦ reducePoly modulus_0 8 (ν * unitPair sm j) • G) (scaled_site_parallel_sequential_generatedRoot_79_706_5465.cs c) I)
    (hpinput : parallel_sequential_generatedRoot_79_706.w_6694_0 c = fun _ _ ↦ reducePoly modulus_0 8 ν)
    : ∃ ρ : ErrorPoly 8, Rel sm ![![parallel_sequential_generatedRoot_79_706.w_3664_0 c, parallel_sequential_generatedRoot_79_706.w_3708_0 c], ![parallel_sequential_generatedRoot_79_706.w_3727_0 c, parallel_sequential_generatedRoot_79_706.w_3745_0 c]]
      (fun j ↦ reducePoly modulus_0 8 (ρ * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5681_0 c, parallel_sequential_generatedRoot_79_706.w_6368_0 c]
      (176 * ((25+25)*8*B*(L.base/2)) + 12*I) ∧
      parallel_sequential_generatedRoot_79_706.w_6753_0 c = fun _ _ ↦ reducePoly modulus_0 8 ρ := by
  obtain ⟨νA, HA, PA⟩ := hash_label_product_8 c hb μ hstate hclear hμ hL hexact hm hG hinput hpinput
  obtain ⟨νB, HB, PB⟩ := hash_label_product_9 c hb μ hstate hclear hμ hL hexact hm hG HA PA
  obtain ⟨νC, HC, PC⟩ := hash_label_product_10 c hb μ hstate hclear hμ hL hexact hm hG HA PA
  obtain ⟨νD, HD, PD⟩ := hash_label_product_11 c hb μ hstate hclear hμ hL hexact hm hG HB PB
  obtain ⟨H157, P157⟩ := hash_label_linear_157 c HB PB
  obtain ⟨H158, P158⟩ := hash_label_linear_158 c HA PA H157 P157
  obtain ⟨H159, P159⟩ := hash_label_linear_159 c H158 P158 HC PC
  obtain ⟨H160, P160⟩ := hash_label_linear_160 c H159 P159 HD PD
  obtain ⟨H161, P161⟩ := hash_label_linear_161 c H160 P160
  obtain ⟨H162, P162⟩ := hash_label_linear_162 c hinput hpinput
  obtain ⟨H163, P163⟩ := hash_label_linear_163 c hinput hpinput H162 P162
  obtain ⟨H164, P164⟩ := hash_label_linear_164 c H163 P163
  obtain ⟨H165, P165⟩ := hash_label_linear_165 c H161 P161
  obtain ⟨H166, P166⟩ := hash_label_linear_166 c H161 P161 H165 P165
  obtain ⟨H167, P167⟩ := hash_label_linear_167 c H164 P164 H166 P166
  refine ⟨_, H167.mono ?_, P167⟩
  omega
end Stage_evaluate
