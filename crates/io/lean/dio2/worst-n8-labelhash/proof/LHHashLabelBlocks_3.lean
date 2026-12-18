import LHHashLabelProducts_12
import LHHashLabelProducts_13
import LHHashLabelProducts_14
import LHHashLabelProducts_15
import LHHashLabelLinear_3

/-! Generated actual encrypted label block assembly. -/
set_option autoImplicit false
set_option maxHeartbeats 4000000
set_option maxRecDepth 200000
namespace Stage_evaluate
open Mxx.Primitives MxxRuntime MxxExponentLut LHProof
/-- Actual label block 3, including its chi sum and packing operation. -/
theorem hash_label_block_3 {backend : BackendContext} {model : HashModel} {params : Params}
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
    (hinput : Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5700.sourceKey c)
      (fun j ↦ reducePoly modulus_0 8 (ν * unitPair sm j) • G) (scaled_site_parallel_sequential_generatedRoot_79_706_5700.cs c) I)
    (hpinput : parallel_sequential_generatedRoot_79_706.w_6753_0 c = fun _ _ ↦ reducePoly modulus_0 8 ν)
    : ∃ ρ : ErrorPoly 8, Rel sm ![![parallel_sequential_generatedRoot_79_706.w_4868_0 c, parallel_sequential_generatedRoot_79_706.w_4885_0 c], ![parallel_sequential_generatedRoot_79_706.w_4902_0 c, parallel_sequential_generatedRoot_79_706.w_4919_0 c]]
      (fun j ↦ reducePoly modulus_0 8 (ρ * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5916_0 c, parallel_sequential_generatedRoot_79_706.w_6515_0 c]
      (176 * ((25+25)*8*B*(L.base/2)) + 12*I) ∧
      parallel_sequential_generatedRoot_79_706.w_6812_0 c = fun _ _ ↦ reducePoly modulus_0 8 ρ := by
  obtain ⟨νA, HA, PA⟩ := hash_label_product_12 c hb μ hstate hclear hμ hL hexact hm hG hinput hpinput
  obtain ⟨νB, HB, PB⟩ := hash_label_product_13 c hb μ hstate hclear hμ hL hexact hm hG HA PA
  obtain ⟨νC, HC, PC⟩ := hash_label_product_14 c hb μ hstate hclear hμ hL hexact hm hG HA PA
  obtain ⟨νD, HD, PD⟩ := hash_label_product_15 c hb μ hstate hclear hμ hL hexact hm hG HB PB
  obtain ⟨H212, P212⟩ := hash_label_linear_212 c HB PB
  obtain ⟨H213, P213⟩ := hash_label_linear_213 c HA PA H212 P212
  obtain ⟨H214, P214⟩ := hash_label_linear_214 c H213 P213 HC PC
  obtain ⟨H215, P215⟩ := hash_label_linear_215 c H214 P214 HD PD
  obtain ⟨H216, P216⟩ := hash_label_linear_216 c H215 P215
  obtain ⟨H217, P217⟩ := hash_label_linear_217 c hinput hpinput
  obtain ⟨H218, P218⟩ := hash_label_linear_218 c hinput hpinput H217 P217
  obtain ⟨H219, P219⟩ := hash_label_linear_219 c H218 P218
  obtain ⟨H220, P220⟩ := hash_label_linear_220 c H216 P216
  obtain ⟨H221, P221⟩ := hash_label_linear_221 c H216 P216 H220 P220
  obtain ⟨H222, P222⟩ := hash_label_linear_222 c H219 P219 H221 P221
  refine ⟨_, H222.mono ?_, P222⟩
  omega
end Stage_evaluate
