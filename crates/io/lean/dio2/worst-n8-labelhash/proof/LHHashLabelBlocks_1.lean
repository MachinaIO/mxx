import LHHashLabelProducts_4
import LHHashLabelProducts_5
import LHHashLabelProducts_6
import LHHashLabelProducts_7
import LHHashLabelLinear_1

/-! Generated actual encrypted label block assembly. -/
set_option autoImplicit false
set_option maxHeartbeats 4000000
set_option maxRecDepth 200000
namespace Stage_evaluate
open Mxx.Primitives MxxRuntime MxxExponentLut LHProof
/-- Actual label block 1, including its chi sum and packing operation. -/
theorem hash_label_block_1 {backend : BackendContext} {model : HashModel} {params : Params}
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
    (hinput : Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_5230.sourceKey c)
      (fun j ↦ reducePoly modulus_0 8 (ν * unitPair sm j) • G) (scaled_site_parallel_sequential_generatedRoot_79_706_5230.cs c) I)
    (hpinput : parallel_sequential_generatedRoot_79_706.w_6635_0 c = fun _ _ ↦ reducePoly modulus_0 8 ν)
    : ∃ ρ : ErrorPoly 8, Rel sm ![![parallel_sequential_generatedRoot_79_706.w_2460_0 c, parallel_sequential_generatedRoot_79_706.w_2504_0 c], ![parallel_sequential_generatedRoot_79_706.w_2523_0 c, parallel_sequential_generatedRoot_79_706.w_2541_0 c]]
      (fun j ↦ reducePoly modulus_0 8 (ρ * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5446_0 c, parallel_sequential_generatedRoot_79_706.w_6221_0 c]
      (176 * ((25+25)*8*B*(L.base/2)) + 12*I) ∧
      parallel_sequential_generatedRoot_79_706.w_6694_0 c = fun _ _ ↦ reducePoly modulus_0 8 ρ := by
  obtain ⟨νA, HA, PA⟩ := hash_label_product_4 c hb μ hstate hclear hμ hL hexact hm hG hinput hpinput
  obtain ⟨νB, HB, PB⟩ := hash_label_product_5 c hb μ hstate hclear hμ hL hexact hm hG HA PA
  obtain ⟨νC, HC, PC⟩ := hash_label_product_6 c hb μ hstate hclear hμ hL hexact hm hG HA PA
  obtain ⟨νD, HD, PD⟩ := hash_label_product_7 c hb μ hstate hclear hμ hL hexact hm hG HB PB
  obtain ⟨H102, P102⟩ := hash_label_linear_102 c HB PB
  obtain ⟨H103, P103⟩ := hash_label_linear_103 c HA PA H102 P102
  obtain ⟨H104, P104⟩ := hash_label_linear_104 c H103 P103 HC PC
  obtain ⟨H105, P105⟩ := hash_label_linear_105 c H104 P104 HD PD
  obtain ⟨H106, P106⟩ := hash_label_linear_106 c H105 P105
  obtain ⟨H107, P107⟩ := hash_label_linear_107 c hinput hpinput
  obtain ⟨H108, P108⟩ := hash_label_linear_108 c hinput hpinput H107 P107
  obtain ⟨H109, P109⟩ := hash_label_linear_109 c H108 P108
  obtain ⟨H110, P110⟩ := hash_label_linear_110 c H106 P106
  obtain ⟨H111, P111⟩ := hash_label_linear_111 c H106 P106 H110 P110
  obtain ⟨H112, P112⟩ := hash_label_linear_112 c H109 P109 H111 P111
  refine ⟨_, H112.mono ?_, P112⟩
  omega
end Stage_evaluate
