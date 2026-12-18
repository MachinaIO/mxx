import LHHashLabelProducts_0
import LHHashLabelProducts_1
import LHHashLabelProducts_2
import LHHashLabelProducts_3
import LHHashLabelLinear_0

/-! Generated actual encrypted label block assembly. -/
set_option autoImplicit false
set_option maxHeartbeats 4000000
set_option maxRecDepth 200000
namespace Stage_evaluate
open Mxx.Primitives MxxRuntime MxxExponentLut LHProof
/-- Actual label block 0, including its chi sum and packing operation. -/
theorem hash_label_block_0 {backend : BackendContext} {model : HashModel} {params : Params}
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
    (hinput : Rel sm (scaled_site_parallel_sequential_generatedRoot_79_706_4995.sourceKey c)
      (fun j ↦ reducePoly modulus_0 8 (ν * unitPair sm j) • G) (scaled_site_parallel_sequential_generatedRoot_79_706_4995.cs c) I)
    (hpinput : parallel_sequential_generatedRoot_79_706.w_6580_0 c = fun _ _ ↦ reducePoly modulus_0 8 ν)
    (hbase1 : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_41_0 c, parallel_sequential_generatedRoot_79_706.w_1267_0 c], ![parallel_sequential_generatedRoot_79_706.w_1294_0 c, parallel_sequential_generatedRoot_79_706.w_1320_0 c]]
      (fun j ↦ reducePoly modulus_0 8 (ν * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_4957_0 c, parallel_sequential_generatedRoot_79_706.w_5924_0 c] I)
    (pbase1 : parallel_sequential_generatedRoot_79_706.w_6556_0 c = fun _ _ ↦ reducePoly modulus_0 8 ν)
    (hbase2 : Rel sm ![![parallel_sequential_generatedRoot_79_706.w_21_0 c, parallel_sequential_generatedRoot_79_706.w_1263_0 c], ![parallel_sequential_generatedRoot_79_706.w_1290_0 c, parallel_sequential_generatedRoot_79_706.w_1316_0 c]]
      (fun j ↦ reducePoly modulus_0 8 (ν * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_4939_0 c, parallel_sequential_generatedRoot_79_706.w_5921_0 c] I)
    (pbase2 : parallel_sequential_generatedRoot_79_706.w_6536_0 c = fun _ _ ↦ reducePoly modulus_0 8 ν)
    : ∃ ρ : ErrorPoly 8, Rel sm ![![parallel_sequential_generatedRoot_79_706.w_1232_0 c, parallel_sequential_generatedRoot_79_706.w_1284_0 c], ![parallel_sequential_generatedRoot_79_706.w_1311_0 c, parallel_sequential_generatedRoot_79_706.w_1337_0 c]]
      (fun j ↦ reducePoly modulus_0 8 (ρ * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_706.w_5211_0 c, parallel_sequential_generatedRoot_79_706.w_6074_0 c]
      (176 * ((25+25)*8*B*(L.base/2)) + 12*I) ∧
      parallel_sequential_generatedRoot_79_706.w_6635_0 c = fun _ _ ↦ reducePoly modulus_0 8 ρ := by
  obtain ⟨νA, HA, PA⟩ := hash_label_product_0 c hb μ hstate hclear hμ hL hexact hm hG hinput hpinput
  obtain ⟨νB, HB, PB⟩ := hash_label_product_1 c hb μ hstate hclear hμ hL hexact hm hG HA PA
  obtain ⟨νC, HC, PC⟩ := hash_label_product_2 c hb μ hstate hclear hμ hL hexact hm hG HA PA
  obtain ⟨νD, HD, PD⟩ := hash_label_product_3 c hb μ hstate hclear hμ hL hexact hm hG HB PB
  obtain ⟨H47, P47⟩ := hash_label_linear_47 c HB PB
  obtain ⟨H48, P48⟩ := hash_label_linear_48 c HA PA H47 P47
  obtain ⟨H49, P49⟩ := hash_label_linear_49 c H48 P48 HC PC
  obtain ⟨H50, P50⟩ := hash_label_linear_50 c H49 P49 HD PD
  obtain ⟨H51, P51⟩ := hash_label_linear_51 c H50 P50
  obtain ⟨H52, P52⟩ := hash_label_linear_52 c hbase1 pbase1
  obtain ⟨H53, P53⟩ := hash_label_linear_53 c hbase2 pbase2 H52 P52
  obtain ⟨H54, P54⟩ := hash_label_linear_54 c H53 P53
  obtain ⟨H55, P55⟩ := hash_label_linear_55 c H51 P51
  obtain ⟨H56, P56⟩ := hash_label_linear_56 c H51 P51 H55 P55
  obtain ⟨H57, P57⟩ := hash_label_linear_57 c H54 P54 H56 P56
  refine ⟨_, H57.mono ?_, P57⟩
  omega
end Stage_evaluate
