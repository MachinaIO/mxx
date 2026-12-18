import LHHashLabelBlocks
import LHHashLabelBases

/-! Generated complete actual encrypted raw label hash. -/
set_option autoImplicit false
set_option maxHeartbeats 4000000
set_option maxRecDepth 200000
namespace Stage_evaluate
open Mxx.Primitives MxxRuntime MxxExponentLut LHProof
/-- All 220 actual label trace steps encode their final clear payload. -/
theorem hash_label_encoding {backend : BackendContext} {model : HashModel} {params : Params}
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
    (hpub : Rel sm (rootKey model (parallel_sequential_generatedRoot_79_706.w_12_0 c) tagLabel
      [.bytes wMember, .integer 1] (Int.ofNat step))
      (fun j ↦ reducePoly modulus_0 8 (unitPair sm j) • G)
      ![parallel_sequential_generatedRoot_79_706.w_4933_0 c, parallel_sequential_generatedRoot_79_706.w_5919_0 c] 1) :
    ∃ ρ : ErrorPoly 8, Rel sm ![![parallel_sequential_generatedRoot_79_706.w_4868_0 c, parallel_sequential_generatedRoot_79_706.w_4885_0 c], ![parallel_sequential_generatedRoot_79_706.w_4902_0 c, parallel_sequential_generatedRoot_79_706.w_4919_0 c]]
      (fun j ↦ reducePoly modulus_0 8 (ρ * unitPair sm j) • G)
      ![parallel_sequential_generatedRoot_79_706.w_5916_0 c, parallel_sequential_generatedRoot_79_706.w_6515_0 c]
      (331760 * ((25+25)*8*B*(L.base/2)) + 20736) ∧
      parallel_sequential_generatedRoot_79_706.w_6812_0 c = fun _ _ ↦ reducePoly modulus_0 8 ρ := by
  obtain ⟨H0, P0⟩ := hash_label_base_0 c hb hpub
  obtain ⟨HB1, PB1⟩ := hash_label_base_1 c hb hpub
  obtain ⟨HB2, PB2⟩ := hash_label_base_2 c hb hpub
  obtain ⟨ν1, H1, P1⟩ := hash_label_block_0 c hb μ hstate hclear hμ hL hexact hm hG
    H0 P0 HB1 PB1 HB2 PB2
  obtain ⟨ν2, H2, P2⟩ := hash_label_block_1 c hb μ hstate hclear hμ hL hexact hm hG H1 P1
  obtain ⟨ν3, H3, P3⟩ := hash_label_block_2 c hb μ hstate hclear hμ hL hexact hm hG H2 P2
  obtain ⟨ν4, H4, P4⟩ := hash_label_block_3 c hb μ hstate hclear hμ hL hexact hm hG H3 P3
  refine ⟨ν4, H4.mono ?_, P4⟩
  omega
end Stage_evaluate
