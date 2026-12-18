import LHPrfLast
import LHObfPrf
import LHLut1Bridge
import LHRequirement

/-!
# The PRF selector ciphertexts in a run

The evaluation samples the top rows of a PRF selector ciphertext from the RHS hash key
(`external.input_2`) and reads the bottom rows from the published stage families at
`16 x + s`; in a run these are the obfuscation's chunk-`x` ciphertexts of slot `s`, so
`t top + bot = sel (t, 1) G` with `sel` the obfuscator's selector table entry `16 x + s`
(`input_10` for stage one, `input_11` for stage two).
-/

set_option maxHeartbeats 4000000
set_option autoImplicit false

namespace LHProof

open Mxx.Primitives MxxRuntime MxxExponentLut

section Run

variable {model : HashModel} {external : GeneratedClaim.ExternalInputs}
    {execution : GeneratedClaim.Execution}
    (octx : Stage_obfuscate.generatedRoot.Ctx Backend.backend model GeneratedClaim.stage_0_params)
    (hin : octx.inputs = obfInputs external execution)
    (hob : Stage_obfuscate.generatedRoot.body Backend.backend model GeneratedClaim.stage_0_params
      octx.inputs execution.«stage_0» octx.witness)
    (x : Fin 2)
    (c : Stage_obfuscate.parallel_generatedRoot_58.Ctx Backend.backend model
      GeneratedClaim.stage_0_params x)
    (hc : Stage_obfuscate.parallel_generatedRoot_58.body Backend.backend model
      GeneratedClaim.stage_0_params x c.inputs
        (Stage_obfuscate.generatedRoot.w_58_0 octx x, Stage_obfuscate.generatedRoot.w_58_1 octx x,
          Stage_obfuscate.generatedRoot.w_58_2 octx x, Stage_obfuscate.generatedRoot.w_58_3 octx x,
          Stage_obfuscate.generatedRoot.w_58_4 octx x, Stage_obfuscate.generatedRoot.w_58_5 octx x,
          Stage_obfuscate.generatedRoot.w_58_6 octx x, Stage_obfuscate.generatedRoot.w_58_7 octx x,
          Stage_obfuscate.generatedRoot.w_58_8 octx x, Stage_obfuscate.generatedRoot.w_58_9 octx x,
          Stage_obfuscate.generatedRoot.w_58_10 octx x, Stage_obfuscate.generatedRoot.w_58_11 octx x,
          Stage_obfuscate.generatedRoot.w_58_12 octx x, Stage_obfuscate.generatedRoot.w_58_13 octx x,
          Stage_obfuscate.generatedRoot.w_58_14 octx x, ())
        c.witness)
    (hcin : c.inputs = (Stage_obfuscate.generatedRoot.w_51_0 octx, Stage_obfuscate.generatedRoot.w_38_0 octx,
        Stage_obfuscate.generatedRoot.w_52_0 octx, Stage_obfuscate.generatedRoot.w_53_0 octx,
        Stage_obfuscate.generatedRoot.w_54_0 octx, Stage_obfuscate.generatedRoot.w_55_0 octx,
        Stage_obfuscate.generatedRoot.w_0_0 octx, Stage_obfuscate.generatedRoot.w_0_1 octx,
        Stage_obfuscate.generatedRoot.w_1_0 octx, Stage_obfuscate.generatedRoot.w_56_0 octx,
        Stage_obfuscate.generatedRoot.w_57_0 octx, ()))
    {tp : ErrorPoly 8}
    (htp : Stage_obfuscate.generatedRoot.w_38_0 octx =
      fun _ _ ↦ reducePoly Stage_obfuscate.modulus_0 8 tp)
    {G : ExactMatrix Stage_evaluate.modulus_0 8 1 25} (hG : gadgetMatrixRuns Backend.backend 4096 25 G)

include hin hob hc hcin htp hG

/-- A packed stage family read at `16 x + s` is the chunk's slot `s`. -/
theorem pack16 {f : Fin 2 → Fin 16 → ExactMatrix Stage_obfuscate.modulus_0 8 1 25}
    {o : Fin (2 * 16) → ExactMatrix Stage_obfuscate.modulus_0 8 1 25}
    (hpk : ∀ m : Fin (2 * 16), ∃ (w4 : Fin 16 → ExactMatrix Stage_obfuscate.modulus_0 8 1 25)
      (w6 : ExactMatrix Stage_obfuscate.modulus_0 8 1 25), ((16 : Nat) : Int) ≠ 0 ∧
      0 ≤ ((m : Nat) : Int) / ((16 : Nat) : Int) ∧ ((m : Nat) : Int) / ((16 : Nat) : Int) < 2 ∧
      familyGetDynamic f (((m : Nat) : Int) / ((16 : Nat) : Int)) w4 ∧ ((16 : Nat) : Int) ≠ 0 ∧
      0 ≤ ((m : Nat) : Int) % ((16 : Nat) : Int) ∧ ((m : Nat) : Int) % ((16 : Nat) : Int) < ((16 : Nat) : Int) ∧
      familyGetDynamic w4 (((m : Nat) : Int) % ((16 : Nat) : Int)) w6 ∧ o m = w6) (s : Fin 16) :
    familyAtInt o (16 * ((x : Nat) : Int) + ((s : Nat) : Int)) = f x s := by
  have h0 : (0 : Int) ≤ ((s : Nat) : Int) := by omega
  have h1 : ((s : Nat) : Int) < ((16 : Nat) : Int) := by have := s.isLt; omega
  have e : 16 * ((x : Nat) : Int) + ((s : Nat) : Int) = Int.ofNat x * 16 + ((s : Nat) : Int) := by
    simp only [Int.ofNat_eq_coe]
    ring
  rw [e, pack_member' (S := 16) (s := 16) rfl hpk x h0 h1, familyAtInt_coe]

theorem chunk_t : Stage_obfuscate.parallel_generatedRoot_58.w_1_0 c 0 0 =
    reducePoly Stage_obfuscate.modulus_0 8 tp := by
  have : Stage_obfuscate.parallel_generatedRoot_58.w_1_0 c = Stage_obfuscate.generatedRoot.w_38_0 octx := by
    show c.inputs.2.1 = _
    rw [hcin]
  rw [this, htp]

theorem rhs_target (sel : Int) (j : Fin 2) :
    (((sel : Int) : ExactPoly Stage_obfuscate.modulus_0 8) *
        unitPair (reducePoly Stage_obfuscate.modulus_0 8 tp) j) • G =
      reducePoly Stage_evaluate.modulus_0 8 (((sel : Int) : ErrorPoly 8) * unitPair tp j) • G := by
  rw [map_mul, map_intCast]
  congr 2
  fin_cases j <;> simp [unitPair]

/-- **A stage-one selector ciphertext in a run** (slot `s`). -/
theorem prf_rhs1_run (s : Fin 16) {top bot : Fin 2 → ExactMatrix Stage_evaluate.modulus_0 8 1 25}
    (htop : top = ![Stage_obfuscate.prfTop Stage_obfuscate.tagRhs1 model external.input_2 (x : Nat) (s : Nat) 0,
      Stage_obfuscate.prfTop Stage_obfuscate.tagRhs1 model external.input_2 (x : Nat) (s : Nat) 1])
    (hbot : bot = ![familyAtInt (Stage_obfuscate.generatedRoot.w_80_0 octx) (16 * ((x : Nat) : Int) + ((s : Nat) : Int)),
      familyAtInt (Stage_obfuscate.generatedRoot.w_82_0 octx) (16 * ((x : Nat) : Int) + ((s : Nat) : Int))]) :
    ∀ j, reducePoly Stage_evaluate.modulus_0 8 tp • top j + bot j =
      reducePoly Stage_evaluate.modulus_0 8
        (((familyAtInt external.input_10 (16 * ((x : Nat) : Int) + ((s : Nat) : Int)) : Int) : ErrorPoly 8) *
          unitPair tp j) • G := by
  have OF := Stage_obfuscate.generatedRoot.facts octx hob
  have hco := (Stage_obfuscate.parallel_generatedRoot_58.facts c hc).c9.hout
  simp only [Stage_obfuscate.parallel_generatedRoot_58.outs, Prod.mk.injEq] at hco
  obtain ⟨G', hG', hrel⟩ := Stage_obfuscate.prf_chunk1 c hc s
  rw [MxxExponentLut.gadgetMatrixRuns_unique hG' hG, chunk_t octx hin hob x c hc hcin htp hG] at hrel
  have e0 : Stage_obfuscate.parallel_generatedRoot_58.w_0_0 c = external.input_2 := by
    show c.inputs.1 = _
    rw [hcin]
    show octx.inputs.2.2.2.2.1 = _
    rw [hin]
  have e12 : Stage_obfuscate.parallel_generatedRoot_58.w_12_0 c = external.input_10 := by
    show c.inputs.2.2.2.2.1 = _
    rw [hcin]
    show octx.inputs.2.2.2.2.2.2.2.1 = _
    rw [hin]
  rw [e0, e12] at hrel
  have b0 : familyAtInt (Stage_obfuscate.generatedRoot.w_80_0 octx) (16 * ((x : Nat) : Int) + ((s : Nat) : Int)) =
      Stage_obfuscate.parallel_generatedRoot_58.w_16_2 c s := by
    rw [pack16 octx hin hob x c hc hcin htp hG (fun m ↦ OF.c2.h80_0 m) s]
    exact congrFun hco.2.2.2.2.2.2.2.2.2.2.1 s
  have b1 : familyAtInt (Stage_obfuscate.generatedRoot.w_82_0 octx) (16 * ((x : Nat) : Int) + ((s : Nat) : Int)) =
      Stage_obfuscate.parallel_generatedRoot_58.w_16_3 c s := by
    rw [pack16 octx hin hob x c hc hcin htp hG (fun m ↦ OF.c2.h82_0 m) s]
    exact congrFun hco.2.2.2.2.2.2.2.2.2.2.2.1 s
  intro j
  rw [htop, hbot, b0, b1, ← rhs_target octx hin hob x c hc hcin htp hG]
  have h := hrel j
  push_cast at h ⊢
  exact h

/-- **A stage-two selector ciphertext in a run** (slot `s`). -/
theorem prf_rhs2_run (s : Fin 16) {top bot : Fin 2 → ExactMatrix Stage_evaluate.modulus_0 8 1 25}
    (htop : top = ![Stage_obfuscate.prfTop Stage_obfuscate.tagRhs2 model external.input_2 (x : Nat) (s : Nat) 0,
      Stage_obfuscate.prfTop Stage_obfuscate.tagRhs2 model external.input_2 (x : Nat) (s : Nat) 1])
    (hbot : bot = ![familyAtInt (Stage_obfuscate.generatedRoot.w_84_0 octx) (16 * ((x : Nat) : Int) + ((s : Nat) : Int)),
      familyAtInt (Stage_obfuscate.generatedRoot.w_86_0 octx) (16 * ((x : Nat) : Int) + ((s : Nat) : Int))]) :
    ∀ j, reducePoly Stage_evaluate.modulus_0 8 tp • top j + bot j =
      reducePoly Stage_evaluate.modulus_0 8
        (((familyAtInt external.input_11 (16 * ((x : Nat) : Int) + ((s : Nat) : Int)) : Int) : ErrorPoly 8) *
          unitPair tp j) • G := by
  have OF := Stage_obfuscate.generatedRoot.facts octx hob
  have hco := (Stage_obfuscate.parallel_generatedRoot_58.facts c hc).c9.hout
  simp only [Stage_obfuscate.parallel_generatedRoot_58.outs, Prod.mk.injEq] at hco
  obtain ⟨G', hG', hrel⟩ := Stage_obfuscate.prf_chunk2 c hc s
  rw [MxxExponentLut.gadgetMatrixRuns_unique hG' hG, chunk_t octx hin hob x c hc hcin htp hG] at hrel
  have e0 : Stage_obfuscate.parallel_generatedRoot_58.w_0_0 c = external.input_2 := by
    show c.inputs.1 = _
    rw [hcin]
    show octx.inputs.2.2.2.2.1 = _
    rw [hin]
  have e17 : Stage_obfuscate.parallel_generatedRoot_58.w_17_0 c = external.input_11 := by
    show c.inputs.2.2.2.2.2.1 = _
    rw [hcin]
    show octx.inputs.2.2.2.2.2.2.2.2.1 = _
    rw [hin]
  rw [e0, e17] at hrel
  have b0 : familyAtInt (Stage_obfuscate.generatedRoot.w_84_0 octx) (16 * ((x : Nat) : Int) + ((s : Nat) : Int)) =
      Stage_obfuscate.parallel_generatedRoot_58.w_20_2 c s := by
    rw [pack16 octx hin hob x c hc hcin htp hG (fun m ↦ OF.c2.h84_0 m) s]
    exact congrFun hco.2.2.2.2.2.2.2.2.2.2.2.2.1 s
  have b1 : familyAtInt (Stage_obfuscate.generatedRoot.w_86_0 octx) (16 * ((x : Nat) : Int) + ((s : Nat) : Int)) =
      Stage_obfuscate.parallel_generatedRoot_58.w_20_3 c s := by
    rw [pack16 octx hin hob x c hc hcin htp hG (fun m ↦ OF.c2.h86_0 m) s]
    exact congrFun hco.2.2.2.2.2.2.2.2.2.2.2.2.2.1 s
  intro j
  rw [htop, hbot, b0, b1, ← rhs_target octx hin hob x c hc hcin htp hG]
  have h := hrel j
  push_cast at h ⊢
  exact h

end Run

/-- The evaluation's top and bottom rows of the stage-one selector of member `0`, slot `0`. -/
theorem rhs320_rows {model : HashModel} {external : GeneratedClaim.ExternalInputs}
    {execution : GeneratedClaim.Execution}
    (octx : Stage_obfuscate.generatedRoot.Ctx Backend.backend model GeneratedClaim.stage_0_params)
    (hob : Stage_obfuscate.generatedRoot.body Backend.backend model GeneratedClaim.stage_0_params
      octx.inputs execution.«stage_0» octx.witness)
    (witness : Stage_evaluate.generatedRoot.Witness)
    (hbody : Stage_evaluate.generatedRoot.body Backend.backend model GeneratedClaim.stage_1_params
      (evalInputs external execution) execution.«stage_1» witness)
    (x : Fin 2)
    (hx : Stage_evaluate.generatedRoot.w_82_0 (evalCtx (model := model) external execution witness) = ((x.val : Nat) : Int)) :
    Stage_evaluate.site_generatedRoot_320.top (evalCtx (model := model) external execution witness) =
      ![Stage_obfuscate.prfTop Stage_obfuscate.tagRhs1 model external.input_2 (x : Nat) ((0 : Fin 16) : Nat) 0,
        Stage_obfuscate.prfTop Stage_obfuscate.tagRhs1 model external.input_2 (x : Nat) ((0 : Fin 16) : Nat) 1] ∧
    Stage_evaluate.site_generatedRoot_320.bot (evalCtx (model := model) external execution witness) =
      ![familyAtInt (Stage_obfuscate.generatedRoot.w_80_0 octx) (16 * ((x : Nat) : Int) + (((0 : Fin 16) : Nat) : Int)),
        familyAtInt (Stage_obfuscate.generatedRoot.w_82_0 octx) (16 * ((x : Nat) : Int) + (((0 : Fin 16) : Nat) : Int))] := by
  have hout := (Stage_obfuscate.generatedRoot.facts octx hob).c5.hout
  have EF := Stage_evaluate.generatedRoot.facts (evalCtx (model := model) external execution witness) hbody
  have e279 : Stage_evaluate.generatedRoot.w_279_0 (evalCtx (model := model) external execution witness) = Stage_obfuscate.generatedRoot.w_80_0 octx := by
    simp only [Stage_evaluate.generatedRoot.w_279_0, evalInputs, hout, Stage_obfuscate.generatedRoot.outs]
  have e285 : Stage_evaluate.generatedRoot.w_285_0 (evalCtx (model := model) external execution witness) = Stage_obfuscate.generatedRoot.w_82_0 octx := by
    simp only [Stage_evaluate.generatedRoot.w_285_0, evalInputs, hout, Stage_obfuscate.generatedRoot.outs]
  have e283 : Stage_evaluate.generatedRoot.w_283_0 (evalCtx (model := model) external execution witness) = 16 * ((x : Nat) : Int) + (((0 : Fin 16) : Nat) : Int) := by
    show Stage_evaluate.generatedRoot.w_82_0 (evalCtx (model := model) external execution witness) * 16 + ((2 * (Int.fdiv ((0 * (Int.fdiv (8) (1)))) (8))) +
      (2 * (Int.fmod ((0 * (Int.fdiv (8) (1)))) (8)))) = _
    rw [hx]
    norm_num
    ring
  constructor
  · simp only [Stage_evaluate.site_generatedRoot_320.top]
    rw [hx]
    rfl
  · simp only [Stage_evaluate.site_generatedRoot_320.bot]
    rw [familyGetDynamic_at EF.c9.h284_0, familyGetDynamic_at EF.c9.h286_0, e279, e285, e283]

/-- The evaluation's top and bottom rows of the stage-one selector of member `0`, slot `1`. -/
theorem sequential_generatedRoot_322_85_rows {model : HashModel} {external : GeneratedClaim.ExternalInputs}
    {execution : GeneratedClaim.Execution}
    (octx : Stage_obfuscate.generatedRoot.Ctx Backend.backend model GeneratedClaim.stage_0_params)
    (hob : Stage_obfuscate.generatedRoot.body Backend.backend model GeneratedClaim.stage_0_params
      octx.inputs execution.«stage_0» octx.witness)
    (witness : Stage_evaluate.generatedRoot.Witness)
    (hbody : Stage_evaluate.generatedRoot.body Backend.backend model GeneratedClaim.stage_1_params
      (evalInputs external execution) execution.«stage_1» witness)
    (x : Fin 2)
    (hx : Stage_evaluate.generatedRoot.w_82_0 (evalCtx (model := model) external execution witness) = ((x.val : Nat) : Int)) (cur : (Mxx.Primitives.ExactMatrix Stage_evaluate.modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix Stage_evaluate.modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix Stage_evaluate.modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix Stage_evaluate.modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix Stage_evaluate.modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix Stage_evaluate.modulus_0 8 1 25) × Unit) (w : Stage_evaluate.sequential_generatedRoot_322.Witness) {o : (Mxx.Primitives.ExactMatrix Stage_evaluate.modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix Stage_evaluate.modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix Stage_evaluate.modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix Stage_evaluate.modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix Stage_evaluate.modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix Stage_evaluate.modulus_0 8 1 25) × Unit}
    (hb : Stage_evaluate.sequential_generatedRoot_322.body Backend.backend model GeneratedClaim.stage_1_params 0 (cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((Stage_evaluate.generatedRoot.w_26_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_251_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_253_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_26_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_79_4 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_116_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_79_5 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_126_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_140_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_82_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_279_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_281_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_285_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_290_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_79_13 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_302_0 (evalCtx (model := model) external execution witness)), ())))))))))))))))))))))) o w) :
    Stage_evaluate.site_sequential_generatedRoot_322_85.top (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((Stage_evaluate.generatedRoot.w_26_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_251_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_253_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_26_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_79_4 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_116_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_79_5 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_126_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_140_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_82_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_279_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_281_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_285_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_290_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_79_13 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_302_0 (evalCtx (model := model) external execution witness)), ())))))))))))))))))))))), w⟩ : Stage_evaluate.sequential_generatedRoot_322.Ctx Backend.backend model GeneratedClaim.stage_1_params 0) =
      ![Stage_obfuscate.prfTop Stage_obfuscate.tagRhs1 model external.input_2 (x : Nat) ((1 : Fin 16) : Nat) 0,
        Stage_obfuscate.prfTop Stage_obfuscate.tagRhs1 model external.input_2 (x : Nat) ((1 : Fin 16) : Nat) 1] ∧
    Stage_evaluate.site_sequential_generatedRoot_322_85.bot (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((Stage_evaluate.generatedRoot.w_26_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_251_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_253_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_26_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_79_4 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_116_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_79_5 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_126_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_140_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_82_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_279_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_281_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_285_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_290_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_79_13 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_302_0 (evalCtx (model := model) external execution witness)), ())))))))))))))))))))))), w⟩ : Stage_evaluate.sequential_generatedRoot_322.Ctx Backend.backend model GeneratedClaim.stage_1_params 0) =
      ![familyAtInt (Stage_obfuscate.generatedRoot.w_80_0 octx) (16 * ((x : Nat) : Int) + (((1 : Fin 16) : Nat) : Int)),
        familyAtInt (Stage_obfuscate.generatedRoot.w_82_0 octx) (16 * ((x : Nat) : Int) + (((1 : Fin 16) : Nat) : Int))] := by
  have hout := (Stage_obfuscate.generatedRoot.facts octx hob).c5.hout
  have LF := Stage_evaluate.sequential_generatedRoot_322.facts (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((Stage_evaluate.generatedRoot.w_26_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_251_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_253_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_26_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_79_4 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_116_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_79_5 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_126_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_140_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_82_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_279_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_281_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_285_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_290_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_79_13 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_302_0 (evalCtx (model := model) external execution witness)), ())))))))))))))))))))))), w⟩ : Stage_evaluate.sequential_generatedRoot_322.Ctx Backend.backend model GeneratedClaim.stage_1_params 0) hb
  have e0 : Stage_evaluate.generatedRoot.w_279_0 (evalCtx (model := model) external execution witness) = Stage_obfuscate.generatedRoot.w_80_0 octx := by
    simp only [Stage_evaluate.generatedRoot.w_279_0, evalInputs, hout, Stage_obfuscate.generatedRoot.outs]
  have e1 : Stage_evaluate.generatedRoot.w_285_0 (evalCtx (model := model) external execution witness) = Stage_obfuscate.generatedRoot.w_82_0 octx := by
    simp only [Stage_evaluate.generatedRoot.w_285_0, evalInputs, hout, Stage_obfuscate.generatedRoot.outs]
  have eo : Stage_evaluate.sequential_generatedRoot_322.w_39_0 (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((Stage_evaluate.generatedRoot.w_26_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_251_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_253_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_26_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_79_4 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_116_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_79_5 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_126_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_140_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_82_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_279_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_281_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_285_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_290_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_79_13 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_302_0 (evalCtx (model := model) external execution witness)), ())))))))))))))))))))))), w⟩ : Stage_evaluate.sequential_generatedRoot_322.Ctx Backend.backend model GeneratedClaim.stage_1_params 0) = 16 * ((x : Nat) : Int) + (((1 : Fin 16) : Nat) : Int) := by
    show Stage_evaluate.generatedRoot.w_82_0 (evalCtx (model := model) external execution witness) * 16 + ((1 + (Int.ofNat 0)) + (2 * (Int.fdiv ((0 * (Int.fdiv (8) (1)))) (8))) +
      (2 * (Int.fmod ((0 * (Int.fdiv (8) (1)))) (8)))) = _
    rw [hx]
    norm_num
    ring
  constructor
  · simp only [Stage_evaluate.site_sequential_generatedRoot_322_85.top]
    show ![_, _] = _
    rw [show Stage_evaluate.sequential_generatedRoot_322.w_34_0 (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((Stage_evaluate.generatedRoot.w_26_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_251_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_253_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_26_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_79_4 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_116_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_79_5 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_126_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_140_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_82_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_279_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_281_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_285_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_290_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_79_13 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_302_0 (evalCtx (model := model) external execution witness)), ())))))))))))))))))))))), w⟩ : Stage_evaluate.sequential_generatedRoot_322.Ctx Backend.backend model GeneratedClaim.stage_1_params 0) = Stage_evaluate.generatedRoot.w_82_0 (evalCtx (model := model) external execution witness) from rfl, hx]
    rfl
  · simp only [Stage_evaluate.site_sequential_generatedRoot_322_85.bot]
    rw [familyGetDynamic_at LF.c1.h40_0, familyGetDynamic_at LF.c1.h42_0, eo]
    rw [show Stage_evaluate.sequential_generatedRoot_322.w_36_0 (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((Stage_evaluate.generatedRoot.w_26_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_251_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_253_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_26_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_79_4 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_116_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_79_5 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_126_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_140_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_82_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_279_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_281_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_285_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_290_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_79_13 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_302_0 (evalCtx (model := model) external execution witness)), ())))))))))))))))))))))), w⟩ : Stage_evaluate.sequential_generatedRoot_322.Ctx Backend.backend model GeneratedClaim.stage_1_params 0) = Stage_evaluate.generatedRoot.w_279_0 (evalCtx (model := model) external execution witness) from rfl,
      show Stage_evaluate.sequential_generatedRoot_322.w_41_0 (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((Stage_evaluate.generatedRoot.w_26_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_251_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_253_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_26_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_79_4 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_116_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_79_5 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_126_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_140_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_82_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_279_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_281_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_285_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_290_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_79_13 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_302_0 (evalCtx (model := model) external execution witness)), ())))))))))))))))))))))), w⟩ : Stage_evaluate.sequential_generatedRoot_322.Ctx Backend.backend model GeneratedClaim.stage_1_params 0) = Stage_evaluate.generatedRoot.w_285_0 (evalCtx (model := model) external execution witness) from rfl, e0, e1]

/-- The evaluation's top and bottom rows of the stage-two selector of member `0`, slot `1`. -/
theorem sequential_generatedRoot_386_88_rows {model : HashModel} {external : GeneratedClaim.ExternalInputs}
    {execution : GeneratedClaim.Execution}
    (octx : Stage_obfuscate.generatedRoot.Ctx Backend.backend model GeneratedClaim.stage_0_params)
    (hob : Stage_obfuscate.generatedRoot.body Backend.backend model GeneratedClaim.stage_0_params
      octx.inputs execution.«stage_0» octx.witness)
    (witness : Stage_evaluate.generatedRoot.Witness)
    (hbody : Stage_evaluate.generatedRoot.body Backend.backend model GeneratedClaim.stage_1_params
      (evalInputs external execution) execution.«stage_1» witness)
    (x : Fin 2)
    (hx : Stage_evaluate.generatedRoot.w_82_0 (evalCtx (model := model) external execution witness) = ((x.val : Nat) : Int)) (cur : (Mxx.Primitives.ExactMatrix Stage_evaluate.modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix Stage_evaluate.modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix Stage_evaluate.modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix Stage_evaluate.modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix Stage_evaluate.modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix Stage_evaluate.modulus_0 8 1 25) × Unit) (w : Stage_evaluate.sequential_generatedRoot_386.Witness) {o : (Mxx.Primitives.ExactMatrix Stage_evaluate.modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix Stage_evaluate.modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix Stage_evaluate.modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix Stage_evaluate.modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix Stage_evaluate.modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix Stage_evaluate.modulus_0 8 1 25) × Unit}
    (hb : Stage_evaluate.sequential_generatedRoot_386.body Backend.backend model GeneratedClaim.stage_1_params 0 (cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((Stage_evaluate.generatedRoot.w_26_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_245_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_247_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_322_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_322_1 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_322_2 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_322_3 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_79_4 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_116_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_79_5 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_126_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_140_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_82_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_345_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_347_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_351_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_322_4 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_79_13 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_322_5 (evalCtx (model := model) external execution witness)), ()))))))))))))))))))))))))) o w) :
    Stage_evaluate.site_sequential_generatedRoot_386_88.top (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((Stage_evaluate.generatedRoot.w_26_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_245_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_247_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_322_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_322_1 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_322_2 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_322_3 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_79_4 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_116_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_79_5 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_126_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_140_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_82_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_345_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_347_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_351_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_322_4 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_79_13 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_322_5 (evalCtx (model := model) external execution witness)), ()))))))))))))))))))))))))), w⟩ : Stage_evaluate.sequential_generatedRoot_386.Ctx Backend.backend model GeneratedClaim.stage_1_params 0) =
      ![Stage_obfuscate.prfTop Stage_obfuscate.tagRhs2 model external.input_2 (x : Nat) ((1 : Fin 16) : Nat) 0,
        Stage_obfuscate.prfTop Stage_obfuscate.tagRhs2 model external.input_2 (x : Nat) ((1 : Fin 16) : Nat) 1] ∧
    Stage_evaluate.site_sequential_generatedRoot_386_88.bot (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((Stage_evaluate.generatedRoot.w_26_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_245_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_247_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_322_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_322_1 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_322_2 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_322_3 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_79_4 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_116_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_79_5 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_126_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_140_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_82_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_345_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_347_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_351_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_322_4 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_79_13 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_322_5 (evalCtx (model := model) external execution witness)), ()))))))))))))))))))))))))), w⟩ : Stage_evaluate.sequential_generatedRoot_386.Ctx Backend.backend model GeneratedClaim.stage_1_params 0) =
      ![familyAtInt (Stage_obfuscate.generatedRoot.w_84_0 octx) (16 * ((x : Nat) : Int) + (((1 : Fin 16) : Nat) : Int)),
        familyAtInt (Stage_obfuscate.generatedRoot.w_86_0 octx) (16 * ((x : Nat) : Int) + (((1 : Fin 16) : Nat) : Int))] := by
  have hout := (Stage_obfuscate.generatedRoot.facts octx hob).c5.hout
  have LF := Stage_evaluate.sequential_generatedRoot_386.facts (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((Stage_evaluate.generatedRoot.w_26_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_245_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_247_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_322_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_322_1 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_322_2 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_322_3 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_79_4 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_116_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_79_5 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_126_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_140_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_82_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_345_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_347_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_351_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_322_4 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_79_13 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_322_5 (evalCtx (model := model) external execution witness)), ()))))))))))))))))))))))))), w⟩ : Stage_evaluate.sequential_generatedRoot_386.Ctx Backend.backend model GeneratedClaim.stage_1_params 0) hb
  have e0 : Stage_evaluate.generatedRoot.w_345_0 (evalCtx (model := model) external execution witness) = Stage_obfuscate.generatedRoot.w_84_0 octx := by
    simp only [Stage_evaluate.generatedRoot.w_345_0, evalInputs, hout, Stage_obfuscate.generatedRoot.outs]
  have e1 : Stage_evaluate.generatedRoot.w_351_0 (evalCtx (model := model) external execution witness) = Stage_obfuscate.generatedRoot.w_86_0 octx := by
    simp only [Stage_evaluate.generatedRoot.w_351_0, evalInputs, hout, Stage_obfuscate.generatedRoot.outs]
  have eo : Stage_evaluate.sequential_generatedRoot_386.w_42_0 (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((Stage_evaluate.generatedRoot.w_26_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_245_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_247_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_322_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_322_1 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_322_2 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_322_3 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_79_4 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_116_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_79_5 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_126_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_140_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_82_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_345_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_347_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_351_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_322_4 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_79_13 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_322_5 (evalCtx (model := model) external execution witness)), ()))))))))))))))))))))))))), w⟩ : Stage_evaluate.sequential_generatedRoot_386.Ctx Backend.backend model GeneratedClaim.stage_1_params 0) = 16 * ((x : Nat) : Int) + (((1 : Fin 16) : Nat) : Int) := by
    show Stage_evaluate.generatedRoot.w_82_0 (evalCtx (model := model) external execution witness) * 16 + ((1 + (Int.ofNat 0)) + (2 * (Int.fdiv ((0 * (Int.fdiv (8) (1)))) (8))) +
      (2 * (Int.fmod ((0 * (Int.fdiv (8) (1)))) (8)))) = _
    rw [hx]
    norm_num
    ring
  constructor
  · simp only [Stage_evaluate.site_sequential_generatedRoot_386_88.top]
    show ![_, _] = _
    rw [show Stage_evaluate.sequential_generatedRoot_386.w_37_0 (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((Stage_evaluate.generatedRoot.w_26_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_245_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_247_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_322_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_322_1 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_322_2 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_322_3 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_79_4 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_116_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_79_5 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_126_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_140_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_82_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_345_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_347_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_351_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_322_4 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_79_13 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_322_5 (evalCtx (model := model) external execution witness)), ()))))))))))))))))))))))))), w⟩ : Stage_evaluate.sequential_generatedRoot_386.Ctx Backend.backend model GeneratedClaim.stage_1_params 0) = Stage_evaluate.generatedRoot.w_82_0 (evalCtx (model := model) external execution witness) from rfl, hx]
    rfl
  · simp only [Stage_evaluate.site_sequential_generatedRoot_386_88.bot]
    rw [familyGetDynamic_at LF.c1.h43_0, familyGetDynamic_at LF.c1.h45_0, eo]
    rw [show Stage_evaluate.sequential_generatedRoot_386.w_39_0 (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((Stage_evaluate.generatedRoot.w_26_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_245_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_247_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_322_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_322_1 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_322_2 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_322_3 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_79_4 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_116_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_79_5 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_126_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_140_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_82_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_345_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_347_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_351_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_322_4 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_79_13 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_322_5 (evalCtx (model := model) external execution witness)), ()))))))))))))))))))))))))), w⟩ : Stage_evaluate.sequential_generatedRoot_386.Ctx Backend.backend model GeneratedClaim.stage_1_params 0) = Stage_evaluate.generatedRoot.w_345_0 (evalCtx (model := model) external execution witness) from rfl,
      show Stage_evaluate.sequential_generatedRoot_386.w_44_0 (⟨(cur.1, (cur.2.1, (cur.2.2.1, (cur.2.2.2.1, (cur.2.2.2.2.1, (cur.2.2.2.2.2.1, ((Stage_evaluate.generatedRoot.w_26_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_245_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_247_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_322_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_322_1 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_322_2 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_322_3 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_79_4 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_116_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_79_5 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_126_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_140_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_82_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_345_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_347_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_351_0 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_322_4 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_79_13 (evalCtx (model := model) external execution witness)), ((Stage_evaluate.generatedRoot.w_322_5 (evalCtx (model := model) external execution witness)), ()))))))))))))))))))))))))), w⟩ : Stage_evaluate.sequential_generatedRoot_386.Ctx Backend.backend model GeneratedClaim.stage_1_params 0) = Stage_evaluate.generatedRoot.w_351_0 (evalCtx (model := model) external execution witness) from rfl, e0, e1]

/-- The evaluation's top and bottom rows of the stage-two selector of member `0`, slot `0`. -/
theorem rhs384_rows {model : HashModel} {external : GeneratedClaim.ExternalInputs}
    {execution : GeneratedClaim.Execution}
    (octx : Stage_obfuscate.generatedRoot.Ctx Backend.backend model GeneratedClaim.stage_0_params)
    (hob : Stage_obfuscate.generatedRoot.body Backend.backend model GeneratedClaim.stage_0_params
      octx.inputs execution.«stage_0» octx.witness)
    (witness : Stage_evaluate.generatedRoot.Witness)
    (hbody : Stage_evaluate.generatedRoot.body Backend.backend model GeneratedClaim.stage_1_params
      (evalInputs external execution) execution.«stage_1» witness)
    (x : Fin 2)
    (hx : Stage_evaluate.generatedRoot.w_82_0 (evalCtx (model := model) external execution witness) = ((x.val : Nat) : Int)) :
    Stage_evaluate.site_generatedRoot_384.top (evalCtx (model := model) external execution witness) =
      ![Stage_obfuscate.prfTop Stage_obfuscate.tagRhs2 model external.input_2 (x : Nat) ((0 : Fin 16) : Nat) 0,
        Stage_obfuscate.prfTop Stage_obfuscate.tagRhs2 model external.input_2 (x : Nat) ((0 : Fin 16) : Nat) 1] ∧
    Stage_evaluate.site_generatedRoot_384.bot (evalCtx (model := model) external execution witness) =
      ![familyAtInt (Stage_obfuscate.generatedRoot.w_84_0 octx) (16 * ((x : Nat) : Int) + (((0 : Fin 16) : Nat) : Int)),
        familyAtInt (Stage_obfuscate.generatedRoot.w_86_0 octx) (16 * ((x : Nat) : Int) + (((0 : Fin 16) : Nat) : Int))] := by
  have hout := (Stage_obfuscate.generatedRoot.facts octx hob).c5.hout
  have EF := Stage_evaluate.generatedRoot.facts (evalCtx (model := model) external execution witness) hbody
  have e345 : Stage_evaluate.generatedRoot.w_345_0 (evalCtx (model := model) external execution witness) = Stage_obfuscate.generatedRoot.w_84_0 octx := by
    simp only [Stage_evaluate.generatedRoot.w_345_0, evalInputs, hout, Stage_obfuscate.generatedRoot.outs]
  have e351 : Stage_evaluate.generatedRoot.w_351_0 (evalCtx (model := model) external execution witness) = Stage_obfuscate.generatedRoot.w_86_0 octx := by
    simp only [Stage_evaluate.generatedRoot.w_351_0, evalInputs, hout, Stage_obfuscate.generatedRoot.outs]
  have e349 : Stage_evaluate.generatedRoot.w_349_0 (evalCtx (model := model) external execution witness) = 16 * ((x : Nat) : Int) + (((0 : Fin 16) : Nat) : Int) := by
    show Stage_evaluate.generatedRoot.w_82_0 (evalCtx (model := model) external execution witness) * 16 + ((2 * (Int.fdiv ((0 * (Int.fdiv (8) (1)))) (8))) +
      (2 * (Int.fmod ((0 * (Int.fdiv (8) (1)))) (8)))) = _
    rw [hx]
    norm_num
    ring
  constructor
  · simp only [Stage_evaluate.site_generatedRoot_384.top]
    rw [hx]
    rfl
  · simp only [Stage_evaluate.site_generatedRoot_384.bot]
    rw [familyGetDynamic_at EF.c14.h350_0, familyGetDynamic_at EF.c14.h352_0, e345, e351, e349]

/-- A `0/1` table read anywhere is `0` or `1`. -/
theorem table_bit {f : Fin 32 → Int} (h : ∀ i, 0 ≤ f i ∧ f i ≤ 1) (z : Int) :
    familyAtInt f z = 0 ∨ familyAtInt f z = 1 := by
  refine Stage_evaluate.familyAtInt_bit (fun k ↦ ?_) z
  have := h k
  omega

/-- **One-hot selector pairs**: a `0/1` pair summing to one selects exactly one slot. -/
theorem onehot_pair {f : Fin 32 → Int} (h : ∀ i, 0 ≤ f i ∧ f i ≤ 1) (base : Int)
    (hsum : familyAtInt f base + familyAtInt f (base + 1) = 1) :
    ∃ k : Fin 2, familyAtInt f (base + ((k : Nat) : Int)) = 1 ∧
      ∀ i : Fin 2, i ≠ k → familyAtInt f (base + ((i : Nat) : Int)) = 0 := by
  rcases table_bit h base with h0 | h0
  · refine ⟨1, by simp; omega, fun i hi ↦ ?_⟩
    have : i = 0 := by omega
    subst this
    simpa using h0
  · refine ⟨0, by simpa using h0, fun i hi ↦ ?_⟩
    have : i = 1 := by omega
    subst this
    simp
    omega

/-- **The PRF of member `0` of the decoder smudge in a run**: the stage-two bucket encodes a
monomial `X^z (t̄, 1) G`. -/
theorem prf_member0_run {model : HashModel} {external : GeneratedClaim.ExternalInputs}
    {execution : GeneratedClaim.Execution} (hvalid : GeneratedClaim.ValidExternals external)
    (octx : Stage_obfuscate.generatedRoot.Ctx Backend.backend model GeneratedClaim.stage_0_params)
    (hin : octx.inputs = obfInputs external execution)
    (hob : Stage_obfuscate.generatedRoot.body Backend.backend model GeneratedClaim.stage_0_params
      octx.inputs execution.«stage_0» octx.witness)
    (witness : Stage_evaluate.generatedRoot.Witness)
    (hbody : Stage_evaluate.generatedRoot.body Backend.backend model GeneratedClaim.stage_1_params
      (evalInputs external execution) execution.«stage_1» witness)
    (x : Fin 2)
    (hx : Stage_evaluate.generatedRoot.w_82_0 (evalCtx (model := model) external execution witness) = ((x.val : Nat) : Int))
    (c : Stage_obfuscate.parallel_generatedRoot_58.Ctx Backend.backend model
      GeneratedClaim.stage_0_params x)
    (hc : Stage_obfuscate.parallel_generatedRoot_58.body Backend.backend model
      GeneratedClaim.stage_0_params x c.inputs
        (Stage_obfuscate.generatedRoot.w_58_0 octx x, Stage_obfuscate.generatedRoot.w_58_1 octx x,
          Stage_obfuscate.generatedRoot.w_58_2 octx x, Stage_obfuscate.generatedRoot.w_58_3 octx x,
          Stage_obfuscate.generatedRoot.w_58_4 octx x, Stage_obfuscate.generatedRoot.w_58_5 octx x,
          Stage_obfuscate.generatedRoot.w_58_6 octx x, Stage_obfuscate.generatedRoot.w_58_7 octx x,
          Stage_obfuscate.generatedRoot.w_58_8 octx x, Stage_obfuscate.generatedRoot.w_58_9 octx x,
          Stage_obfuscate.generatedRoot.w_58_10 octx x, Stage_obfuscate.generatedRoot.w_58_11 octx x,
          Stage_obfuscate.generatedRoot.w_58_12 octx x, Stage_obfuscate.generatedRoot.w_58_13 octx x,
          Stage_obfuscate.generatedRoot.w_58_14 octx x, ())
        c.witness)
    (hcin : c.inputs = (Stage_obfuscate.generatedRoot.w_51_0 octx, Stage_obfuscate.generatedRoot.w_38_0 octx,
        Stage_obfuscate.generatedRoot.w_52_0 octx, Stage_obfuscate.generatedRoot.w_53_0 octx,
        Stage_obfuscate.generatedRoot.w_54_0 octx, Stage_obfuscate.generatedRoot.w_55_0 octx,
        Stage_obfuscate.generatedRoot.w_0_0 octx, Stage_obfuscate.generatedRoot.w_0_1 octx,
        Stage_obfuscate.generatedRoot.w_1_0 octx, Stage_obfuscate.generatedRoot.w_56_0 octx,
        Stage_obfuscate.generatedRoot.w_57_0 octx, ()))
    {tp : ErrorPoly 8}
    (htp : Stage_obfuscate.generatedRoot.w_38_0 octx =
      fun _ _ ↦ reducePoly Stage_obfuscate.modulus_0 8 tp)
    {G : ExactMatrix Stage_evaluate.modulus_0 8 1 25} (hG : gadgetMatrixRuns Backend.backend 4096 25 G)
    {sm : ErrorPoly 8} {z B e : Nat} {labelPayload : Fin 1 → ErrorPoly 8}
    {anchor : Fin 2 → ExactMatrix Stage_evaluate.modulus_0 8 1 54}
    (S : Stage_evaluate.lastInput (evalCtx (model := model) external execution witness) G sm tp z B labelPayload anchor) (hle : labelPayload 0 = Xe e)
    (hlp : Stage_evaluate.generatedRoot.w_79_13 (evalCtx (model := model) external execution witness) 0 =
      fun _ _ ↦ reducePoly Stage_evaluate.modulus_0 8 (Xe e))
    (hreq : ∀ i : Nat, i < 16 →
      familyAtInt external.input_10 (2 * (i : Int)) + familyAtInt external.input_10 (2 * (i : Int) + 1) = 1 ∧
        familyAtInt external.input_11 (2 * (i : Int)) + familyAtInt external.input_11 (2 * (i : Int) + 1) = 1) :
    ∃ zp : Nat, Rel sm (Stage_evaluate.luttotal_generatedRoot_442.A (evalCtx (model := model) external execution witness))
      (fun j ↦ reducePoly Stage_evaluate.modulus_0 8 (Xe zp * unitPair tp j) • G)
      (Stage_evaluate.luttotal_generatedRoot_442.x (evalCtx (model := model) external execution witness))
      (2 * ((25 + 25) * 8 * (((25 + 25) * 8 * B * (Backend.layout0.base / 2) + 1 *
        (2 * ((25 + 25) * 8 * (((25 + 25) * 8 * B * (Backend.layout0.base / 2) + 1 * B)) *
          (Backend.layout0.base / 2) + 8 * 1 * 0)))) * (Backend.layout0.base / 2) + 8 * 1 * 0)) := by
  have v10 := hvalid.2.2.2.2.2.2.2.2.2.2.1
  have v11 := hvalid.2.2.2.2.2.2.2.2.2.2.2.1
  have v18 := hvalid.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have v19 := hvalid.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have hbase : 16 * ((x : Nat) : Int) = 2 * (((8 * (x : Nat) : Nat)) : Int) := by push_cast; ring
  have h8 : 8 * (x : Nat) < 16 := by have := x.isLt; omega
  obtain ⟨r10, r11⟩ := hreq _ h8
  rw [← hbase] at r10 r11
  obtain ⟨k1, hk1, ho1⟩ := onehot_pair v10 _ r10
  obtain ⟨k2, hk2, ho2⟩ := onehot_pair v11 _ r11
  have hmem1 : ∀ k, Stage_evaluate.generatedRoot.w_251_0 (evalCtx (model := model) external execution witness) k = 0 ∨
      Stage_evaluate.generatedRoot.w_251_0 (evalCtx (model := model) external execution witness) k = 1 := fun k ↦ by
    have := v18 k
    show external.input_18 k = 0 ∨ external.input_18 k = 1
    omega
  have hmem2 : ∀ k, Stage_evaluate.generatedRoot.w_245_0 (evalCtx (model := model) external execution witness) k = 0 ∨
      Stage_evaluate.generatedRoot.w_245_0 (evalCtx (model := model) external execution witness) k = 1 := fun k ↦ by
    have := v19 k
    show external.input_19 k = 0 ∨ external.input_19 k = 1
    omega
  have P1 := Stage_evaluate.prf1_member0 (evalCtx (model := model) external execution witness) hbody backend_layout rfl layout0_digits hG S hle hlp hmem1
    (fun n ↦ familyAtInt external.input_10 (16 * ((x : Nat) : Int) + ((n : Nat) : Int)))
    (fun j ↦ by
      obtain ⟨ht, hb⟩ := rhs320_rows octx hob witness hbody x hx
      have := prf_rhs1_run octx hin hob x c hc hcin htp hG 0 ht hb j
      simpa using this)
    (fun cur w o hb j ↦ by
      obtain ⟨ht, hb'⟩ := sequential_generatedRoot_322_85_rows octx hob witness hbody x hx cur w hb
      have := prf_rhs1_run octx hin hob x c hc hcin htp hG 1 ht hb' j
      simpa using this)
    hk1 ho1
  rw [show ∀ m : Nat, Xe (n := 8) m * Xe 0 = Xe m from fun m ↦ by simp [Xe]] at P1
  have P2 := Stage_evaluate.prf2_member0 (evalCtx (model := model) external execution witness) hbody backend_layout rfl layout0_digits S hle hlp hG hmem2 P1
    (fun n ↦ familyAtInt external.input_11 (16 * ((x : Nat) : Int) + ((n : Nat) : Int)))
    (fun j ↦ by
      obtain ⟨ht, hb⟩ := rhs384_rows octx hob witness hbody x hx
      have := prf_rhs2_run octx hin hob x c hc hcin htp hG 0 ht hb j
      simpa using this)
    (fun cur w o hb j ↦ by
      obtain ⟨ht, hb'⟩ := sequential_generatedRoot_386_88_rows octx hob witness hbody x hx cur w hb
      have := prf_rhs2_run octx hin hob x c hc hcin htp hG 1 ht hb' j
      simpa using this)
    hk2 ho2
  rw [← pow_add] at P2
  exact ⟨_, P2⟩

end LHProof
