import LHObfRhs
import LHSitesLast
import LHCorrect
import ExponentGadget
import GenEnc

/-!
# The obfuscation's artifacts of the last step, as the evaluation reads them

In a run (`GeneratedClaim.Runs`), the evaluation's inputs are the obfuscation's outputs
(`LHProof.evalInputs`). This file transports the obfuscation's facts on its published artifacts to
the evaluation's wires.
-/

set_option maxHeartbeats 4000000
set_option autoImplicit false

namespace LHProof

open Mxx.Primitives MxxRuntime MxxExponentLut

/-- The backend layout of the toy modulus. -/
theorem backend_layout :
    Backend.backend.regularLayout Stage_evaluate.modulus_0 8 = some Backend.layout0 := by
  simp [Backend.backend, Stage_evaluate.modulus_0]

theorem layout0_digits : 1 * Backend.layout0.digitCount = 25 := by
  decide +kernel

/-- The evaluation context of a run. -/
abbrev evalCtx {model : HashModel} (external : GeneratedClaim.ExternalInputs)
    (execution : GeneratedClaim.Execution) (witness : Stage_evaluate.generatedRoot.Witness) :
    Stage_evaluate.generatedRoot.Ctx Backend.backend model GeneratedClaim.stage_1_params :=
  ⟨evalInputs external execution, witness⟩

/-- The obfuscation inputs of a run. -/
abbrev obfInputs (external : GeneratedClaim.ExternalInputs) (execution : GeneratedClaim.Execution) :
    ByteArray × Int × (Fin 1 → Int) × (Fin 8 → Int) × ByteArray × (Fin 8 → Int) × (Fin 2 → Int) × (Fin 32 → Int) × (Fin 32 → Int) × (Fin 32 → Int) × (Fin 32 → Int) × ByteArray × (Fin 32 → Int) × (Fin 32 → Int) × (Fin 35200 → Int) × (Fin 35200 → Int) × (Fin 176000 → Int) × (Fin 176000 → Int) × (Fin 32 → Int) × (Fin 32 → Int) × (Fin 35200 → Int) × (Fin 35200 → Int) × (Fin 176000 → Int) × (Fin 176000 → Int) × Unit :=
  (external.input_4, external.input_24, external.input_0, external.input_1, external.input_2, external.input_5, external.input_23, external.input_10, external.input_11, external.input_19, external.input_18, external.input_3, external.input_8, external.input_9, external.input_6, external.input_7, external.input_12, external.input_13, external.input_17, external.input_16, external.input_15, external.input_14, external.input_21, external.input_20, ())

/-- **The obfuscation of a run**: a context whose outputs are the published artifacts. -/
theorem obf_run {model : HashModel} {external : GeneratedClaim.ExternalInputs}
    {execution : GeneratedClaim.Execution} (hrun : GeneratedClaim.Runs model external execution) :
    ∃ octx : Stage_obfuscate.generatedRoot.Ctx Backend.backend model GeneratedClaim.stage_0_params,
      octx.inputs = obfInputs external execution ∧
      Stage_obfuscate.generatedRoot.body Backend.backend model GeneratedClaim.stage_0_params
        octx.inputs execution.«stage_0» octx.witness := by
  obtain ⟨w, hw⟩ := hrun.2.1
  exact ⟨⟨_, w⟩, rfl, hw⟩

/-- **The RHS of the last step** (`site_generatedRoot_185`): with the obfuscation's last secret `t̄`,
`t̄ top + bot = X^(2 y₁) (t̄, 1) G` for the external `y` table's member `1`. -/
theorem bridge_rhs0 {model : HashModel} {external : GeneratedClaim.ExternalInputs}
    {execution : GeneratedClaim.Execution} (hvalid : GeneratedClaim.ValidExternals external)
    (octx : Stage_obfuscate.generatedRoot.Ctx Backend.backend model GeneratedClaim.stage_0_params)
    (hin : octx.inputs = obfInputs external execution)
    (hob : Stage_obfuscate.generatedRoot.body Backend.backend model GeneratedClaim.stage_0_params
      octx.inputs execution.«stage_0» octx.witness)
    (witness : Stage_evaluate.generatedRoot.Witness)
    (hbody : Stage_evaluate.generatedRoot.body Backend.backend model GeneratedClaim.stage_1_params
      (evalInputs external execution) execution.«stage_1» witness) :
    ∃ G : ExactMatrix Stage_evaluate.modulus_0 8 1 25, gadgetMatrixRuns Backend.backend 4096 25 G ∧
      ∀ j : Fin 2, Stage_obfuscate.generatedRoot.w_38_0 octx 0 0 •
          Stage_evaluate.site_generatedRoot_185.top
            (evalCtx (model := model) external execution witness) j +
        Stage_evaluate.site_generatedRoot_185.bot (evalCtx (model := model) external execution witness) j =
        (reducePoly Stage_evaluate.modulus_0 8 (Xe (2 * (external.input_23 1).toNat)) *
          unitPair (Stage_obfuscate.generatedRoot.w_38_0 octx 0 0) j) • G := by
  have OF := Stage_obfuscate.generatedRoot.facts octx hob
  have hout := OF.c5.hout
  have EF := Stage_evaluate.generatedRoot.facts (evalCtx (model := model) external execution witness)
    hbody
  have hx0 := EF.c0.h82_0_1
  have hx1 := EF.c0.h82_0_2
  set x : Fin 2 := ⟨(Stage_evaluate.generatedRoot.w_82_0
    (evalCtx (model := model) external execution witness)).toNat, by omega⟩ with hxdef
  have hx : Stage_evaluate.generatedRoot.w_82_0 (evalCtx (model := model) external execution witness)
      = ((x.val : Nat) : Int) := by
    simp only [hxdef]
    omega
  obtain ⟨y, G, hy, hG, hrel⟩ := Stage_obfuscate.last_rhs0 octx hob x
  have e18 : Stage_obfuscate.generatedRoot.w_53_0 octx = external.input_23 := by
    show octx.inputs.2.2.2.2.2.2.1 = _
    rw [hin]
  rw [e18] at hy
  have hb := hvalid.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 1
  have hy' := Stage_obfuscate.last_y hy hb.1 hb.2
  rw [hy'] at hrel
  refine ⟨G, hG, fun j ↦ ?_⟩
  have e142 : Stage_evaluate.generatedRoot.w_142_0
      (evalCtx (model := model) external execution witness) =
      Stage_obfuscate.generatedRoot.w_76_0 octx := by
    simp only [Stage_evaluate.generatedRoot.w_142_0, evalInputs, hout,
      Stage_obfuscate.generatedRoot.outs]
  have e148 : Stage_evaluate.generatedRoot.w_148_0
      (evalCtx (model := model) external execution witness) =
      Stage_obfuscate.generatedRoot.w_78_0 octx := by
    simp only [Stage_evaluate.generatedRoot.w_148_0, evalInputs, hout,
      Stage_obfuscate.generatedRoot.outs]
  have e16 : Stage_obfuscate.generatedRoot.w_51_0 octx = external.input_2 := by
    show octx.inputs.2.2.2.2.1 = _
    rw [hin]
  have hget : ∀ {f : Fin 2 → ExactMatrix Stage_evaluate.modulus_0 8 1 25} {o : ExactMatrix Stage_evaluate.modulus_0 8 1 25},
      familyGetDynamic f (Stage_evaluate.generatedRoot.w_146_0
        (evalCtx (model := model) external execution witness)) o → o = f x := by
    intro f o h
    obtain ⟨p, hp, rfl⟩ := h
    congr 1
    apply Fin.ext
    have : Stage_evaluate.generatedRoot.w_146_0
        (evalCtx (model := model) external execution witness) = ((x.val : Nat) : Int) := by
      rw [← hx]
      simp [Stage_evaluate.generatedRoot.w_146_0, Stage_evaluate.generatedRoot.w_144_0,
        Stage_evaluate.generatedRoot.w_143_0, Stage_evaluate.generatedRoot.w_145_0]
    omega
  have hbot : Stage_evaluate.site_generatedRoot_185.bot
      (evalCtx (model := model) external execution witness) =
      ![Stage_obfuscate.generatedRoot.w_76_0 octx x, Stage_obfuscate.generatedRoot.w_78_0 octx x] := by
    simp only [Stage_evaluate.site_generatedRoot_185.bot, hget EF.c1.h147_0, hget EF.c2.h149_0,
      e142, e148]
  have htop : Stage_evaluate.site_generatedRoot_185.top
      (evalCtx (model := model) external execution witness) =
      ![rhsTop model (Stage_obfuscate.generatedRoot.w_51_0 octx) x 0,
        rhsTop model (Stage_obfuscate.generatedRoot.w_51_0 octx) x 1] := by
    rw [e16, Stage_evaluate.site_generatedRoot_185.top, hx]
    rfl
  rw [htop, hbot]
  exact hrel j

/-- **The switching ciphertexts of the transition LUT** (`luttotal_generatedRoot_226.bAt`): branch
`i` satisfies `σ_i(t) b₀ + b₁ = C_i (t, 1) G`, and the coefficients `C_i` satisfy the Walsh identity
of the step-data table's row `1`. -/
theorem bridge_switch {model : HashModel} {external : GeneratedClaim.ExternalInputs}
    {execution : GeneratedClaim.Execution} (hvalid : GeneratedClaim.ValidExternals external)
    (octx : Stage_obfuscate.generatedRoot.Ctx Backend.backend model GeneratedClaim.stage_0_params)
    (hin : octx.inputs = obfInputs external execution)
    (hob : Stage_obfuscate.generatedRoot.body Backend.backend model GeneratedClaim.stage_0_params
      octx.inputs execution.«stage_0» octx.witness)
    (witness : Stage_evaluate.generatedRoot.Witness)
    (hbody : Stage_evaluate.generatedRoot.body Backend.backend model GeneratedClaim.stage_1_params
      (evalInputs external execution) execution.«stage_1» witness)
    {tp : ErrorPoly 8}
    (htp : Stage_obfuscate.generatedRoot.w_38_0 octx =
      fun _ _ ↦ reducePoly Stage_obfuscate.modulus_0 8 tp)
    {G : ExactMatrix Stage_evaluate.modulus_0 8 1 25} (hG : gadgetMatrixRuns Backend.backend 4096 25 G) :
    ∃ C : Fin 4 → ExactPoly Stage_evaluate.modulus_0 8,
      (∀ (i : Fin 4) (j : Fin 2), reducePoly Stage_evaluate.modulus_0 8
          (substT (Stage_evaluate.luttotal_generatedRoot_226.index
            (evalCtx (model := model) external execution witness) i).toNat tp) •
          Stage_evaluate.luttotal_generatedRoot_226.bAt
            (evalCtx (model := model) external execution witness) i 0 j +
          Stage_evaluate.luttotal_generatedRoot_226.bAt
            (evalCtx (model := model) external execution witness) i 1 j =
        (C i * reducePoly Stage_evaluate.modulus_0 8 (1 * unitPair tp j)) • G) ∧
      ∀ e : Nat, ∑ i : Fin 4, reducePoly Stage_evaluate.modulus_0 8
          (substT (Stage_evaluate.luttotal_generatedRoot_226.index
            (evalCtx (model := model) external execution witness) i).toNat (Xe (2 * e))) * C i =
        reducePoly Stage_evaluate.modulus_0 8 ((((-1 : Int) ^ (e / 2 ^ 2) : Int) : ErrorPoly 8) *
          Xe (n := 8) (2 * (external.input_5 ⟨4 + e % 4, by omega⟩).toNat)) := by
  have OF := Stage_obfuscate.generatedRoot.facts octx hob
  have hout := OF.c5.hout
  have EF := Stage_evaluate.generatedRoot.facts (evalCtx (model := model) external execution witness)
    hbody
  have hx0 := EF.c0.h82_0_1
  have hx1 := EF.c0.h82_0_2
  set x : Fin 2 := ⟨(Stage_evaluate.generatedRoot.w_82_0
    (evalCtx (model := model) external execution witness)).toNat, by omega⟩ with hxdef
  have hx : Stage_evaluate.generatedRoot.w_82_0 (evalCtx (model := model) external execution witness)
      = ((x.val : Nat) : Int) := by
    simp only [hxdef]
    omega
  obtain ⟨tab, htab, hbr⟩ := Stage_obfuscate.last_switching octx hob x
  have e17 : Stage_obfuscate.generatedRoot.w_52_0 octx = external.input_5 := by
    show octx.inputs.2.2.2.2.2.1 = _
    rw [hin]
  rw [e17] at htab
  have hodd : ∀ i : Fin 4, Odd (MxxIR.selectInt (Int.ofNat i) [1, 3, 5, 15]).toNat := by
    intro i
    fin_cases i <;> decide
  have hbr' : ∀ i : Fin 4, ∃ (C : ExactPoly Stage_obfuscate.modulus_0 8)
      (w9 : ExactMatrix Stage_obfuscate.modulus_0 8 1 1),
      (∀ j : Fin 2, reducePoly Stage_obfuscate.modulus_0 8
          (substitution (MxxIR.selectInt (Int.ofNat i) [1, 3, 5, 15]).toNat (hodd i) tp) •
          ![Stage_obfuscate.generatedRoot.w_60_0 octx ⟨4 * x + i, by omega⟩,
            Stage_obfuscate.generatedRoot.w_62_0 octx ⟨4 * x + i, by omega⟩] j +
        ![Stage_obfuscate.generatedRoot.w_64_0 octx ⟨4 * x + i, by omega⟩,
          Stage_obfuscate.generatedRoot.w_66_0 octx ⟨4 * x + i, by omega⟩] j =
        (C * unitPair (reducePoly Stage_obfuscate.modulus_0 8 tp) j) • G) ∧
      MxxIR.IterRuns (fun (k : Nat) (current next : ExactMatrix Stage_obfuscate.modulus_0 8 1 1) ↦
          Stage_obfuscate.scope_1186 Backend.backend model GeneratedClaim.stage_0_params x i k
            (current, (tab, ())) next) (Int.toNat 4) 0 w9 ∧
        C = (1356938545745524308187737599098762797340022013559604731140326430414605958745 :
          ExactPoly Stage_obfuscate.modulus_0 8) * w9 0 0 := by
    intro i
    obtain ⟨σt, C, G', haut, hG', hrel, w9, hloop, hC⟩ := hbr i
    rw [htp] at haut hrel
    have hσ := RefreshTopProof.Gen.ringAutomorphism_poly (by norm_num [Stage_obfuscate.modulus_0])
      (by norm_num) (hodd i) haut
    have hσ' : σt = reducePoly Stage_obfuscate.modulus_0 8
        (substitution (MxxIR.selectInt (Int.ofNat i) [1, 3, 5, 15]).toNat (hodd i) tp) :=
      congrFun (congrFun hσ 0) 0
    rw [MxxExponentLut.gadgetMatrixRuns_unique hG' hG, hσ'] at hrel
    exact ⟨C, w9, hrel, hloop, hC⟩
  choose C w9 hrel hloop hC using hbr'
  have hsub : ∀ (i : Fin 4) (μ : ErrorPoly 8),
      substT (Stage_evaluate.luttotal_generatedRoot_226.index
        (evalCtx (model := model) external execution witness) i).toNat μ =
      substitution (MxxIR.selectInt (Int.ofNat i) [1, 3, 5, 15]).toNat (hodd i) μ := by
    intro i μ
    exact congrFun (congrArg DFunLike.coe (substT_eq (hodd i))) μ
  refine ⟨C, fun i j ↦ ?_, fun e ↦ ?_⟩
  · have e87 : Stage_evaluate.generatedRoot.w_87_0
        (evalCtx (model := model) external execution witness) =
        Stage_obfuscate.generatedRoot.w_60_0 octx := by
      simp only [Stage_evaluate.generatedRoot.w_87_0, evalInputs, hout,
        Stage_obfuscate.generatedRoot.outs]
    have e93 : Stage_evaluate.generatedRoot.w_93_0
        (evalCtx (model := model) external execution witness) =
        Stage_obfuscate.generatedRoot.w_62_0 octx := by
      simp only [Stage_evaluate.generatedRoot.w_93_0, evalInputs, hout,
        Stage_obfuscate.generatedRoot.outs]
    have e95 : Stage_evaluate.generatedRoot.w_95_0
        (evalCtx (model := model) external execution witness) =
        Stage_obfuscate.generatedRoot.w_64_0 octx := by
      simp only [Stage_evaluate.generatedRoot.w_95_0, evalInputs, hout,
        Stage_obfuscate.generatedRoot.outs]
    have e97 : Stage_evaluate.generatedRoot.w_97_0
        (evalCtx (model := model) external execution witness) =
        Stage_obfuscate.generatedRoot.w_66_0 octx := by
      simp only [Stage_evaluate.generatedRoot.w_97_0, evalInputs, hout,
        Stage_obfuscate.generatedRoot.outs]
    have hfa : ∀ f : Fin 8 → ExactMatrix Stage_evaluate.modulus_0 8 1 25,
        familyAtInt f (Stage_evaluate.generatedRoot.w_89_0
          (evalCtx (model := model) external execution witness) + ((i : Nat) : Int)) =
        f ⟨4 * x + i, by omega⟩ := by
      intro f
      have hz : Stage_evaluate.generatedRoot.w_89_0
          (evalCtx (model := model) external execution witness) + ((i : Nat) : Int) =
          ((4 * x + i : Nat) : Int) := by
        simp only [Stage_evaluate.generatedRoot.w_89_0, Stage_evaluate.generatedRoot.w_88_0, hx]
        push_cast
        ring
      rw [hz, familyAtInt, dif_pos ⟨by omega, by simp; omega⟩]
      congr 1
    have hu : reducePoly Stage_evaluate.modulus_0 8 (1 * unitPair tp j) =
        unitPair (reducePoly Stage_obfuscate.modulus_0 8 tp) j := by
      fin_cases j <;> simp [unitPair]
    rw [hu, hsub]
    have h := hrel i j
    simp only [Stage_evaluate.luttotal_generatedRoot_226.bAt, hfa, e87, e93, e95, e97]
    exact h
  · have hb := hvalid.2.2.2.2.2.1
    have htab' : ∀ j, 0 ≤ tab j ∧ tab j < 8 := by
      intro j
      rw [htab j]
      have := hb ⟨4 + j, by omega⟩
      omega
    have h := Stage_obfuscate.walsh_last htab' hloop hC hodd e
    simp only [hsub]
    rw [h, htab]
    congr 5

end LHProof
