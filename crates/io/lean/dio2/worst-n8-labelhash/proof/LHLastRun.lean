import LHLastMain
import LHBridgeLast
import LHAgreeLastRun
import GenRelLut

/-!
# The last step of a run

`last_run` instantiates `Stage_evaluate.last_final` in a run: the RHS, the transition LUT's
switching ciphertexts and its Walsh identity come from the obfuscation (`LHBridgeLast`). The step
input `S_1`, the decoder smudge, the preimage and the noise budget are still hypotheses.
-/

set_option maxHeartbeats 4000000
set_option autoImplicit false

namespace LHProof

open Mxx.Primitives MxxRuntime MxxExponentLut

theorem reduceMatrix_zero' {q n r c : Nat} : reduceMatrix q n r c 0 = 0 := by
  funext a b
  simp [reduceMatrix]

theorem coeffBound_zero' {n r c : Nat} : CoeffBound (0 : ErrorMatrix n r c) 0 := by
  intro a b k
  simp

/-- An automorphism keeps a monomial a signed monomial. -/
theorem polyNorm_substT_Xe (k m : Nat) : polyNorm (substT k (Xe (n := 8) m)) ≤ 1 := by
  unfold substT
  split
  · exact RefreshTopProof.Gen.polyNorm_substitution_Xe_gen (by norm_num) _ m
  · exact polyNorm_Xe (by norm_num) m

theorem Xe_three (a b c : Nat) : Xe (n := 8) (2 * a) * Xe (2 * b) * Xe (2 * c) = Xe (2 * (a + b + c)) := by
  simp only [Xe, ← pow_add]
  congr 1
  ring

/-- **The last step of a run decodes the transition's output** `T(x₁ + z + y₁)` of the step-data
table's row `1`, for the obfuscation `octx` of the run and its last secret `t̄ = tp`. -/
theorem last_run {model : HashModel} {external : GeneratedClaim.ExternalInputs}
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
    {G : ExactMatrix Stage_evaluate.modulus_0 8 1 25} (hG : gadgetMatrixRuns Backend.backend 4096 25 G)
    {sm : ErrorPoly 8} {z B : Nat} {labelPayload : Fin 1 → ErrorPoly 8}
    (S : Stage_evaluate.lastInput (evalCtx (model := model) external execution witness) G sm tp z B
      labelPayload (anchorRow (Stage_obfuscate.generatedRoot.w_0_0 octx 0)))
    (he : (external.input_22 1).toNat + z + (external.input_23 1).toNat < 4)
    -- The decoder smudge.
    {T : ExactMatrix Stage_evaluate.modulus_0 8 1 1} {es : ErrorMatrix 8 1 1} {Bs : Nat}
    {M : ErrorMatrix 8 1 1} {BM : Nat}
    (hs : Stage_evaluate.generatedRoot.w_457_0 (evalCtx (model := model) external execution witness) =
      Mxx.ExponentLut.Refresh.maskPart (reducePoly Stage_evaluate.modulus_0 8 sm)
        (fun a ↦ ![![Stage_evaluate.generatedRoot.w_451_0 (evalCtx (model := model) external execution witness),
            Stage_evaluate.generatedRoot.w_451_1 (evalCtx (model := model) external execution witness)],
          ![Stage_evaluate.generatedRoot.w_451_2 (evalCtx (model := model) external execution witness),
            Stage_evaluate.generatedRoot.w_451_3 (evalCtx (model := model) external execution witness)]] a 1 *
          Stage_evaluate.generatedRoot.w_456_0 (evalCtx (model := model) external execution witness)) -
        T + reduceMatrix Stage_evaluate.modulus_0 8 1 1 es) (hes : CoeffBound es Bs)
    (hTH : T - Stage_evaluate.generatedRoot.w_460_0 (evalCtx (model := model) external execution witness) =
      reduceMatrix Stage_evaluate.modulus_0 8 1 1 M) (hM : CoeffBound M BM)
    -- The noise budget.
    (hnoise : 2 * (54 * 8 * B * 22011706 + 25 * 8 *
        (4 * ((25 + 25) * 8 * B * (4096 / 2) + (25 + 25) * 8 *
          ((25 + 25) * 8 * ((25 + 25) * 8 * B * (4096 / 2) + 1 * B) * (4096 / 2) + 8 * 1 * 0) *
            (4096 / 2)) + 4 * (8 * 1 * 0)) * (4096 / 2) + Bs + BM) < Stage_evaluate.decodeQuotient) :
    FinalMonomial (Stage_evaluate.generatedRoot.w_462_0
        (evalCtx (model := model) external execution witness))
      (external.input_5 ⟨4 + ((external.input_22 1).toNat + z + (external.input_23 1).toNat),
        by omega⟩).toNat := by
  -- The evaluator's chunk and the obfuscation's preimage of it.
  have EF0 := (Stage_evaluate.generatedRoot.facts (evalCtx (model := model) external execution witness)
    hbody).c0
  have hx0 := EF0.h82_0_1
  have hx1 := EF0.h82_0_2
  set x : Fin 2 := ⟨(Stage_evaluate.generatedRoot.w_82_0
    (evalCtx (model := model) external execution witness)).toNat, by omega⟩ with hxdef
  have hx : Stage_evaluate.generatedRoot.w_82_0 (evalCtx (model := model) external execution witness)
      = ((x.val : Nat) : Int) := by
    simp only [hxdef]
    omega
  obtain ⟨c, hc, hcin⟩ := Stage_obfuscate.chunk_ctx octx hob x
  obtain ⟨Pd, hPd0, hPd, hpreO⟩ := Stage_obfuscate.last_preimage octx hob x c hc hcin
  have hag := agree_last_run octx hin hob witness hbody x hx c hc hcin
  have h230 := agree_w230 octx witness hbody x c hc
  have h456 := agree_w456 octx witness hbody x c hc
  have e83 : Stage_evaluate.generatedRoot.w_83_0 (evalCtx (model := model) external execution witness) =
      Stage_obfuscate.parallel_generatedRoot_58.w_164_0 c := by
    have hout := (Stage_obfuscate.generatedRoot.facts octx hob).c5.hout
    have hco := (Stage_obfuscate.parallel_generatedRoot_58.facts c hc).c9.hout
    simp only [Stage_obfuscate.parallel_generatedRoot_58.outs, Prod.mk.injEq] at hco
    rw [familyGetDynamic_at EF0.h83_0, hx]
    have e81 : Stage_evaluate.generatedRoot.w_81_0 (evalCtx (model := model) external execution witness)
        = Stage_obfuscate.generatedRoot.w_58_14 octx := by
      simp only [Stage_evaluate.generatedRoot.w_81_0, evalInputs, hout, Stage_obfuscate.generatedRoot.outs]
    rw [e81, familyAtInt, dif_pos ⟨by omega, by simp⟩]
    have ex : (⟨(((x.val : Nat) : Int)).toNat, by simp⟩ : Fin 2) = x := Fin.ext (by simp)
    rw [ex, hco.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1]
  have hP : Stage_evaluate.generatedRoot.w_83_0 (evalCtx (model := model) external execution witness) =
      reduceMatrix Stage_evaluate.modulus_0 8 54 1 Pd := by rw [e83, hPd0]
  have hpre : ∀ a, anchorRow (Stage_obfuscate.generatedRoot.w_0_0 octx 0) a *
      Stage_evaluate.generatedRoot.w_83_0 (evalCtx (model := model) external execution witness) =
      Stage_evaluate.luttotal_generatedRoot_226.key (evalCtx (model := model) external execution witness)
          Backend.layout0 layout0_digits a 1 *
        Stage_evaluate.generatedRoot.w_230_0 (evalCtx (model := model) external execution witness) +
      ![![Stage_evaluate.generatedRoot.w_451_0 (evalCtx (model := model) external execution witness),
          Stage_evaluate.generatedRoot.w_451_1 (evalCtx (model := model) external execution witness)],
        ![Stage_evaluate.generatedRoot.w_451_2 (evalCtx (model := model) external execution witness),
          Stage_evaluate.generatedRoot.w_451_3 (evalCtx (model := model) external execution witness)]] a 1 *
        Stage_evaluate.generatedRoot.w_456_0 (evalCtx (model := model) external execution witness) := by
    intro a
    rw [e83, hpreO a, hag.1, hag.2, h230, h456]
  set ctx := evalCtx (model := model) external execution witness with hctx
  obtain ⟨G', hG', hrhs⟩ := bridge_rhs0 hvalid octx hin hob witness hbody
  rw [MxxExponentLut.gadgetMatrixRuns_unique hG' hG] at hrhs
  obtain ⟨C, hsw, hwal⟩ := bridge_switch hvalid octx hin hob witness hbody htp hG
  have ht00 : Stage_obfuscate.generatedRoot.w_38_0 octx 0 0 =
      reducePoly Stage_obfuscate.modulus_0 8 tp := by rw [htp]
  rw [ht00] at hrhs
  have hb22 := hvalid.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 1
  have hb23 := hvalid.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 1
  have hb5 := hvalid.2.2.2.2.2.1
  set y1 := (external.input_23 1).toNat with hy1
  set e := (external.input_22 1).toNat + z + y1 with hedef
  have hbit : Stage_evaluate.generatedRoot.w_101_0 ctx = (((external.input_22 1).toNat : Nat) : Int) := by
    have EF := Stage_evaluate.generatedRoot.facts ctx hbody
    obtain ⟨p, hp, h82⟩ := EF.c0.h82_0
    have e21 : Stage_evaluate.generatedRoot.w_21_0 ctx = external.input_22 := rfl
    rw [e21] at h82
    have hp1 : p = 1 := Fin.ext (by simp at hp; omega)
    subst hp1
    simp only [Stage_evaluate.generatedRoot.w_101_0, Stage_evaluate.generatedRoot.w_100_0, h82]
    rcases (show external.input_22 1 = 0 ∨ external.input_22 1 = 1 by omega) with h | h <;>
      simp [h]
  have hval := hb5 ⟨4 + e, by omega⟩
  have hv : 2 * (external.input_5 ⟨4 + e, by omega⟩).toNat < 8 := by omega
  refine Stage_evaluate.last_final ctx hbody backend_layout rfl layout0_digits hG S _ hv (y := Xe (2 * y1)) (eB := fun _ ↦ 0) (BB := 0) (fun _ ↦ ?_) (fun j ↦ ?_)
    (Δ := 1) (ν := (((-1 : Int) ^ (e / 2 ^ 2) : Int) : ErrorPoly 8) *
      Xe (n := 8) (2 * (external.input_5 ⟨4 + e % 4, by omega⟩).toNat))
    (C := C) (eS := fun _ _ ↦ 0) (BS := 0) (fun i j ↦ by rw [hsw i j, reduceMatrix_zero', add_zero]) (fun _ _ ↦ ?_) ?_ ?_ ?_ hs hes hTH hM hP hPd hpre
    hnoise
  · exact coeffBound_zero'
  · rw [hrhs j, reduceMatrix_zero', add_zero, map_mul]
    congr 2
    fin_cases j <;> simp [unitPair]
  · exact coeffBound_zero'
  · intro bit _ i
    rw [Xe_three]
    exact polyNorm_substT_Xe _ _
  · intro bit hb
    rw [hbit] at hb
    have hb' : bit = (external.input_22 1).toNat := by exact_mod_cast hb.symm
    subst hb'
    rw [Xe_three]
    exact hwal e
  · have h4 : e / 2 ^ 2 = 0 := Nat.div_eq_of_lt (by norm_num; omega)
    have h5 : e % 4 = e := Nat.mod_eq_of_lt he
    simp only [h4, pow_zero, Int.cast_one, one_mul]
    congr 4
    apply Fin.ext
    simp only
    omega

end LHProof
