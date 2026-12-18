import LHAgreeLastGen
import LHAgreeLast
import GenKey

/-!
# Key agreement of the last step in a run

`agree_generatedRoot__parallel_generatedRoot_23` (`LHAgreeLastGen`) holds once its leaf operands
agree. In a run they do: the evaluation reads the obfuscation's published (packed) families at the
evaluator's chunk `x`, the same external tables and the same root hash keys (`agree_last_run`).
-/

set_option maxHeartbeats 4000000
set_option autoImplicit false

namespace LHProof

/-- Row `a` of a matrix, as a one-row matrix. -/
def anchorRow {q n r c : Nat} (B : Mxx.Primitives.ExactMatrix q n r c) (a : Fin r) :
    Mxx.Primitives.ExactMatrix q n 1 c :=
  fun _ j ↦ B a j

end LHProof

namespace Stage_obfuscate

open Mxx.Primitives MxxRuntime LHProof

/-- **The last step's preimage** of chunk `x`: row `a` of the anchor times the preimage is the
row `a` of the target, the LUT key's block `1` times the decomposed output weight plus the smudge
key's block `1` times the decomposed half; the preimage is small. -/
theorem last_preimage {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} (ctx : generatedRoot.Ctx backend hashModel params)
    {outputs : (generatedRoot.OutputType)}
    (hbody : generatedRoot.body backend hashModel params ctx.inputs outputs ctx.witness)
    (x : Fin 2) (c : parallel_generatedRoot_58.Ctx backend hashModel params x)
    (hc : parallel_generatedRoot_58.body backend hashModel params x c.inputs
      (generatedRoot.w_58_0 ctx x, generatedRoot.w_58_1 ctx x, generatedRoot.w_58_2 ctx x,
        generatedRoot.w_58_3 ctx x, generatedRoot.w_58_4 ctx x, generatedRoot.w_58_5 ctx x,
        generatedRoot.w_58_6 ctx x, generatedRoot.w_58_7 ctx x, generatedRoot.w_58_8 ctx x,
        generatedRoot.w_58_9 ctx x, generatedRoot.w_58_10 ctx x, generatedRoot.w_58_11 ctx x,
        generatedRoot.w_58_12 ctx x, generatedRoot.w_58_13 ctx x, generatedRoot.w_58_14 ctx x, ())
      c.witness)
    (hcin : c.inputs = (generatedRoot.w_51_0 ctx, generatedRoot.w_38_0 ctx, generatedRoot.w_52_0 ctx,
      generatedRoot.w_53_0 ctx, generatedRoot.w_54_0 ctx, generatedRoot.w_55_0 ctx,
      generatedRoot.w_0_0 ctx, generatedRoot.w_0_1 ctx, generatedRoot.w_1_0 ctx,
      generatedRoot.w_56_0 ctx, generatedRoot.w_57_0 ctx, ())) :
    ∃ Pd : ErrorMatrix 8 54 1, parallel_generatedRoot_58.w_164_0 c = reduceMatrix modulus_0 8 54 1 Pd ∧
      CoeffBound Pd 22011706 ∧
      ∀ a : Fin 2, anchorRow (generatedRoot.w_0_0 ctx 0) a *
          parallel_generatedRoot_58.w_164_0 c =
        ![![parallel_generatedRoot_58.w_70_0 c, parallel_generatedRoot_58.w_70_1 c],
            ![parallel_generatedRoot_58.w_70_2 c, parallel_generatedRoot_58.w_70_3 c]] a 1 *
          parallel_generatedRoot_58.w_74_0 c +
        ![![parallel_generatedRoot_58.w_152_0 c, parallel_generatedRoot_58.w_152_1 c],
            ![parallel_generatedRoot_58.w_152_2 c, parallel_generatedRoot_58.w_152_3 c]] a 1 *
          parallel_generatedRoot_58.w_157_0 c := by
  have F0 := (generatedRoot.facts ctx hbody).c0
  obtain ⟨tw, w0, hT, hT'⟩ := F0.h0_1 0
  simp only [Prod.mk.injEq] at hT'
  rw [← hT'.1, ← hT'.2.1] at hT
  have C0 := (parallel_generatedRoot_58.facts c hc).c0
  have C9 := (parallel_generatedRoot_58.facts c hc).c9
  have e22 : parallel_generatedRoot_58.w_22_0 c = generatedRoot.w_0_0 ctx 0 := by
    rw [familyGetStatic_eq (k := 0) (by norm_num) C0.h22_0]
    show c.inputs.2.2.2.2.2.2.1 0 = _
    rw [hcin]
  have e24 : parallel_generatedRoot_58.w_24_0 c = generatedRoot.w_0_1 ctx 0 := by
    rw [familyGetStatic_eq (k := 0) (by norm_num) C0.h24_0]
    show c.inputs.2.2.2.2.2.2.2.1 0 = _
    rw [hcin]
  have h164 := C9.h164_0
  rw [e22, e24] at h164
  obtain ⟨hBP, ⟨Pd, hPd, hb⟩⟩ := RefreshTopProof.Gen.preimage_sampled_gen hT h164
  refine ⟨Pd, hPd, hb, fun a ↦ ?_⟩
  have hrow := congrFun (congrFun hBP a)
  funext r k
  rw [Subsingleton.elim r 0, Subsingleton.elim k 0]
  have h := hrow 0
  rw [C9.h163_0 a 0] at h
  simp only [Matrix.mul_apply, anchorRow] at h ⊢
  rw [h]
  fin_cases a
  · simp [parallel_generatedRoot_58.w_159_0, parallel_generatedRoot_58.w_75_0,
      parallel_generatedRoot_58.w_158_0, matrixAdd, matrixMul, Matrix.mul_apply]
  · simp [parallel_generatedRoot_58.w_162_0, parallel_generatedRoot_58.w_160_0,
      parallel_generatedRoot_58.w_161_0, matrixAdd, matrixMul, Matrix.mul_apply]

end Stage_obfuscate

namespace LHProof

open Mxx.Primitives MxxRuntime MxxExponentLut

/-- A packed family member: member `x S + off` of the packed family is member `off` of chunk
`x`. -/
theorem pack_member {α : Type} [Zero α] {S : Nat} {f : Fin 2 → Fin S → α} {o : Fin (2 * S) → α}
    (hpk : ∀ m : Fin (2 * S), ∃ (w4 : Fin S → α) (w6 : α), (S : Int) ≠ 0 ∧
      0 ≤ ((m : Nat) : Int) / S ∧ ((m : Nat) : Int) / S < 2 ∧
      familyGetDynamic f (((m : Nat) : Int) / S) w4 ∧ (S : Int) ≠ 0 ∧
      0 ≤ ((m : Nat) : Int) % S ∧ ((m : Nat) : Int) % S < S ∧
      familyGetDynamic w4 (((m : Nat) : Int) % S) w6 ∧ o m = w6)
    (x : Fin 2) {off : Int} (h0 : 0 ≤ off) (h1 : off < S) :
    familyAtInt o (Int.ofNat x * S + off) = familyAtInt (f x) off := by
  have hS : 0 < S := by omega
  have hx := x.isLt
  obtain ⟨o, rfl⟩ : ∃ o : Nat, off = (o : Int) := ⟨off.toNat, by omega⟩
  have ho : o < S := by omega
  have hlt : x.val * S + o < 2 * S := by nlinarith
  have hdiv : (x.val * S + o) / S = x.val := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ hS, Nat.div_eq_of_lt ho, zero_add]
  have hmod : (x.val * S + o) % S = o := by
    rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt ho]
  have hz : Int.ofNat x * S + (o : Int) = ((x.val * S + o : Nat) : Int) := by
    push_cast
    simp only [Int.ofNat_eq_natCast]
  rw [hz, familyAtInt, dif_pos ⟨by omega, by simp; omega⟩, familyAtInt,
    dif_pos ⟨by omega, by simp; omega⟩]
  obtain ⟨w4, w6, -, -, -, h1', -, -, -, h2', hom⟩ := hpk ⟨_, hlt⟩
  obtain ⟨p, hp, rfl⟩ := h1'
  obtain ⟨r, hr, rfl⟩ := h2'
  have hp' : p = x := by
    apply Fin.ext
    have : ((x.val * S + o : Nat) : Int) / (S : Int) = ((x.val : Nat) : Int) := by
      rw [← Int.natCast_div, hdiv]
    simp only [Fin.val_mk] at hp
    omega
  have hr' : r = ⟨o, ho⟩ := by
    apply Fin.ext
    have : ((x.val * S + o : Nat) : Int) % (S : Int) = ((o : Nat) : Int) := by
      rw [← Int.natCast_mod, hmod]
    simp only [Fin.val_mk] at hr
    simp only [Fin.val_mk]
    omega
  simp only [Int.toNat_natCast]
  rw [hom, hp', hr']

/-- `pack_member` with the chunk size as an integer literal. -/
theorem pack_member' {α : Type} [Zero α] {S : Nat} {s : Int} (hs : (S : Int) = s)
    {f : Fin 2 → Fin S → α} {o : Fin (2 * S) → α}
    (hpk : ∀ m : Fin (2 * S), ∃ (w4 : Fin S → α) (w6 : α), (S : Int) ≠ 0 ∧
      0 ≤ ((m : Nat) : Int) / S ∧ ((m : Nat) : Int) / S < 2 ∧
      familyGetDynamic f (((m : Nat) : Int) / S) w4 ∧ (S : Int) ≠ 0 ∧
      0 ≤ ((m : Nat) : Int) % S ∧ ((m : Nat) : Int) % S < S ∧
      familyGetDynamic w4 (((m : Nat) : Int) % S) w6 ∧ o m = w6)
    (x : Fin 2) {off : Int} (h0 : 0 ≤ off) (h1 : off < S) :
    familyAtInt o (Int.ofNat x * s + off) = familyAtInt (f x) off := by
  rw [← hs]
  exact pack_member hpk x h0 h1

/-- **The last step's keys agree in a run**: the transition LUT's key and the decoder smudge's
accumulated keys of the evaluation are the obfuscation's of the evaluator's chunk. -/
theorem agree_last_run {model : HashModel} {external : GeneratedClaim.ExternalInputs}
    {execution : GeneratedClaim.Execution}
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
        Stage_obfuscate.generatedRoot.w_57_0 octx, ())) :
    (Stage_evaluate.luttotal_generatedRoot_226.key (evalCtx (model := model) external execution witness) Backend.layout0 layout0_digits) = ![![(Stage_obfuscate.parallel_generatedRoot_58.w_70_0 c), (Stage_obfuscate.parallel_generatedRoot_58.w_70_1 c)], ![(Stage_obfuscate.parallel_generatedRoot_58.w_70_2 c), (Stage_obfuscate.parallel_generatedRoot_58.w_70_3 c)]] ∧
    ![![(Stage_evaluate.generatedRoot.w_451_0 (evalCtx (model := model) external execution witness)), (Stage_evaluate.generatedRoot.w_451_1 (evalCtx (model := model) external execution witness))], ![(Stage_evaluate.generatedRoot.w_451_2 (evalCtx (model := model) external execution witness)), (Stage_evaluate.generatedRoot.w_451_3 (evalCtx (model := model) external execution witness))]] = ![![(Stage_obfuscate.parallel_generatedRoot_58.w_152_0 c), (Stage_obfuscate.parallel_generatedRoot_58.w_152_1 c)], ![(Stage_obfuscate.parallel_generatedRoot_58.w_152_2 c), (Stage_obfuscate.parallel_generatedRoot_58.w_152_3 c)]] := by
  have OF := Stage_obfuscate.generatedRoot.facts octx hob
  have hout := OF.c5.hout
  have hco := (Stage_obfuscate.parallel_generatedRoot_58.facts c hc).c9.hout
  simp only [Stage_obfuscate.parallel_generatedRoot_58.outs, Prod.mk.injEq] at hco
  have EF := Stage_evaluate.generatedRoot.facts (evalCtx (model := model) external execution witness) hbody
  have hxb : familyAtInt external.input_22 1 = Int.ofNat x := by
    have h := familyGetDynamic_at EF.c0.h82_0
    rw [hx] at h
    exact h.symm
  have loopconst : Stage_evaluate.generatedRoot.w_105_1 (evalCtx (model := model) external execution witness) =
      Stage_obfuscate.parallel_generatedRoot_58.w_33_1 c := by
    have h105 := iterRuns_one EF.c0.h105_1
    have h33 := iterRuns_one' (Stage_obfuscate.parallel_generatedRoot_58.facts c hc).c0.h33_1
    simp only [Stage_evaluate.sequential_generatedRoot_105, Stage_evaluate.sequential_generatedRoot_105.constraints_0,
      Stage_obfuscate.sequential_parallel_generatedRoot_58_33,
      Stage_obfuscate.sequential_parallel_generatedRoot_58_33.constraints_0, Prod.mk.injEq] at h105 h33
    rw [h105.2.1, h33.2.1]
    simp [Stage_evaluate.generatedRoot.w_103_0, Stage_evaluate.generatedRoot.w_102_0, Stage_evaluate.generatedRoot.w_104_0,
      Stage_obfuscate.parallel_generatedRoot_58.w_30_0, Stage_obfuscate.parallel_generatedRoot_58.w_31_0,
      Stage_obfuscate.parallel_generatedRoot_58.w_32_0]
  have eE16 : (evalInputs external execution).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 = external.input_22 := rfl
  have eE21 : (evalInputs external execution).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 = external.input_4 := rfl
  have eE79 : (evalInputs external execution).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 = external.input_2 := rfl
  have eE86 : (evalInputs external execution).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 = external.input_19 := rfl
  have eE87 : (evalInputs external execution).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 = external.input_18 := rfl
  have eE75 : (evalInputs external execution).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 = Stage_obfuscate.generatedRoot.w_60_0 octx := by
    simp only [evalInputs, hout, Stage_obfuscate.generatedRoot.outs]
  have eE76 : (evalInputs external execution).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 = Stage_obfuscate.generatedRoot.w_62_0 octx := by
    simp only [evalInputs, hout, Stage_obfuscate.generatedRoot.outs]
  have eE77 : (evalInputs external execution).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 = Stage_obfuscate.generatedRoot.w_64_0 octx := by
    simp only [evalInputs, hout, Stage_obfuscate.generatedRoot.outs]
  have eE78 : (evalInputs external execution).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 = Stage_obfuscate.generatedRoot.w_66_0 octx := by
    simp only [evalInputs, hout, Stage_obfuscate.generatedRoot.outs]
  have eE80 : (evalInputs external execution).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 = Stage_obfuscate.generatedRoot.w_76_0 octx := by
    simp only [evalInputs, hout, Stage_obfuscate.generatedRoot.outs]
  have eE81 : (evalInputs external execution).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 = Stage_obfuscate.generatedRoot.w_78_0 octx := by
    simp only [evalInputs, hout, Stage_obfuscate.generatedRoot.outs]
  have eE82 : (evalInputs external execution).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 = Stage_obfuscate.generatedRoot.w_68_0 octx := by
    simp only [evalInputs, hout, Stage_obfuscate.generatedRoot.outs]
  have eE83 : (evalInputs external execution).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 = Stage_obfuscate.generatedRoot.w_70_0 octx := by
    simp only [evalInputs, hout, Stage_obfuscate.generatedRoot.outs]
  have eE84 : (evalInputs external execution).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 = Stage_obfuscate.generatedRoot.w_72_0 octx := by
    simp only [evalInputs, hout, Stage_obfuscate.generatedRoot.outs]
  have eE85 : (evalInputs external execution).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 = Stage_obfuscate.generatedRoot.w_74_0 octx := by
    simp only [evalInputs, hout, Stage_obfuscate.generatedRoot.outs]
  have eE88 : (evalInputs external execution).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 = Stage_obfuscate.generatedRoot.w_80_0 octx := by
    simp only [evalInputs, hout, Stage_obfuscate.generatedRoot.outs]
  have eE89 : (evalInputs external execution).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 = Stage_obfuscate.generatedRoot.w_82_0 octx := by
    simp only [evalInputs, hout, Stage_obfuscate.generatedRoot.outs]
  have eE90 : (evalInputs external execution).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 = Stage_obfuscate.generatedRoot.w_84_0 octx := by
    simp only [evalInputs, hout, Stage_obfuscate.generatedRoot.outs]
  have eE91 : (evalInputs external execution).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 = Stage_obfuscate.generatedRoot.w_86_0 octx := by
    simp only [evalInputs, hout, Stage_obfuscate.generatedRoot.outs]
  have eO8 : c.inputs.2.2.2.2.2.2.2.2.1 = external.input_4 := by
    rw [hcin]
    show octx.inputs.1 = _
    rw [hin]
  have eO0 : c.inputs.1 = external.input_2 := by
    rw [hcin]
    show octx.inputs.2.2.2.2.1 = _
    rw [hin]
  have eO9 : c.inputs.2.2.2.2.2.2.2.2.2.1 = external.input_19 := by
    rw [hcin]
    show octx.inputs.2.2.2.2.2.2.2.2.2.1 = _
    rw [hin]
  have eO10 : c.inputs.2.2.2.2.2.2.2.2.2.2.1 = external.input_18 := by
    rw [hcin]
    show octx.inputs.2.2.2.2.2.2.2.2.2.2.1 = _
    rw [hin]
  have eC0 : Stage_obfuscate.parallel_generatedRoot_58.w_5_0 c = Stage_obfuscate.generatedRoot.w_58_0 octx x := (hco.1).symm
  have eC1 : Stage_obfuscate.parallel_generatedRoot_58.w_5_1 c = Stage_obfuscate.generatedRoot.w_58_1 octx x := (hco.2.1).symm
  have eC2 : Stage_obfuscate.parallel_generatedRoot_58.w_5_2 c = Stage_obfuscate.generatedRoot.w_58_2 octx x := (hco.2.2.1).symm
  have eC3 : Stage_obfuscate.parallel_generatedRoot_58.w_5_3 c = Stage_obfuscate.generatedRoot.w_58_3 octx x := (hco.2.2.2.1).symm
  have eC4 : Stage_obfuscate.parallel_generatedRoot_58.w_6_0 c = Stage_obfuscate.generatedRoot.w_58_4 octx x := (hco.2.2.2.2.1).symm
  have eC5 : Stage_obfuscate.parallel_generatedRoot_58.w_6_1 c = Stage_obfuscate.generatedRoot.w_58_5 octx x := (hco.2.2.2.2.2.1).symm
  have eC6 : Stage_obfuscate.parallel_generatedRoot_58.w_6_2 c = Stage_obfuscate.generatedRoot.w_58_6 octx x := (hco.2.2.2.2.2.2.1).symm
  have eC7 : Stage_obfuscate.parallel_generatedRoot_58.w_6_3 c = Stage_obfuscate.generatedRoot.w_58_7 octx x := (hco.2.2.2.2.2.2.2.1).symm
  have eC8 : Stage_obfuscate.parallel_generatedRoot_58.w_11_2 c = Stage_obfuscate.generatedRoot.w_58_8 octx x := (hco.2.2.2.2.2.2.2.2.1).symm
  have eC9 : Stage_obfuscate.parallel_generatedRoot_58.w_11_3 c = Stage_obfuscate.generatedRoot.w_58_9 octx x := (hco.2.2.2.2.2.2.2.2.2.1).symm
  have eC10 : Stage_obfuscate.parallel_generatedRoot_58.w_16_2 c = Stage_obfuscate.generatedRoot.w_58_10 octx x := (hco.2.2.2.2.2.2.2.2.2.2.1).symm
  have eC11 : Stage_obfuscate.parallel_generatedRoot_58.w_16_3 c = Stage_obfuscate.generatedRoot.w_58_11 octx x := (hco.2.2.2.2.2.2.2.2.2.2.2.1).symm
  have eC12 : Stage_obfuscate.parallel_generatedRoot_58.w_20_2 c = Stage_obfuscate.generatedRoot.w_58_12 octx x := (hco.2.2.2.2.2.2.2.2.2.2.2.2.1).symm
  have eC13 : Stage_obfuscate.parallel_generatedRoot_58.w_20_3 c = Stage_obfuscate.generatedRoot.w_58_13 octx x := (hco.2.2.2.2.2.2.2.2.2.2.2.2.2.1).symm
  have hpk25 : ∀ m : Fin (2 * 4), ∃ (w4 : Fin 4 → ExactMatrix Stage_obfuscate.modulus_0 8 1 25)
      (w6 : ExactMatrix Stage_obfuscate.modulus_0 8 1 25), ((4 : Nat) : Int) ≠ 0 ∧
      0 ≤ ((m : Nat) : Int) / ((4 : Nat) : Int) ∧ ((m : Nat) : Int) / ((4 : Nat) : Int) < 2 ∧
      familyGetDynamic (Stage_obfuscate.generatedRoot.w_58_0 octx) (((m : Nat) : Int) / ((4 : Nat) : Int)) w4 ∧ ((4 : Nat) : Int) ≠ 0 ∧
      0 ≤ ((m : Nat) : Int) % ((4 : Nat) : Int) ∧ ((m : Nat) : Int) % ((4 : Nat) : Int) < ((4 : Nat) : Int) ∧
      familyGetDynamic w4 (((m : Nat) : Int) % ((4 : Nat) : Int)) w6 ∧ Stage_obfuscate.generatedRoot.w_60_0 octx m = w6 := by
    intro m
    obtain ⟨w4, w6, hcc⟩ := OF.c1.h60_0 m
    exact ⟨w4, w6, hcc⟩
  have hpk27 : ∀ m : Fin (2 * 4), ∃ (w4 : Fin 4 → ExactMatrix Stage_obfuscate.modulus_0 8 1 25)
      (w6 : ExactMatrix Stage_obfuscate.modulus_0 8 1 25), ((4 : Nat) : Int) ≠ 0 ∧
      0 ≤ ((m : Nat) : Int) / ((4 : Nat) : Int) ∧ ((m : Nat) : Int) / ((4 : Nat) : Int) < 2 ∧
      familyGetDynamic (Stage_obfuscate.generatedRoot.w_58_1 octx) (((m : Nat) : Int) / ((4 : Nat) : Int)) w4 ∧ ((4 : Nat) : Int) ≠ 0 ∧
      0 ≤ ((m : Nat) : Int) % ((4 : Nat) : Int) ∧ ((m : Nat) : Int) % ((4 : Nat) : Int) < ((4 : Nat) : Int) ∧
      familyGetDynamic w4 (((m : Nat) : Int) % ((4 : Nat) : Int)) w6 ∧ Stage_obfuscate.generatedRoot.w_62_0 octx m = w6 := by
    intro m
    obtain ⟨w4, w6, hcc⟩ := OF.c1.h62_0 m
    exact ⟨w4, w6, hcc⟩
  have hpk29 : ∀ m : Fin (2 * 4), ∃ (w4 : Fin 4 → ExactMatrix Stage_obfuscate.modulus_0 8 1 25)
      (w6 : ExactMatrix Stage_obfuscate.modulus_0 8 1 25), ((4 : Nat) : Int) ≠ 0 ∧
      0 ≤ ((m : Nat) : Int) / ((4 : Nat) : Int) ∧ ((m : Nat) : Int) / ((4 : Nat) : Int) < 2 ∧
      familyGetDynamic (Stage_obfuscate.generatedRoot.w_58_2 octx) (((m : Nat) : Int) / ((4 : Nat) : Int)) w4 ∧ ((4 : Nat) : Int) ≠ 0 ∧
      0 ≤ ((m : Nat) : Int) % ((4 : Nat) : Int) ∧ ((m : Nat) : Int) % ((4 : Nat) : Int) < ((4 : Nat) : Int) ∧
      familyGetDynamic w4 (((m : Nat) : Int) % ((4 : Nat) : Int)) w6 ∧ Stage_obfuscate.generatedRoot.w_64_0 octx m = w6 := by
    intro m
    obtain ⟨w4, w6, hcc⟩ := OF.c1.h64_0 m
    exact ⟨w4, w6, hcc⟩
  have hpk31 : ∀ m : Fin (2 * 4), ∃ (w4 : Fin 4 → ExactMatrix Stage_obfuscate.modulus_0 8 1 25)
      (w6 : ExactMatrix Stage_obfuscate.modulus_0 8 1 25), ((4 : Nat) : Int) ≠ 0 ∧
      0 ≤ ((m : Nat) : Int) / ((4 : Nat) : Int) ∧ ((m : Nat) : Int) / ((4 : Nat) : Int) < 2 ∧
      familyGetDynamic (Stage_obfuscate.generatedRoot.w_58_3 octx) (((m : Nat) : Int) / ((4 : Nat) : Int)) w4 ∧ ((4 : Nat) : Int) ≠ 0 ∧
      0 ≤ ((m : Nat) : Int) % ((4 : Nat) : Int) ∧ ((m : Nat) : Int) % ((4 : Nat) : Int) < ((4 : Nat) : Int) ∧
      familyGetDynamic w4 (((m : Nat) : Int) % ((4 : Nat) : Int)) w6 ∧ Stage_obfuscate.generatedRoot.w_66_0 octx m = w6 := by
    intro m
    obtain ⟨w4, w6, hcc⟩ := OF.c2.h66_0 m
    exact ⟨w4, w6, hcc⟩
  have hpk33 : ∀ m : Fin (2 * 8), ∃ (w4 : Fin 8 → ExactMatrix Stage_obfuscate.modulus_0 8 1 25)
      (w6 : ExactMatrix Stage_obfuscate.modulus_0 8 1 25), ((8 : Nat) : Int) ≠ 0 ∧
      0 ≤ ((m : Nat) : Int) / ((8 : Nat) : Int) ∧ ((m : Nat) : Int) / ((8 : Nat) : Int) < 2 ∧
      familyGetDynamic (Stage_obfuscate.generatedRoot.w_58_4 octx) (((m : Nat) : Int) / ((8 : Nat) : Int)) w4 ∧ ((8 : Nat) : Int) ≠ 0 ∧
      0 ≤ ((m : Nat) : Int) % ((8 : Nat) : Int) ∧ ((m : Nat) : Int) % ((8 : Nat) : Int) < ((8 : Nat) : Int) ∧
      familyGetDynamic w4 (((m : Nat) : Int) % ((8 : Nat) : Int)) w6 ∧ Stage_obfuscate.generatedRoot.w_68_0 octx m = w6 := by
    intro m
    obtain ⟨w4, w6, hcc⟩ := OF.c2.h68_0 m
    exact ⟨w4, w6, hcc⟩
  have hpk35 : ∀ m : Fin (2 * 8), ∃ (w4 : Fin 8 → ExactMatrix Stage_obfuscate.modulus_0 8 1 25)
      (w6 : ExactMatrix Stage_obfuscate.modulus_0 8 1 25), ((8 : Nat) : Int) ≠ 0 ∧
      0 ≤ ((m : Nat) : Int) / ((8 : Nat) : Int) ∧ ((m : Nat) : Int) / ((8 : Nat) : Int) < 2 ∧
      familyGetDynamic (Stage_obfuscate.generatedRoot.w_58_5 octx) (((m : Nat) : Int) / ((8 : Nat) : Int)) w4 ∧ ((8 : Nat) : Int) ≠ 0 ∧
      0 ≤ ((m : Nat) : Int) % ((8 : Nat) : Int) ∧ ((m : Nat) : Int) % ((8 : Nat) : Int) < ((8 : Nat) : Int) ∧
      familyGetDynamic w4 (((m : Nat) : Int) % ((8 : Nat) : Int)) w6 ∧ Stage_obfuscate.generatedRoot.w_70_0 octx m = w6 := by
    intro m
    obtain ⟨w4, w6, hcc⟩ := OF.c2.h70_0 m
    exact ⟨w4, w6, hcc⟩
  have hpk37 : ∀ m : Fin (2 * 8), ∃ (w4 : Fin 8 → ExactMatrix Stage_obfuscate.modulus_0 8 1 25)
      (w6 : ExactMatrix Stage_obfuscate.modulus_0 8 1 25), ((8 : Nat) : Int) ≠ 0 ∧
      0 ≤ ((m : Nat) : Int) / ((8 : Nat) : Int) ∧ ((m : Nat) : Int) / ((8 : Nat) : Int) < 2 ∧
      familyGetDynamic (Stage_obfuscate.generatedRoot.w_58_6 octx) (((m : Nat) : Int) / ((8 : Nat) : Int)) w4 ∧ ((8 : Nat) : Int) ≠ 0 ∧
      0 ≤ ((m : Nat) : Int) % ((8 : Nat) : Int) ∧ ((m : Nat) : Int) % ((8 : Nat) : Int) < ((8 : Nat) : Int) ∧
      familyGetDynamic w4 (((m : Nat) : Int) % ((8 : Nat) : Int)) w6 ∧ Stage_obfuscate.generatedRoot.w_72_0 octx m = w6 := by
    intro m
    obtain ⟨w4, w6, hcc⟩ := OF.c2.h72_0 m
    exact ⟨w4, w6, hcc⟩
  have hpk39 : ∀ m : Fin (2 * 8), ∃ (w4 : Fin 8 → ExactMatrix Stage_obfuscate.modulus_0 8 1 25)
      (w6 : ExactMatrix Stage_obfuscate.modulus_0 8 1 25), ((8 : Nat) : Int) ≠ 0 ∧
      0 ≤ ((m : Nat) : Int) / ((8 : Nat) : Int) ∧ ((m : Nat) : Int) / ((8 : Nat) : Int) < 2 ∧
      familyGetDynamic (Stage_obfuscate.generatedRoot.w_58_7 octx) (((m : Nat) : Int) / ((8 : Nat) : Int)) w4 ∧ ((8 : Nat) : Int) ≠ 0 ∧
      0 ≤ ((m : Nat) : Int) % ((8 : Nat) : Int) ∧ ((m : Nat) : Int) % ((8 : Nat) : Int) < ((8 : Nat) : Int) ∧
      familyGetDynamic w4 (((m : Nat) : Int) % ((8 : Nat) : Int)) w6 ∧ Stage_obfuscate.generatedRoot.w_74_0 octx m = w6 := by
    intro m
    obtain ⟨w4, w6, hcc⟩ := OF.c2.h74_0 m
    exact ⟨w4, w6, hcc⟩
  have hpk41 : ∀ m : Fin (2 * 1), ∃ (w4 : Fin 1 → ExactMatrix Stage_obfuscate.modulus_0 8 1 25)
      (w6 : ExactMatrix Stage_obfuscate.modulus_0 8 1 25), ((1 : Nat) : Int) ≠ 0 ∧
      0 ≤ ((m : Nat) : Int) / ((1 : Nat) : Int) ∧ ((m : Nat) : Int) / ((1 : Nat) : Int) < 2 ∧
      familyGetDynamic (Stage_obfuscate.generatedRoot.w_58_8 octx) (((m : Nat) : Int) / ((1 : Nat) : Int)) w4 ∧ ((1 : Nat) : Int) ≠ 0 ∧
      0 ≤ ((m : Nat) : Int) % ((1 : Nat) : Int) ∧ ((m : Nat) : Int) % ((1 : Nat) : Int) < ((1 : Nat) : Int) ∧
      familyGetDynamic w4 (((m : Nat) : Int) % ((1 : Nat) : Int)) w6 ∧ Stage_obfuscate.generatedRoot.w_76_0 octx m = w6 := by
    intro m
    obtain ⟨w4, w6, hcc⟩ := OF.c2.h76_0 m
    exact ⟨w4, w6, hcc⟩
  have hpk43 : ∀ m : Fin (2 * 1), ∃ (w4 : Fin 1 → ExactMatrix Stage_obfuscate.modulus_0 8 1 25)
      (w6 : ExactMatrix Stage_obfuscate.modulus_0 8 1 25), ((1 : Nat) : Int) ≠ 0 ∧
      0 ≤ ((m : Nat) : Int) / ((1 : Nat) : Int) ∧ ((m : Nat) : Int) / ((1 : Nat) : Int) < 2 ∧
      familyGetDynamic (Stage_obfuscate.generatedRoot.w_58_9 octx) (((m : Nat) : Int) / ((1 : Nat) : Int)) w4 ∧ ((1 : Nat) : Int) ≠ 0 ∧
      0 ≤ ((m : Nat) : Int) % ((1 : Nat) : Int) ∧ ((m : Nat) : Int) % ((1 : Nat) : Int) < ((1 : Nat) : Int) ∧
      familyGetDynamic w4 (((m : Nat) : Int) % ((1 : Nat) : Int)) w6 ∧ Stage_obfuscate.generatedRoot.w_78_0 octx m = w6 := by
    intro m
    obtain ⟨w4, w6, hcc⟩ := OF.c2.h78_0 m
    exact ⟨w4, w6, hcc⟩
  have hpk45 : ∀ m : Fin (2 * 16), ∃ (w4 : Fin 16 → ExactMatrix Stage_obfuscate.modulus_0 8 1 25)
      (w6 : ExactMatrix Stage_obfuscate.modulus_0 8 1 25), ((16 : Nat) : Int) ≠ 0 ∧
      0 ≤ ((m : Nat) : Int) / ((16 : Nat) : Int) ∧ ((m : Nat) : Int) / ((16 : Nat) : Int) < 2 ∧
      familyGetDynamic (Stage_obfuscate.generatedRoot.w_58_10 octx) (((m : Nat) : Int) / ((16 : Nat) : Int)) w4 ∧ ((16 : Nat) : Int) ≠ 0 ∧
      0 ≤ ((m : Nat) : Int) % ((16 : Nat) : Int) ∧ ((m : Nat) : Int) % ((16 : Nat) : Int) < ((16 : Nat) : Int) ∧
      familyGetDynamic w4 (((m : Nat) : Int) % ((16 : Nat) : Int)) w6 ∧ Stage_obfuscate.generatedRoot.w_80_0 octx m = w6 := by
    intro m
    obtain ⟨w4, w6, hcc⟩ := OF.c2.h80_0 m
    exact ⟨w4, w6, hcc⟩
  have hpk47 : ∀ m : Fin (2 * 16), ∃ (w4 : Fin 16 → ExactMatrix Stage_obfuscate.modulus_0 8 1 25)
      (w6 : ExactMatrix Stage_obfuscate.modulus_0 8 1 25), ((16 : Nat) : Int) ≠ 0 ∧
      0 ≤ ((m : Nat) : Int) / ((16 : Nat) : Int) ∧ ((m : Nat) : Int) / ((16 : Nat) : Int) < 2 ∧
      familyGetDynamic (Stage_obfuscate.generatedRoot.w_58_11 octx) (((m : Nat) : Int) / ((16 : Nat) : Int)) w4 ∧ ((16 : Nat) : Int) ≠ 0 ∧
      0 ≤ ((m : Nat) : Int) % ((16 : Nat) : Int) ∧ ((m : Nat) : Int) % ((16 : Nat) : Int) < ((16 : Nat) : Int) ∧
      familyGetDynamic w4 (((m : Nat) : Int) % ((16 : Nat) : Int)) w6 ∧ Stage_obfuscate.generatedRoot.w_82_0 octx m = w6 := by
    intro m
    obtain ⟨w4, w6, hcc⟩ := OF.c2.h82_0 m
    exact ⟨w4, w6, hcc⟩
  have hpk49 : ∀ m : Fin (2 * 16), ∃ (w4 : Fin 16 → ExactMatrix Stage_obfuscate.modulus_0 8 1 25)
      (w6 : ExactMatrix Stage_obfuscate.modulus_0 8 1 25), ((16 : Nat) : Int) ≠ 0 ∧
      0 ≤ ((m : Nat) : Int) / ((16 : Nat) : Int) ∧ ((m : Nat) : Int) / ((16 : Nat) : Int) < 2 ∧
      familyGetDynamic (Stage_obfuscate.generatedRoot.w_58_12 octx) (((m : Nat) : Int) / ((16 : Nat) : Int)) w4 ∧ ((16 : Nat) : Int) ≠ 0 ∧
      0 ≤ ((m : Nat) : Int) % ((16 : Nat) : Int) ∧ ((m : Nat) : Int) % ((16 : Nat) : Int) < ((16 : Nat) : Int) ∧
      familyGetDynamic w4 (((m : Nat) : Int) % ((16 : Nat) : Int)) w6 ∧ Stage_obfuscate.generatedRoot.w_84_0 octx m = w6 := by
    intro m
    obtain ⟨w4, w6, hcc⟩ := OF.c2.h84_0 m
    exact ⟨w4, w6, hcc⟩
  have hpk51 : ∀ m : Fin (2 * 16), ∃ (w4 : Fin 16 → ExactMatrix Stage_obfuscate.modulus_0 8 1 25)
      (w6 : ExactMatrix Stage_obfuscate.modulus_0 8 1 25), ((16 : Nat) : Int) ≠ 0 ∧
      0 ≤ ((m : Nat) : Int) / ((16 : Nat) : Int) ∧ ((m : Nat) : Int) / ((16 : Nat) : Int) < 2 ∧
      familyGetDynamic (Stage_obfuscate.generatedRoot.w_58_13 octx) (((m : Nat) : Int) / ((16 : Nat) : Int)) w4 ∧ ((16 : Nat) : Int) ≠ 0 ∧
      0 ≤ ((m : Nat) : Int) % ((16 : Nat) : Int) ∧ ((m : Nat) : Int) % ((16 : Nat) : Int) < ((16 : Nat) : Int) ∧
      familyGetDynamic w4 (((m : Nat) : Int) % ((16 : Nat) : Int)) w6 ∧ Stage_obfuscate.generatedRoot.w_86_0 octx m = w6 := by
    intro m
    obtain ⟨w4, w6, hcc⟩ := OF.c2.h86_0 m
    exact ⟨w4, w6, hcc⟩
  refine agree_generatedRoot__parallel_generatedRoot_23 (evalCtx (model := model) external execution witness) c hbody hc backend_layout layout0_digits
    ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_
  · simp only [eE21, eO8]; all_goals rfl
  · simp only [eE16, hxb]; all_goals rfl
  · exact loopconst
  · simp only [eE79, eO0]; all_goals rfl
  · simp only [eE16, hxb]; all_goals rfl
  · simp only [eE16, eE80, eC8, hxb]; rw [pack_member' (S := 1) (s := 1) rfl hpk41 x (by decide) (by decide)]; all_goals rfl
  · simp only [eE16, eE81, eC9, hxb]; rw [pack_member' (S := 1) (s := 1) rfl hpk43 x (by decide) (by decide)]; all_goals rfl
  · intro i hi; simp only [eE16, eE75, eE76, eC0, eC1, hxb]; rw [pack_member' (S := 4) (s := 4) rfl hpk25 x (by interval_cases i <;> decide) (by interval_cases i <;> decide)]; rw [pack_member' (S := 4) (s := 4) rfl hpk27 x (by interval_cases i <;> decide) (by interval_cases i <;> decide)]; all_goals rfl
  · intro i hi; simp only [eE16, eE77, eE78, eC2, eC3, hxb]; rw [pack_member' (S := 4) (s := 4) rfl hpk29 x (by interval_cases i <;> decide) (by interval_cases i <;> decide)]; rw [pack_member' (S := 4) (s := 4) rfl hpk31 x (by interval_cases i <;> decide) (by interval_cases i <;> decide)]; all_goals rfl
  · simp only [eE16, eE87, eO10, hxb]; all_goals rfl
  · simp only [eE16, eE88, eC10, hxb]; rw [pack_member' (S := 16) (s := 16) rfl hpk45 x (by decide) (by decide)]; all_goals rfl
  · simp only [eE16, eE89, eC11, hxb]; rw [pack_member' (S := 16) (s := 16) rfl hpk47 x (by decide) (by decide)]; all_goals rfl
  · intro i hi; simp only [eE16, eE87, eO10, hxb]; all_goals rfl
  · intro i hi; simp only [eE16, eE88, eC10, hxb]; rw [pack_member' (S := 16) (s := 16) rfl hpk45 x (by interval_cases i <;> decide) (by interval_cases i <;> decide)]; all_goals rfl
  · intro i hi; simp only [eE16, eE89, eC11, hxb]; rw [pack_member' (S := 16) (s := 16) rfl hpk47 x (by interval_cases i <;> decide) (by interval_cases i <;> decide)]; all_goals rfl
  · simp only [eE16, eE86, eO9, hxb]; all_goals rfl
  · simp only [eE16, eE90, eC12, hxb]; rw [pack_member' (S := 16) (s := 16) rfl hpk49 x (by decide) (by decide)]; all_goals rfl
  · simp only [eE16, eE91, eC13, hxb]; rw [pack_member' (S := 16) (s := 16) rfl hpk51 x (by decide) (by decide)]; all_goals rfl
  · intro i hi; simp only [eE16, eE86, eO9, hxb]; all_goals rfl
  · intro i hi; simp only [eE16, eE90, eC12, hxb]; rw [pack_member' (S := 16) (s := 16) rfl hpk49 x (by interval_cases i <;> decide) (by interval_cases i <;> decide)]; all_goals rfl
  · intro i hi; simp only [eE16, eE91, eC13, hxb]; rw [pack_member' (S := 16) (s := 16) rfl hpk51 x (by interval_cases i <;> decide) (by interval_cases i <;> decide)]; all_goals rfl
  · intro i hi; simp only [eE16, eE82, eE83, eC4, eC5, hxb]; rw [pack_member' (S := 8) (s := 8) rfl hpk33 x (by interval_cases i <;> decide) (by interval_cases i <;> decide)]; rw [pack_member' (S := 8) (s := 8) rfl hpk35 x (by interval_cases i <;> decide) (by interval_cases i <;> decide)]; all_goals rfl
  · intro i hi; simp only [eE16, eE84, eE85, eC6, eC7, hxb]; rw [pack_member' (S := 8) (s := 8) rfl hpk37 x (by interval_cases i <;> decide) (by interval_cases i <;> decide)]; rw [pack_member' (S := 8) (s := 8) rfl hpk39 x (by interval_cases i <;> decide) (by interval_cases i <;> decide)]; all_goals rfl
  · intro i hi; simp only [eE16, eE87, eO10, hxb]; all_goals rfl
  · intro i hi; simp only [eE16, eE88, eC10, hxb]; rw [pack_member' (S := 16) (s := 16) rfl hpk45 x (by interval_cases i <;> decide) (by interval_cases i <;> decide)]; all_goals rfl
  · intro i hi; simp only [eE16, eE89, eC11, hxb]; rw [pack_member' (S := 16) (s := 16) rfl hpk47 x (by interval_cases i <;> decide) (by interval_cases i <;> decide)]; all_goals rfl
  · intro i hi j hj; simp only [eE16, eE87, eO10, hxb]; all_goals rfl
  · simp only [eE16, hxb]; all_goals rfl
  · intro i hi j hj; simp only [eE16, eE88, eC10, hxb]; rw [pack_member' (S := 16) (s := 16) rfl hpk45 x (by interval_cases i <;> interval_cases j <;> decide) (by interval_cases i <;> interval_cases j <;> decide)]; all_goals rfl
  · intro i hi j hj; simp only [eE16, eE89, eC11, hxb]; rw [pack_member' (S := 16) (s := 16) rfl hpk47 x (by interval_cases i <;> interval_cases j <;> decide) (by interval_cases i <;> interval_cases j <;> decide)]; all_goals rfl
  · intro i hi; simp only [eE16, eE86, eO9, hxb]; all_goals rfl
  · intro i hi; simp only [eE16, eE90, eC12, hxb]; rw [pack_member' (S := 16) (s := 16) rfl hpk49 x (by interval_cases i <;> decide) (by interval_cases i <;> decide)]; all_goals rfl
  · intro i hi; simp only [eE16, eE91, eC13, hxb]; rw [pack_member' (S := 16) (s := 16) rfl hpk51 x (by interval_cases i <;> decide) (by interval_cases i <;> decide)]; all_goals rfl
  · intro i hi j hj; simp only [eE16, eE86, eO9, hxb]; all_goals rfl
  · intro i hi j hj; simp only [eE16, eE90, eC12, hxb]; rw [pack_member' (S := 16) (s := 16) rfl hpk49 x (by interval_cases i <;> interval_cases j <;> decide) (by interval_cases i <;> interval_cases j <;> decide)]; all_goals rfl
  · intro i hi j hj; simp only [eE16, eE91, eC13, hxb]; rw [pack_member' (S := 16) (s := 16) rfl hpk51 x (by interval_cases i <;> interval_cases j <;> decide) (by interval_cases i <;> interval_cases j <;> decide)]; all_goals rfl
  · intro j hj; simp only [eE16, eE82, eE83, eC4, eC5, hxb]; rw [pack_member' (S := 8) (s := 8) rfl hpk33 x (by interval_cases j <;> decide) (by interval_cases j <;> decide)]; rw [pack_member' (S := 8) (s := 8) rfl hpk35 x (by interval_cases j <;> decide) (by interval_cases j <;> decide)]; all_goals rfl
  · intro j hj; simp only [eE16, eE84, eE85, eC6, eC7, hxb]; rw [pack_member' (S := 8) (s := 8) rfl hpk37 x (by interval_cases j <;> decide) (by interval_cases j <;> decide)]; rw [pack_member' (S := 8) (s := 8) rfl hpk39 x (by interval_cases j <;> decide) (by interval_cases j <;> decide)]; all_goals rfl

end LHProof
