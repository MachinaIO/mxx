import LHBridgeLast
import LHKeysLast
import LHLastInput
import ExponentFunctional
import ExponentPublic

/-!
# Key agreement of the last step

The evaluation's keys of the last step and the obfuscation's key-only computation of chunk `x`
are the same canonical terms (`_key` theorems of `LHSitesLast` and `LHKeysLast`) of the same
operands: hash samples of the same root hash key, the published RHS and switching ciphertexts,
and the evaluator's chunk bit.
-/

set_option maxHeartbeats 4000000
set_option autoImplicit false

namespace Stage_obfuscate

open Mxx.Primitives MxxRuntime

/-- The obfuscation's context of the last step's chunk `x`. -/
theorem chunk_ctx {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} (ctx : generatedRoot.Ctx backend hashModel params)
    {outputs : (generatedRoot.OutputType)}
    (hbody : generatedRoot.body backend hashModel params ctx.inputs outputs ctx.witness)
    (x : Fin 2) : ∃ c : parallel_generatedRoot_58.Ctx backend hashModel params x,
      parallel_generatedRoot_58.body backend hashModel params x c.inputs
        (generatedRoot.w_58_0 ctx x, generatedRoot.w_58_1 ctx x, generatedRoot.w_58_2 ctx x,
          generatedRoot.w_58_3 ctx x, generatedRoot.w_58_4 ctx x, generatedRoot.w_58_5 ctx x,
          generatedRoot.w_58_6 ctx x, generatedRoot.w_58_7 ctx x, generatedRoot.w_58_8 ctx x,
          generatedRoot.w_58_9 ctx x, generatedRoot.w_58_10 ctx x, generatedRoot.w_58_11 ctx x,
          generatedRoot.w_58_12 ctx x, generatedRoot.w_58_13 ctx x, generatedRoot.w_58_14 ctx x, ())
        c.witness ∧
      c.inputs = (generatedRoot.w_51_0 ctx, generatedRoot.w_38_0 ctx, generatedRoot.w_52_0 ctx,
        generatedRoot.w_53_0 ctx, generatedRoot.w_54_0 ctx, generatedRoot.w_55_0 ctx,
        generatedRoot.w_0_0 ctx, generatedRoot.w_0_1 ctx, generatedRoot.w_1_0 ctx,
        generatedRoot.w_56_0 ctx, generatedRoot.w_57_0 ctx, ()) := by
  obtain ⟨w, hb⟩ := (generatedRoot.facts ctx hbody).c1.h58_14 x
  exact ⟨⟨_, w⟩, hb, rfl⟩

end Stage_obfuscate

namespace LHProof

open Mxx.Primitives MxxRuntime MxxExponentLut

theorem backend_layout_obf :
    Backend.backend.regularLayout Stage_obfuscate.modulus_0 8 = some Backend.layout0 := by
  simp [Backend.backend, Stage_obfuscate.modulus_0]

section Run

variable {model : HashModel} {external : GeneratedClaim.ExternalInputs}
  {execution : GeneratedClaim.Execution}
  (octx : Stage_obfuscate.generatedRoot.Ctx Backend.backend model GeneratedClaim.stage_0_params)
  (hin : octx.inputs = obfInputs external execution)
  (hob : Stage_obfuscate.generatedRoot.body Backend.backend model GeneratedClaim.stage_0_params
    octx.inputs execution.«stage_0» octx.witness)
  (witness : Stage_evaluate.generatedRoot.Witness)
  (hbody : Stage_evaluate.generatedRoot.body Backend.backend model GeneratedClaim.stage_1_params
    (evalInputs external execution) execution.«stage_1» witness)
  (x : Fin 2)
  (hx : Stage_evaluate.generatedRoot.w_82_0 (evalCtx (model := model) external execution witness)
    = ((x.val : Nat) : Int))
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
  (hcin : c.inputs = (Stage_obfuscate.generatedRoot.w_51_0 octx,
      Stage_obfuscate.generatedRoot.w_38_0 octx,
      Stage_obfuscate.generatedRoot.w_52_0 octx, Stage_obfuscate.generatedRoot.w_53_0 octx,
      Stage_obfuscate.generatedRoot.w_54_0 octx, Stage_obfuscate.generatedRoot.w_55_0 octx,
      Stage_obfuscate.generatedRoot.w_0_0 octx, Stage_obfuscate.generatedRoot.w_0_1 octx,
      Stage_obfuscate.generatedRoot.w_1_0 octx, Stage_obfuscate.generatedRoot.w_56_0 octx,
      Stage_obfuscate.generatedRoot.w_57_0 octx, ()))

local notation "ectx" => evalCtx (model := model) external execution witness

include hin hcin in
/-- The root hash key of chunk `x` is the evaluation's. -/
theorem seed_eq : Stage_obfuscate.parallel_generatedRoot_58.w_26_0 c =
    Stage_evaluate.generatedRoot.w_26_0 ectx := by
  show c.inputs.2.2.2.2.2.2.2.2.1 = _
  rw [hcin]
  show octx.inputs.1 = _
  rw [hin]
  rfl

include hin hcin in
theorem rhs_seed_eq : Stage_obfuscate.parallel_generatedRoot_58.w_0_0 c =
    Stage_evaluate.generatedRoot.w_140_0 ectx := by
  show c.inputs.1 = _
  rw [hcin]
  show octx.inputs.2.2.2.2.1 = _
  rw [hin]
  rfl

include hin hob hbody hx in
/-- The bottom rows of the last step's RHS. -/
theorem eval_bot : Stage_evaluate.site_generatedRoot_185.bot ectx =
    ![Stage_obfuscate.generatedRoot.w_76_0 octx x, Stage_obfuscate.generatedRoot.w_78_0 octx x] := by
  have hout := (Stage_obfuscate.generatedRoot.facts octx hob).c5.hout
  have EF := Stage_evaluate.generatedRoot.facts ectx hbody
  have e142 : Stage_evaluate.generatedRoot.w_142_0 ectx =
      Stage_obfuscate.generatedRoot.w_76_0 octx := by
    simp only [Stage_evaluate.generatedRoot.w_142_0, evalInputs, hout,
      Stage_obfuscate.generatedRoot.outs]
  have e148 : Stage_evaluate.generatedRoot.w_148_0 ectx =
      Stage_obfuscate.generatedRoot.w_78_0 octx := by
    simp only [Stage_evaluate.generatedRoot.w_148_0, evalInputs, hout,
      Stage_obfuscate.generatedRoot.outs]
  have hget : ∀ {f : Fin 2 → ExactMatrix Stage_evaluate.modulus_0 8 1 25}
      {o : ExactMatrix Stage_evaluate.modulus_0 8 1 25},
      familyGetDynamic f (Stage_evaluate.generatedRoot.w_146_0 ectx) o → o = f x := by
    intro f o h
    obtain ⟨p, hp, rfl⟩ := h
    congr 1
    apply Fin.ext
    have : Stage_evaluate.generatedRoot.w_146_0 ectx = ((x.val : Nat) : Int) := by
      rw [← hx]
      simp [Stage_evaluate.generatedRoot.w_146_0, Stage_evaluate.generatedRoot.w_144_0,
        Stage_evaluate.generatedRoot.w_143_0, Stage_evaluate.generatedRoot.w_145_0]
    omega
  simp only [Stage_evaluate.site_generatedRoot_185.bot, hget EF.c1.h147_0, hget EF.c2.h149_0,
    e142, e148]

include hob hc in
theorem obf_bot : ![Stage_obfuscate.parallel_generatedRoot_58.w_54_0 c,
      Stage_obfuscate.parallel_generatedRoot_58.w_55_0 c] =
    ![Stage_obfuscate.generatedRoot.w_76_0 octx x, Stage_obfuscate.generatedRoot.w_78_0 octx x] := by
  have F1 := (Stage_obfuscate.generatedRoot.facts octx hob).c2
  have C1 := (Stage_obfuscate.parallel_generatedRoot_58.facts c hc).c1
  have hout := (Stage_obfuscate.parallel_generatedRoot_58.facts c hc).c9.hout
  simp only [Stage_obfuscate.parallel_generatedRoot_58.outs, Prod.mk.injEq] at hout
  have hpack : ∀ {f : Fin 2 → Fin 1 → ExactMatrix Stage_obfuscate.modulus_0 8 1 25} {one : Int}
      {o : ExactMatrix Stage_obfuscate.modulus_0 8 1 25}, one = 1 →
      (∃ (w4 : Fin 1 → ExactMatrix Stage_obfuscate.modulus_0 8 1 25)
        (w6 : ExactMatrix Stage_obfuscate.modulus_0 8 1 25),
        one ≠ 0 ∧ 0 ≤ ((x.val : Nat) : Int) / one ∧ ((x.val : Nat) : Int) / one < 2 ∧
        familyGetDynamic f (((x.val : Nat) : Int) / one) w4 ∧ one ≠ 0 ∧
        0 ≤ ((x.val : Nat) : Int) % one ∧ ((x.val : Nat) : Int) % one < 1 ∧
        familyGetDynamic w4 (((x.val : Nat) : Int) % one) w6 ∧ o = w6) → o = f x 0 := by
    intro f one o hone h
    obtain ⟨w4, w6, -, -, -, h1, -, -, -, h2, rfl⟩ := h
    subst hone
    simp only [Int.ediv_one, Int.emod_one] at h1 h2
    exact pack_one_eq h1 h2
  have e41 := hpack rfl (F1.h76_0 x)
  have e43 := hpack rfl (F1.h78_0 x)
  dsimp only at e41 e43
  rw [e41, e43, hout.2.2.2.2.2.2.2.2.1, hout.2.2.2.2.2.2.2.2.2.1,
    familyGetStatic_eq (k := 0) (by norm_num) C1.h54_0, familyGetStatic_eq (k := 0) (by norm_num) C1.h55_0]
  rfl

include hbody hx hc in
/-- The evaluator's chunk-bit exponent is the obfuscation's. -/
theorem xbit_eq : Stage_evaluate.generatedRoot.w_108_0 ectx =
    Stage_obfuscate.parallel_generatedRoot_58.w_36_0 c := by
  obtain ⟨hk1, -, -⟩ := Stage_evaluate.xbit_exponent ectx hbody
  have C0 := (Stage_obfuscate.parallel_generatedRoot_58.facts c hc).c0
  have h33 := iterRuns_one' C0.h33_1
  simp only [Stage_obfuscate.sequential_parallel_generatedRoot_58_33,
    Stage_obfuscate.sequential_parallel_generatedRoot_58_33.constraints_0, Prod.mk.injEq] at h33
  rw [hk1]
  simp only [Stage_obfuscate.parallel_generatedRoot_58.w_36_0,
    Stage_obfuscate.parallel_generatedRoot_58.w_34_0, Stage_obfuscate.parallel_generatedRoot_58.w_35_0,
    Stage_obfuscate.parallel_generatedRoot_58.w_29_0, Stage_obfuscate.parallel_generatedRoot_58.w_28_0,
    Stage_obfuscate.parallel_generatedRoot_58.w_13_0, Stage_evaluate.generatedRoot.w_101_0,
    Stage_evaluate.generatedRoot.w_100_0, hx, h33.2.1]
  simp [Stage_obfuscate.parallel_generatedRoot_58.w_30_0, Stage_obfuscate.parallel_generatedRoot_58.w_31_0,
    Stage_obfuscate.parallel_generatedRoot_58.w_32_0]

include hin hbody hx hc hcin in
/-- The chunk-bit-shifted public keys agree. -/
theorem agree_Aa : Stage_evaluate.site_generatedRoot_165.Aa ectx =
    Stage_obfuscate.keysite_parallel_generatedRoot_23_52.A c := by
  have E0 := (Stage_evaluate.generatedRoot.facts ectx hbody).c0
  have C0 := (Stage_obfuscate.parallel_generatedRoot_58.facts c hc).c0
  have hs := seed_eq octx hin witness x c hcin
  have hk := xbit_eq octx witness hbody x hx c hc
  funext k i
  fin_cases k <;> fin_cases i
  · show multiplyMonomial (Stage_evaluate.generatedRoot.w_99_0 ectx) _ =
      multiplyMonomial (Stage_obfuscate.parallel_generatedRoot_58.w_27_0 c) _
    rw [E0.h99_0.2.2, C0.h27_0.2.2, hs, hk]
  · show multiplyMonomial (Stage_evaluate.generatedRoot.w_110_0 ectx) _ =
      multiplyMonomial (Stage_obfuscate.parallel_generatedRoot_58.w_38_0 c) _
    rw [E0.h110_0.2.2, C0.h38_0.2.2, hs, hk]
  · show multiplyMonomial (Stage_evaluate.generatedRoot.w_112_0 ectx) _ =
      multiplyMonomial (Stage_obfuscate.parallel_generatedRoot_58.w_40_0 c) _
    rw [E0.h112_0.2.2, C0.h40_0.2.2, hs, hk]
  · show multiplyMonomial (Stage_evaluate.generatedRoot.w_114_0 ectx) _ =
      multiplyMonomial (Stage_obfuscate.parallel_generatedRoot_58.w_42_0 c) _
    rw [E0.h114_0.2.2, C0.h42_0.2.2, hs, hk]

include hin hbody hx hc hcin in
/-- The private multiplication's input keys agree (the public multiplication's output keys). -/
theorem agree_A185 : Stage_evaluate.site_generatedRoot_185.A ectx =
    Stage_obfuscate.keysite_parallel_generatedRoot_23_66.A c := by
  have hs := seed_eq octx hin witness x c hcin
  have h1 : Stage_evaluate.site_generatedRoot_185.A ectx =
      Stage_evaluate.site_generatedRoot_165.key ectx := rfl
  have h2 : Stage_obfuscate.keysite_parallel_generatedRoot_23_66.A c =
      Stage_obfuscate.keysite_parallel_generatedRoot_23_52.key c := rfl
  rw [h1, h2, Stage_evaluate.site_generatedRoot_165_key ectx hbody backend_layout layout0_digits,
    Stage_obfuscate.keysite_parallel_generatedRoot_23_52_key c hc backend_layout_obf layout0_digits,
    agree_Aa octx hin witness hbody x hx c hc hcin]
  simp only [Stage_evaluate.site_generatedRoot_165.As,
    Stage_obfuscate.keysite_parallel_generatedRoot_23_52.a0,
    Stage_obfuscate.keysite_parallel_generatedRoot_23_52.a1, hs]
  rfl

include hin hob hbody hx hc hcin in
/-- The transition LUT's input keys agree (the private multiplication's output keys). -/
theorem agree_A226 : Stage_evaluate.luttotal_generatedRoot_226.A ectx =
    ![![Stage_obfuscate.parallel_generatedRoot_58.w_66_0 c,
        Stage_obfuscate.parallel_generatedRoot_58.w_67_0 c],
      ![Stage_obfuscate.parallel_generatedRoot_58.w_68_0 c,
        Stage_obfuscate.parallel_generatedRoot_58.w_69_0 c]] := by
  have h1 : Stage_evaluate.luttotal_generatedRoot_226.A ectx =
      Stage_evaluate.site_generatedRoot_185.key ectx := rfl
  have h2 : ![![Stage_obfuscate.parallel_generatedRoot_58.w_66_0 c,
        Stage_obfuscate.parallel_generatedRoot_58.w_67_0 c],
      ![Stage_obfuscate.parallel_generatedRoot_58.w_68_0 c,
        Stage_obfuscate.parallel_generatedRoot_58.w_69_0 c]] =
      Stage_obfuscate.keysite_parallel_generatedRoot_23_66.key c := rfl
  have htop : Stage_evaluate.site_generatedRoot_185.top ectx =
      Stage_obfuscate.keysite_parallel_generatedRoot_23_66.a0 c := by
    simp only [Stage_evaluate.site_generatedRoot_185.top,
      Stage_obfuscate.keysite_parallel_generatedRoot_23_66.a0,
      rhs_seed_eq octx hin witness x c hcin, hx]
    rfl
  have hbot : Stage_evaluate.site_generatedRoot_185.bot ectx =
      Stage_obfuscate.keysite_parallel_generatedRoot_23_66.a1 c := by
    rw [eval_bot octx hin hob witness hbody x hx, ← obf_bot octx hob x c hc]
  rw [h1, h2, Stage_evaluate.site_generatedRoot_185_key ectx hbody backend_layout layout0_digits,
    Stage_obfuscate.keysite_parallel_generatedRoot_23_66_key c hc backend_layout_obf layout0_digits,
    agree_A185 octx hin witness hbody x hx c hc hcin, htop, hbot]

include hob hbody hx hc in
/-- The transition LUT's switching ciphertexts agree. -/
theorem agree_bAt (i : Fin 4) : Stage_evaluate.luttotal_generatedRoot_226.bAt ectx i =
    ![![familyAtInt (Stage_obfuscate.parallel_generatedRoot_58.w_5_0 c) (Int.ofNat i),
        familyAtInt (Stage_obfuscate.parallel_generatedRoot_58.w_5_1 c) (Int.ofNat i)],
      ![familyAtInt (Stage_obfuscate.parallel_generatedRoot_58.w_5_2 c) (Int.ofNat i),
        familyAtInt (Stage_obfuscate.parallel_generatedRoot_58.w_5_3 c) (Int.ofNat i)]] := by
  have OF := Stage_obfuscate.generatedRoot.facts octx hob
  have hout := OF.c5.hout
  have hco := (Stage_obfuscate.parallel_generatedRoot_58.facts c hc).c9.hout
  simp only [Stage_obfuscate.parallel_generatedRoot_58.outs, Prod.mk.injEq] at hco
  have hp25 : ∀ {f : Fin 2 → Fin 4 → ExactMatrix Stage_obfuscate.modulus_0 8 1 25} {four : Int}
      {o : ExactMatrix Stage_obfuscate.modulus_0 8 1 25}, four = 4 →
      Stage_obfuscate.parallel_generatedRoot_60 Backend.backend model GeneratedClaim.stage_0_params
        (4 * x + i) (f, (four, ())) o → o = f x i := by
    intro f four o hfour h
    obtain ⟨w4, w6, hcc⟩ := h
    obtain ⟨-, -, -, h1, -, -, -, h2, rfl⟩ := hcc
    subst hfour
    exact Stage_obfuscate.pack_eq h1 h2
  have hp27 : ∀ {f : Fin 2 → Fin 4 → ExactMatrix Stage_obfuscate.modulus_0 8 1 25} {four : Int}
      {o : ExactMatrix Stage_obfuscate.modulus_0 8 1 25}, four = 4 →
      Stage_obfuscate.parallel_generatedRoot_62 Backend.backend model GeneratedClaim.stage_0_params
        (4 * x + i) (f, (four, ())) o → o = f x i := by
    intro f four o hfour h
    obtain ⟨w4, w6, hcc⟩ := h
    obtain ⟨-, -, -, h1, -, -, -, h2, rfl⟩ := hcc
    subst hfour
    exact Stage_obfuscate.pack_eq h1 h2
  have hp29 : ∀ {f : Fin 2 → Fin 4 → ExactMatrix Stage_obfuscate.modulus_0 8 1 25} {four : Int}
      {o : ExactMatrix Stage_obfuscate.modulus_0 8 1 25}, four = 4 →
      Stage_obfuscate.parallel_generatedRoot_64 Backend.backend model GeneratedClaim.stage_0_params
        (4 * x + i) (f, (four, ())) o → o = f x i := by
    intro f four o hfour h
    obtain ⟨w4, w6, hcc⟩ := h
    obtain ⟨-, -, -, h1, -, -, -, h2, rfl⟩ := hcc
    subst hfour
    exact Stage_obfuscate.pack_eq h1 h2
  have hp31 : ∀ {f : Fin 2 → Fin 4 → ExactMatrix Stage_obfuscate.modulus_0 8 1 25} {four : Int}
      {o : ExactMatrix Stage_obfuscate.modulus_0 8 1 25}, four = 4 →
      Stage_obfuscate.parallel_generatedRoot_66 Backend.backend model GeneratedClaim.stage_0_params
        (4 * x + i) (f, (four, ())) o → o = f x i := by
    intro f four o hfour h
    obtain ⟨w4, w6, hcc⟩ := h
    obtain ⟨-, -, -, h1, -, -, -, h2, rfl⟩ := hcc
    subst hfour
    exact Stage_obfuscate.pack_eq h1 h2
  have hfa : ∀ (f : Fin 8 → ExactMatrix Stage_evaluate.modulus_0 8 1 25),
      familyAtInt f (Stage_evaluate.generatedRoot.w_89_0 ectx + ((i : Nat) : Int)) =
        f ⟨4 * x + i, by omega⟩ := by
    intro f
    have hz : Stage_evaluate.generatedRoot.w_89_0 ectx + ((i : Nat) : Int) =
        ((4 * x + i : Nat) : Int) := by
      simp only [Stage_evaluate.generatedRoot.w_89_0, Stage_evaluate.generatedRoot.w_88_0, hx]
      push_cast
      ring
    have := x.isLt
    have := i.isLt
    rw [hz, familyAtInt, dif_pos ⟨by omega, by simp; omega⟩]
    congr 1
  have hfo : ∀ (f : Fin 4 → ExactMatrix Stage_obfuscate.modulus_0 8 1 25),
      familyAtInt f (Int.ofNat i) = f i := by
    intro f
    rw [familyAtInt, dif_pos ⟨Int.natCast_nonneg _, by simp⟩]
    congr 1
  have e87 : Stage_evaluate.generatedRoot.w_87_0 ectx = Stage_obfuscate.generatedRoot.w_60_0 octx := by
    simp only [Stage_evaluate.generatedRoot.w_87_0, evalInputs, hout, Stage_obfuscate.generatedRoot.outs]
  have e93 : Stage_evaluate.generatedRoot.w_93_0 ectx = Stage_obfuscate.generatedRoot.w_62_0 octx := by
    simp only [Stage_evaluate.generatedRoot.w_93_0, evalInputs, hout, Stage_obfuscate.generatedRoot.outs]
  have e95 : Stage_evaluate.generatedRoot.w_95_0 ectx = Stage_obfuscate.generatedRoot.w_64_0 octx := by
    simp only [Stage_evaluate.generatedRoot.w_95_0, evalInputs, hout, Stage_obfuscate.generatedRoot.outs]
  have e97 : Stage_evaluate.generatedRoot.w_97_0 ectx = Stage_obfuscate.generatedRoot.w_66_0 octx := by
    simp only [Stage_evaluate.generatedRoot.w_97_0, evalInputs, hout, Stage_obfuscate.generatedRoot.outs]
  simp only [Stage_evaluate.luttotal_generatedRoot_226.bAt, hfa, hfo, e87, e93, e95, e97,
    hp25 rfl (OF.c1.h60_0 ⟨4 * x + i, by omega⟩), hp27 rfl (OF.c1.h62_0 ⟨4 * x + i, by omega⟩),
    hp29 rfl (OF.c1.h64_0 ⟨4 * x + i, by omega⟩), hp31 rfl (OF.c2.h66_0 ⟨4 * x + i, by omega⟩),
    hco.1, hco.2.1, hco.2.2.1, hco.2.2.2.1]

include hbody hc in
/-- The decomposed output weight agrees. -/
theorem agree_w230 : Stage_evaluate.generatedRoot.w_230_0 ectx =
    Stage_obfuscate.parallel_generatedRoot_58.w_74_0 c := by
  have E7 := (Stage_evaluate.generatedRoot.facts ectx hbody).c7
  have C3 := (Stage_obfuscate.parallel_generatedRoot_58.facts c hc).c3
  have e1 : Stage_evaluate.generatedRoot.w_228_0 ectx =
      Stage_obfuscate.parallel_generatedRoot_58.w_72_0 c :=
    MxxExponentLut.centeredRebaseRuns_unique E7.h228_0 C3.h72_0
  have h73 := C3.h73_0
  rw [← e1] at h73
  have e2 := MxxExponentLut.gadgetDecomposeRuns_unique E7.h229_0 h73
  have h74 := C3.h74_0
  rw [← e2] at h74
  exact MxxExponentLut.compactCenteredRebaseRuns_unique E7.h230_0 h74

include hbody hc in
/-- The decomposed half agrees. -/
theorem agree_w456 : Stage_evaluate.generatedRoot.w_456_0 ectx =
    Stage_obfuscate.parallel_generatedRoot_58.w_157_0 c := by
  have E := (Stage_evaluate.generatedRoot.facts ectx hbody).c21
  have C := (Stage_obfuscate.parallel_generatedRoot_58.facts c hc).c9
  have e1 : Stage_evaluate.generatedRoot.w_454_0 ectx =
      Stage_obfuscate.parallel_generatedRoot_58.w_155_0 c :=
    MxxExponentLut.centeredRebaseRuns_unique E.h454_0 C.h155_0
  have h1 := C.h156_0
  rw [← e1] at h1
  have e2 := MxxExponentLut.gadgetDecomposeRuns_unique E.h455_0 h1
  have h2 := C.h157_0
  rw [← e2] at h2
  exact MxxExponentLut.compactCenteredRebaseRuns_unique E.h456_0 h2

include hin hob hbody hx hc hcin in
/-- **The transition LUT's key agrees**: the evaluation's `luttotal_generatedRoot_226.key` is the
obfuscation's LUT key of the evaluator's chunk. -/
theorem agree_lut0 :
    Stage_evaluate.luttotal_generatedRoot_226.key ectx Backend.layout0 layout0_digits =
      ![![Stage_obfuscate.parallel_generatedRoot_58.w_70_0 c,
          Stage_obfuscate.parallel_generatedRoot_58.w_70_1 c],
        ![Stage_obfuscate.parallel_generatedRoot_58.w_70_2 c,
          Stage_obfuscate.parallel_generatedRoot_58.w_70_3 c]] := by
  have ho := Stage_obfuscate.luttotalkey_parallel_generatedRoot_23_70 c hc backend_layout_obf
    layout0_digits
  have he := Stage_evaluate.luttotal_generatedRoot_226_key ectx hbody backend_layout layout0_digits
  rw [he, ho, Finset.sum_range]
  refine Finset.sum_congr rfl (fun i _ ↦ ?_)
  rw [agree_A226 octx hin hob witness hbody x hx c hc hcin,
    agree_bAt octx hob witness hbody x hx c hc i]
  simp only [Stage_evaluate.luttotal_generatedRoot_226.P, ← seed_eq octx hin witness x c hcin]

end Run

end LHProof
