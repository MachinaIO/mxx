import LHHashStateAgree
import LHHashStateRun

/-! Generated actual published first-layer hash key agreement. -/
set_option autoImplicit false
set_option maxHeartbeats 4000000
set_option maxRecDepth 200000
namespace LHProof
open Mxx.Primitives MxxRuntime MxxExponentLut

/-- Flattening preserves the indexed outer and inner members. -/
theorem hash_pack_member {A : Type} {M : Nat} {f : Fin M → Fin 1600 → A}
    {x : Fin M} {i : Fin 1600} {w : Fin 1600 → A} {o : A}
    (hdiv : familyGetDynamic f (((1600 * x.val + i.val : Nat) : Int) / 1600) w)
    (hmod : familyGetDynamic w (((1600 * x.val + i.val : Nat) : Int) % 1600) o) :
    o = f x i := by
  obtain ⟨p, hp, rfl⟩ := hdiv
  obtain ⟨r, hr, rfl⟩ := hmod
  have hx := x.isLt
  have hi := i.isLt
  have e1 : p = x := Fin.ext (by omega)
  have e2 : r = i := Fin.ext (by omega)
  rw [e1, e2]

end LHProof
namespace Stage_evaluate
open Mxx.Primitives MxxRuntime MxxExponentLut LHProof
/-- Every first-layer evaluator key is the actual obfuscation's published key. -/
theorem hash_state_keys_family {backend : BackendContext} {model : HashModel}
    {pe : Params} {po : Stage_obfuscate.Params}
    (cS : sequential_generatedRoot_79.Ctx backend model pe 0) {out : _}
    (hbS : sequential_generatedRoot_79.body backend model pe 0 cS.inputs out cS.witness)
    (octx : Stage_obfuscate.generatedRoot.Ctx backend model po) {outO : _}
    (hob : Stage_obfuscate.generatedRoot.body backend model po octx.inputs outO octx.witness)
    (x : Fin 2)
    (hseed : sequential_generatedRoot_79.w_520_0 cS = Stage_obfuscate.generatedRoot.w_1_0 octx)
    (hchunk : sequential_generatedRoot_79.w_7_0 cS = Int.ofNat x)
    {L : RegularLayout modulus_0} (hL : backend.regularLayout modulus_0 8 = some L)
    (hm : 1 * L.digitCount = 25) (i : Fin 1600) :
    ![![Stage_evaluate.sequential_generatedRoot_79.w_526_0 cS i, Stage_evaluate.sequential_generatedRoot_79.w_526_1 cS i], ![Stage_evaluate.sequential_generatedRoot_79.w_526_2 cS i, Stage_evaluate.sequential_generatedRoot_79.w_526_3 cS i]] =
    ![![Stage_obfuscate.generatedRoot.w_4_0 octx ⟨1600*x+i, by omega⟩,
        Stage_obfuscate.generatedRoot.w_6_0 octx ⟨1600*x+i, by omega⟩],
      ![Stage_obfuscate.generatedRoot.w_8_0 octx ⟨1600*x+i, by omega⟩,
        Stage_obfuscate.generatedRoot.w_10_0 octx ⟨1600*x+i, by omega⟩]] := by
  have F := Stage_obfuscate.generatedRoot.facts octx hob
  obtain ⟨wp, hp⟩ := F.c0.h2_3 x
  let cP : Stage_obfuscate.parallel_generatedRoot_2.Ctx backend model po x :=
    ⟨Stage_obfuscate.generatedRoot.w_1_0 octx, wp⟩
  obtain ⟨we, he⟩ := (sequential_generatedRoot_79.facts cS hbS).c26.h526_6 i
  let ce : parallel_sequential_generatedRoot_79_526.Ctx backend model pe 0 i := ⟨((sequential_generatedRoot_79.w_520_0 cS), ((sequential_generatedRoot_79.w_7_0 cS), ((sequential_generatedRoot_79.w_521_0 cS), ((sequential_generatedRoot_79.w_522_0 cS), ((sequential_generatedRoot_79.w_523_0 cS), ((sequential_generatedRoot_79.w_524_0 cS), ((sequential_generatedRoot_79.w_525_0 cS), ()))))))), we⟩
  obtain ⟨wo, ho⟩ := (Stage_obfuscate.parallel_generatedRoot_2.facts cP hp).c0.h4_3 i
  let co : Stage_obfuscate.parallel_parallel_generatedRoot_2_4.Ctx backend model po x i := ⟨((Stage_obfuscate.parallel_generatedRoot_2.w_0_0 cP), ((Stage_obfuscate.parallel_generatedRoot_2.w_3_0 cP), ())), wo⟩
  have H := agree_parallel_sequential_generatedRoot_79_526__parallel_parallel_generatedRoot_2_4 ce co he ho hL hm
    (by simpa only [ce, co, Stage_obfuscate.parallel_generatedRoot_2.w_0_0, cP] using hseed)
    (by rfl)
    (by fin_cases x <;> norm_num [Int.fdiv])
    (by simpa only [ce, co, Stage_obfuscate.parallel_generatedRoot_2.w_3_0,
      Stage_obfuscate.parallel_generatedRoot_2.w_1_0, Stage_obfuscate.parallel_generatedRoot_2.w_2_0] using
        hchunk.trans (show Int.ofNat x = Int.ofNat x % 2 by have hx := x.isLt; simp only [Int.ofNat_eq_natCast]; omega))
    (by rfl) (by rfl) (by rfl)
  have heo := congrArg (fun v ↦ ![![(v.1), (v.2.1)], ![(v.2.2.1), (v.2.2.2.1)]]) (parallel_sequential_generatedRoot_79_526.facts ce he).c20.hout
  have hoo := congrArg (fun v ↦ ![![(v.1), (v.2.1)], ![(v.2.2.1), (v.2.2.2.1)]]) (Stage_obfuscate.parallel_parallel_generatedRoot_2_4.facts co ho).c13.hout
  have hpo := (Stage_obfuscate.parallel_generatedRoot_2.facts cP hp).c0.hout
  simp only [Stage_obfuscate.parallel_generatedRoot_2.outs, Prod.mk.injEq] at hpo
  have p0 := F.c0.h4_0 (⟨1600*x+i, by omega⟩ : Fin 3200)
  simp only [Stage_obfuscate.parallel_generatedRoot_4, Stage_obfuscate.parallel_generatedRoot_4.constraints_0,
    Stage_obfuscate.generatedRoot.w_3_0] at p0
  obtain ⟨a0, b0, h0⟩ := p0
  have f0 := hash_pack_member (x := x) (i := i) h0.2.2.2.1 h0.2.2.2.2.2.2.2.1
  rw [← h0.2.2.2.2.2.2.2.2] at f0
  have p1 := F.c0.h6_0 (⟨1600*x+i, by omega⟩ : Fin 3200)
  simp only [Stage_obfuscate.parallel_generatedRoot_6, Stage_obfuscate.parallel_generatedRoot_6.constraints_0,
    Stage_obfuscate.generatedRoot.w_5_0] at p1
  obtain ⟨a1, b1, h1⟩ := p1
  have f1 := hash_pack_member (x := x) (i := i) h1.2.2.2.1 h1.2.2.2.2.2.2.2.1
  rw [← h1.2.2.2.2.2.2.2.2] at f1
  have p2 := F.c0.h8_0 (⟨1600*x+i, by omega⟩ : Fin 3200)
  simp only [Stage_obfuscate.parallel_generatedRoot_8, Stage_obfuscate.parallel_generatedRoot_8.constraints_0,
    Stage_obfuscate.generatedRoot.w_7_0] at p2
  obtain ⟨a2, b2, h2⟩ := p2
  have f2 := hash_pack_member (x := x) (i := i) h2.2.2.2.1 h2.2.2.2.2.2.2.2.1
  rw [← h2.2.2.2.2.2.2.2.2] at f2
  have p3 := F.c0.h10_0 (⟨1600*x+i, by omega⟩ : Fin 3200)
  simp only [Stage_obfuscate.parallel_generatedRoot_10, Stage_obfuscate.parallel_generatedRoot_10.constraints_0,
    Stage_obfuscate.generatedRoot.w_9_0] at p3
  obtain ⟨a3, b3, h3⟩ := p3
  have f3 := hash_pack_member (x := x) (i := i) h3.2.2.2.1 h3.2.2.2.2.2.2.2.1
  rw [← h3.2.2.2.2.2.2.2.2] at f3
  dsimp only [parallel_sequential_generatedRoot_79_526.outs, Stage_obfuscate.parallel_parallel_generatedRoot_2_4.outs] at heo hoo
  rw [heo, H, ← hoo]
  rw [f0, f1, f2, f3]
  simp only [hpo.1, hpo.2.1, hpo.2.2.1, hpo.2.2.2.1]

/-- The actual root input wiring supplies both remaining first-layer key inputs. -/
theorem hash_state_keys_run {model : HashModel} {external : GeneratedClaim.ExternalInputs}
    {execution : GeneratedClaim.Execution}
    (octx : Stage_obfuscate.generatedRoot.Ctx Backend.backend model GeneratedClaim.stage_0_params)
    (hin : octx.inputs = obfInputs external execution)
    (hob : Stage_obfuscate.generatedRoot.body Backend.backend model GeneratedClaim.stage_0_params
      octx.inputs execution.«stage_0» octx.witness)
    (witness : generatedRoot.Witness)
    (cS : sequential_generatedRoot_79.Ctx Backend.backend model GeneratedClaim.stage_1_params 0)
    (hctx : cS.inputs = refreshStepInputs (evalCtx (model := model) external execution witness))
    {out : _} (hbS : sequential_generatedRoot_79.body Backend.backend model
      GeneratedClaim.stage_1_params 0 cS.inputs out cS.witness)
    (x : Fin 2) (hx : familyAtInt external.input_22 0 = Int.ofNat x)
    {L : RegularLayout modulus_0} (hL : Backend.backend.regularLayout modulus_0 8 = some L)
    (hm : 1 * L.digitCount = 25) (i : Fin 1600) :
    ![![sequential_generatedRoot_79.w_526_0 cS i, sequential_generatedRoot_79.w_526_1 cS i],
      ![sequential_generatedRoot_79.w_526_2 cS i, sequential_generatedRoot_79.w_526_3 cS i]] =
    ![![Stage_obfuscate.generatedRoot.w_4_0 octx ⟨1600*x+i, by omega⟩,
        Stage_obfuscate.generatedRoot.w_6_0 octx ⟨1600*x+i, by omega⟩],
      ![Stage_obfuscate.generatedRoot.w_8_0 octx ⟨1600*x+i, by omega⟩,
        Stage_obfuscate.generatedRoot.w_10_0 octx ⟨1600*x+i, by omega⟩]] := by
  apply hash_state_keys_family cS hbS octx hob x ?_ ?_ hL hm i
  · simp only [sequential_generatedRoot_79.w_520_0, Stage_obfuscate.generatedRoot.w_1_0,
      hctx, refreshStepInputs, evalCtx, generatedRoot.w_26_0, evalInputs, hin, obfInputs]
  · have h := familyGetDynamic_at (sequential_generatedRoot_79.facts cS hbS).c0.h7_0
    simpa [sequential_generatedRoot_79.w_6_0, sequential_generatedRoot_79.w_3_0,
      hctx, refreshStepInputs, evalCtx, generatedRoot.w_21_0, evalInputs, hx] using h
end Stage_evaluate
