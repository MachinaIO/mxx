import LHRefreshKeyRun
import LHCombRows

/-! The actual trapdoor sample and shared hint error used by every refresh lane. -/

set_option autoImplicit false
set_option maxHeartbeats 4000000

namespace Stage_obfuscate

open Mxx.Primitives MxxRuntime MxxExponentLut LHProof

/-- The root's sampled anchor satisfies the concrete toy trapdoor contract. -/
theorem root_anchor_sample {backend : BackendContext} {model : HashModel} {params : Params}
    (octx : generatedRoot.Ctx backend model params) {out : _}
    (hb : generatedRoot.body backend model params octx.inputs out octx.witness) :
    trapdoorSample backend (4/1) 4096 25 22011706
      (generatedRoot.w_0_0 octx 0) (generatedRoot.w_0_1 octx 0) := by
  obtain ⟨T, A, hsample, hout⟩ := (generatedRoot.facts octx hb).c0.h0_1 0
  simp only [Prod.mk.injEq] at hout
  rw [hout.1, hout.2.1]
  exact hsample

/-- Each matching refresh lane receives exactly the root's sampled anchor and trapdoor. -/
theorem lane_anchor_sample {backend : BackendContext} {model : HashModel} {params : Params}
    (octx : generatedRoot.Ctx backend model params) {out : _}
    (hb : generatedRoot.body backend model params octx.inputs out octx.witness)
    {i : Nat} (cL : parallel_generatedRoot_100.Ctx backend model params i)
    (hctx : cL.inputs = refreshLaneInputs octx) :
    trapdoorSample backend (4/1) 4096 25 22011706
      (parallel_generatedRoot_100.w_45_0 cL 0)
      (parallel_generatedRoot_100.w_46_0 cL 0) := by
  simpa only [parallel_generatedRoot_100.w_45_0, parallel_generatedRoot_100.w_46_0,
    hctx, refreshLaneInputs] using root_anchor_sample octx hb

end Stage_obfuscate

namespace LHProof

open Mxx.Primitives MxxRuntime MxxExponentLut Stage_evaluate Mxx.ExponentLut.Refresh

/-- One hint error, chosen before the lane bodies, works for all actual refresh lanes. -/
theorem hint_row_at_lanes {backend : BackendContext} {model : HashModel}
    {po : Stage_obfuscate.Params} {pe : Stage_evaluate.Params}
    (octx : Stage_obfuscate.generatedRoot.Ctx backend model po)
    (cS : sequential_generatedRoot_79.Ctx backend model pe 0)
    {out : _}
    (hb : sequential_generatedRoot_79.body backend model pe 0 cS.inputs out cS.witness)
    {G : ExactMatrix modulus_0 8 1 25} {sm tp : ErrorPoly 8} {z B : Nat}
    {payload : Fin 1 → ErrorPoly 8}
    (S : refreshInput cS G sm tp z B payload
      (anchorRow (Stage_obfuscate.generatedRoot.w_0_0 octx 0))) :
    ∃ e : ErrorMatrix 8 1 54, CoeffBound e B ∧
      ∀ (i : Nat) (cL : Stage_obfuscate.parallel_generatedRoot_100.Ctx backend model po i),
        cL.inputs = Stage_obfuscate.refreshLaneInputs octx →
        sequential_generatedRoot_79.w_1_0 cS = maskPart (reducePoly modulus_0 8 sm)
          (anchorRow (Stage_obfuscate.parallel_generatedRoot_100.w_45_0 cL 0)) +
          reduceMatrix modulus_0 8 1 54 e := by
  obtain ⟨e, he, hrow⟩ := comb_hint_row cS hb S
  refine ⟨e, he, ?_⟩
  intro i cL hctx
  simpa only [Stage_obfuscate.parallel_generatedRoot_100.w_45_0, hctx,
    Stage_obfuscate.refreshLaneInputs] using hrow

end LHProof
