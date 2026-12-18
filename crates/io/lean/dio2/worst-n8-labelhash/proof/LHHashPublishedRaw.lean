import LHHashSourceKey
import LHDecStep99
import LHRefreshKeyRun
import LHHashRelAlgebra

/-! Generated actual published raw-hash reads of the normalized label decoder. -/
set_option autoImplicit false
set_option maxHeartbeats 4000000
set_option maxRecDepth 200000
namespace Stage_obfuscate
open Mxx.Primitives MxxRuntime MxxExponentLut LHProof
/-- Flattening the sole raw-label member preserves all four published keys. -/
theorem hash_label_published {backend : BackendContext} {model : HashModel} {params : Params}
    (octx : generatedRoot.Ctx backend model params) {out : _}
    (hob : generatedRoot.body backend model params octx.inputs out octx.witness) (x : Fin 2) :
    ![![generatedRoot.w_22_0 octx x, generatedRoot.w_24_0 octx x],
      ![generatedRoot.w_26_0 octx x, generatedRoot.w_28_0 octx x]] =
    ![![generatedRoot.w_20_0 octx x 0, generatedRoot.w_20_1 octx x 0],
      ![generatedRoot.w_20_2 octx x 0, generatedRoot.w_20_3 octx x 0]] := by
  have F := generatedRoot.facts octx hob
  have p0 := F.c0.h22_0 x
  simp only [parallel_generatedRoot_22, parallel_generatedRoot_22.constraints_0,
    generatedRoot.w_21_0, Int.ediv_one, Int.emod_one] at p0
  obtain ⟨a0, b0, h0⟩ := p0
  have o0 := hash_family_at h0.2.2.2.1 x (by rfl)
  have i0 := hash_family_at h0.2.2.2.2.2.2.2.1 (0 : Fin 1) (by rfl)
  have e0 : generatedRoot.w_22_0 octx x = generatedRoot.w_20_0 octx x 0 := by
    rw [h0.2.2.2.2.2.2.2.2, i0, o0]
  have p1 := F.c0.h24_0 x
  simp only [parallel_generatedRoot_24, parallel_generatedRoot_24.constraints_0,
    generatedRoot.w_23_0, Int.ediv_one, Int.emod_one] at p1
  obtain ⟨a1, b1, h1⟩ := p1
  have o1 := hash_family_at h1.2.2.2.1 x (by rfl)
  have i1 := hash_family_at h1.2.2.2.2.2.2.2.1 (0 : Fin 1) (by rfl)
  have e1 : generatedRoot.w_24_0 octx x = generatedRoot.w_20_1 octx x 0 := by
    rw [h1.2.2.2.2.2.2.2.2, i1, o1]
  have p2 := F.c0.h26_0 x
  simp only [parallel_generatedRoot_26, parallel_generatedRoot_26.constraints_0,
    generatedRoot.w_25_0, Int.ediv_one, Int.emod_one] at p2
  obtain ⟨a2, b2, h2⟩ := p2
  have o2 := hash_family_at h2.2.2.2.1 x (by rfl)
  have i2 := hash_family_at h2.2.2.2.2.2.2.2.1 (0 : Fin 1) (by rfl)
  have e2 : generatedRoot.w_26_0 octx x = generatedRoot.w_20_2 octx x 0 := by
    rw [h2.2.2.2.2.2.2.2.2, i2, o2]
  have p3 := F.c0.h28_0 x
  simp only [parallel_generatedRoot_28, parallel_generatedRoot_28.constraints_0,
    generatedRoot.w_27_0, Int.ediv_one, Int.emod_one] at p3
  obtain ⟨a3, b3, h3⟩ := p3
  have o3 := hash_family_at h3.2.2.2.1 x (by rfl)
  have i3 := hash_family_at h3.2.2.2.2.2.2.2.1 (0 : Fin 1) (by rfl)
  have e3 : generatedRoot.w_28_0 octx x = generatedRoot.w_20_3 octx x 0 := by
    rw [h3.2.2.2.2.2.2.2.2, i3, o3]
  rw [e0, e1, e2, e3]

/-- Decoder lane 187 reads the selected raw hash member of the published family. -/
theorem hash_raw_source187 {backend : BackendContext} {model : HashModel} {params : Params}
    (octx : generatedRoot.Ctx backend model params) {out : _}
    (hob : generatedRoot.body backend model params octx.inputs out octx.witness)
    (x : Fin 2) (cL : parallel_generatedRoot_100.Ctx backend model params x)
    (hlctx : cL.inputs = refreshLaneInputs octx)
    (jk jcol jp : Nat) (hjk : jk < 2) (hc : jcol < 25) (hp : jp < 5)
    (wo : parallel_parallel_generatedRoot_100_187.Witness) {outO : _}
    (hb : parallel_parallel_generatedRoot_100_187.body backend model params x (jk*125+jcol*5+jp)
      (octx_187 (i := jk*125+jcol*5+jp) cL wo).inputs outO wo) :
    hashSourceRaw187 (octx_187 (i := jk*125+jcol*5+jp) cL wo) =
      ![![generatedRoot.w_20_0 octx x 0, generatedRoot.w_20_1 octx x 0],
        ![generatedRoot.w_20_2 octx x 0, generatedRoot.w_20_3 octx x 0]] := by
  let co := octx_187 (i := jk*125+jcol*5+jp) cL wo
  have F := parallel_parallel_generatedRoot_100_187.facts co hb
  have hx := x.isLt
  have hi : parallel_parallel_generatedRoot_100_187.w_43_0 co = Int.ofNat x := by
    simp only [co, parallel_parallel_generatedRoot_100_187.w_8_0, parallel_parallel_generatedRoot_100_187.w_9_0, parallel_parallel_generatedRoot_100_187.w_10_0, parallel_parallel_generatedRoot_100_187.w_11_0, parallel_parallel_generatedRoot_100_187.w_12_0, parallel_parallel_generatedRoot_100_187.w_13_0, parallel_parallel_generatedRoot_100_187.w_14_0, parallel_parallel_generatedRoot_100_187.w_15_0, parallel_parallel_generatedRoot_100_187.w_16_0, parallel_parallel_generatedRoot_100_187.w_35_0, parallel_parallel_generatedRoot_100_187.w_36_0, parallel_parallel_generatedRoot_100_187.w_38_0, parallel_parallel_generatedRoot_100_187.w_39_0, parallel_parallel_generatedRoot_100_187.w_40_0, parallel_parallel_generatedRoot_100_187.w_41_0, parallel_parallel_generatedRoot_100_187.w_42_0, parallel_parallel_generatedRoot_100_187.w_43_0, octx_187_w_34_0, octx_187_w_37_0,
      parallel_generatedRoot_100.w_5_0, parallel_generatedRoot_100.w_21_0,
      parallel_generatedRoot_100.w_3_0, parallel_generatedRoot_100.w_4_0, parallel_generatedRoot_100.w_20_0,
      Int.ofNat_eq_natCast]
    omega
  have r0 := hash_family_at F.c1.h44_0 x (by rw [hi]; rfl)
  have e0 : parallel_parallel_generatedRoot_100_187.w_44_0 co = generatedRoot.w_22_0 octx x := by
    simpa only [co, octx_187_w_33_0, parallel_generatedRoot_100.w_183_0,
      hlctx, refreshLaneInputs] using r0
  have r1 := hash_family_at F.c1.h49_0 x (by rw [hi]; rfl)
  have e1 : parallel_parallel_generatedRoot_100_187.w_49_0 co = generatedRoot.w_24_0 octx x := by
    simpa only [co, octx_187_w_48_0, parallel_generatedRoot_100.w_184_0,
      hlctx, refreshLaneInputs] using r1
  have r2 := hash_family_at F.c20.h271_0 x (by rw [hi]; rfl)
  have e2 : parallel_parallel_generatedRoot_100_187.w_271_0 co = generatedRoot.w_26_0 octx x := by
    simpa only [co, octx_187_w_270_0, parallel_generatedRoot_100.w_185_0,
      hlctx, refreshLaneInputs] using r2
  have r3 := hash_family_at F.c20.h274_0 x (by rw [hi]; rfl)
  have e3 : parallel_parallel_generatedRoot_100_187.w_274_0 co = generatedRoot.w_28_0 octx x := by
    simpa only [co, octx_187_w_273_0, parallel_generatedRoot_100.w_186_0,
      hlctx, refreshLaneInputs] using r3
  change hashSourceRaw187 co = _
  rw [hashSourceRaw187, e0, e1, e2, e3]
  exact hash_label_published octx hob x

/-- The source selector is the actual component bit. -/
theorem hash_selector187 {backend : BackendContext} {model : HashModel} {params : Params}
    {x jk jcol jp : Nat} (hjk : jk < 2) (hc : jcol < 25) (hp : jp < 5)
    (c : parallel_parallel_generatedRoot_100_187.Ctx backend model params x (jk*125+jcol*5+jp)) :
    parallel_parallel_generatedRoot_100_187.w_18_0 c = Int.ofNat jk := by
  simp only [parallel_parallel_generatedRoot_100_187.w_8_0, parallel_parallel_generatedRoot_100_187.w_9_0, parallel_parallel_generatedRoot_100_187.w_10_0, parallel_parallel_generatedRoot_100_187.w_11_0, parallel_parallel_generatedRoot_100_187.w_12_0, parallel_parallel_generatedRoot_100_187.w_13_0, parallel_parallel_generatedRoot_100_187.w_14_0, parallel_parallel_generatedRoot_100_187.w_15_0, parallel_parallel_generatedRoot_100_187.w_16_0, parallel_parallel_generatedRoot_100_187.w_17_0, parallel_parallel_generatedRoot_100_187.w_18_0, Int.ofNat_eq_natCast]
  omega
end Stage_obfuscate
