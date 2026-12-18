import LHObfRhs
import LHObfPrfRef

/-!
# The obfuscation's transition RHS of the refreshing step

Like the last step's (`last_rhs0`), the refreshing loop's RHS member (`RhsId(0)`, scope
`parallel_parallel_generatedRoot_100_18`) samples its top rows from the refreshing hash key (domain
`(x / 2, x mod 2)`, `prfTopR tagRefRhs0`) and sets its bottom rows to `y (t, 1) G - t top`, for the
input-bit monomial `y = X^(2 y[x / 2])` (`parallel_parallel_generatedRoot_100_17`). The root
publishes the bottom rows of instance `x` as member `x` of `w_172` and `w_174`.
-/

set_option maxHeartbeats 4000000
set_option autoImplicit false

namespace Stage_obfuscate

open Mxx.Primitives MxxRuntime MxxExponentLut LHProof

/-- `rns-bgg/rhs/RhsId(0)/0/1` -/
def tagRefRhs0 : Blob := [114, 110, 115, 45, 98, 103, 103, 47, 114, 104, 115, 47, 82, 104, 115, 73, 100, 40, 48, 41, 47, 48, 47, 49]

/-- **One RHS member of the refreshing step** (`rhs_member` for `100_18`). -/
theorem rhs_member_ref {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 : Nat}
    {inputs : ByteArray × ExactMatrix modulus_0 8 1 1 × ExactMatrix modulus_0 8 1 1 × Unit}
    {outputs : ExactMatrix modulus_0 8 1 25 × ExactMatrix modulus_0 8 1 25 ×
      ExactMatrix modulus_0 8 1 25 × ExactMatrix modulus_0 8 1 25 × Unit}
    (h : parallel_parallel_generatedRoot_100_18 backend hashModel params i_0 i_1 inputs outputs) :
    ∃ G : ExactMatrix modulus_0 8 1 25, gadgetMatrixRuns backend 4096 25 G ∧
      outputs.1 = prfTopR tagRefRhs0 hashModel inputs.1 (Int.fdiv (i_0 : Int) 2) (Int.fmod (i_0 : Int) 2)
        (i_1 : Int) 0 ∧
      outputs.2.1 = prfTopR tagRefRhs0 hashModel inputs.1 (Int.fdiv (i_0 : Int) 2) (Int.fmod (i_0 : Int) 2)
        (i_1 : Int) 1 ∧
      ∀ j : Fin 2, inputs.2.1 0 0 • ![outputs.1, outputs.2.1] j + ![outputs.2.2.1, outputs.2.2.2.1] j =
        (inputs.2.2.1 0 0 * unitPair (inputs.2.1 0 0) j) • G := by
  obtain ⟨w1, w2, w4, w5, -, -, h0, -, -, h1, hG, hreb, hout⟩ := h
  have hG' : w5 = w4 := by
    rw [centeredRebaseRuns_reduce hreb]
    funext r c
    exact reducePoly_centeredIntLift (by norm_num [modulus_0]) (by norm_num) _
  refine ⟨w4, hG, ?_, ?_, fun j ↦ ?_⟩
  · rw [hout, h0.2.2]
    rfl
  · rw [hout, h1.2.2]
    rfl
  rw [hout, hG']
  fin_cases j
  · funext r c
    show inputs.2.1 0 0 * w1 r c + ((matrixMulScalarRight (matrixMulScalarLeft inputs.2.1 w4)
        inputs.2.2.1 - matrixMulScalarLeft inputs.2.1 w1) r c + 0) = _
    simp only [matrixMulScalarLeft, matrixMulScalarRight, unitPair, Matrix.sub_apply,
      Matrix.smul_apply, smul_eq_mul, Fin.zero_eta, Matrix.cons_val_zero]
    ring
  · funext r c
    show inputs.2.1 0 0 * w2 r c + ((matrixMulScalarRight w4 inputs.2.2.1 -
        matrixMulScalarLeft inputs.2.1 w2) r c + 0) = _
    simp only [matrixMulScalarLeft, matrixMulScalarRight, unitPair, Matrix.sub_apply,
      Matrix.smul_apply, smul_eq_mul, Fin.mk_one, Matrix.cons_val_one, Matrix.cons_val_fin_one]
    ring

/-- **The transition RHS of the refreshing step** as the obfuscation publishes it: for instance
`x`, `t̄ (top₀, top₁) + (w_172 x, w_174 x) = y_x (t̄, 1) G`, with the tops sampled from the
refreshing hash key `w_87` and `y_x` the instance's `y` monomial. -/
theorem refresh_rhs0 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} (ctx : generatedRoot.Ctx backend hashModel params)
    {outputs : (generatedRoot.OutputType)}
    (hbody : generatedRoot.body backend hashModel params ctx.inputs outputs ctx.witness)
    (x : Fin 2) : ∃ (y : ExactMatrix modulus_0 8 1 1) (G : ExactMatrix modulus_0 8 1 25),
      parallel_parallel_generatedRoot_100_17 backend hashModel params x 0
        (generatedRoot.w_53_0 ctx, (((x : Nat) : Int) / 2 * 1, ())) y ∧
      gadgetMatrixRuns backend 4096 25 G ∧
      ∀ j : Fin 2, generatedRoot.w_38_0 ctx 0 0 •
          ![prfTopR tagRefRhs0 hashModel (generatedRoot.w_87_0 ctx) (Int.fdiv (x : Nat) 2)
              (Int.fmod (x : Nat) 2) 0 0,
            prfTopR tagRefRhs0 hashModel (generatedRoot.w_87_0 ctx) (Int.fdiv (x : Nat) 2)
              (Int.fmod (x : Nat) 2) 0 1] j +
        ![generatedRoot.w_172_0 ctx x, generatedRoot.w_174_0 ctx x] j =
        (y 0 0 * unitPair (generatedRoot.w_38_0 ctx 0 0) j) • G := by
  have F2 := (generatedRoot.facts ctx hbody).c2
  obtain ⟨w, hb⟩ := F2.h100_48 x
  set c : parallel_generatedRoot_100.Ctx backend hashModel params x := ⟨_, w⟩ with hc
  have F0 := (parallel_generatedRoot_100.facts c hb).c0
  have hout := (parallel_generatedRoot_100.facts c hb).c9.hout
  simp only [parallel_generatedRoot_100.outs, Prod.mk.injEq] at hout
  obtain ⟨G, hG, ht0, ht1, hrel⟩ := rhs_member_ref (F0.h18_3 0)
  refine ⟨parallel_generatedRoot_100.w_17_0 c 0, G, F0.h17_0 0, hG, fun j ↦ ?_⟩
  have hpack : ∀ {f : Fin 2 → Fin 1 → ExactMatrix modulus_0 8 1 25} {one : Int}
      {o : ExactMatrix modulus_0 8 1 25}, one = 1 →
      (∃ (w4 : Fin 1 → ExactMatrix modulus_0 8 1 25) (w6 : ExactMatrix modulus_0 8 1 25),
        one ≠ 0 ∧ 0 ≤ ((x.val : Nat) : Int) / one ∧ ((x.val : Nat) : Int) / one < 2 ∧
        familyGetDynamic f (((x.val : Nat) : Int) / one) w4 ∧ one ≠ 0 ∧
        0 ≤ ((x.val : Nat) : Int) % one ∧ ((x.val : Nat) : Int) % one < 1 ∧
        familyGetDynamic w4 (((x.val : Nat) : Int) % one) w6 ∧ o = w6) → o = f x 0 := by
    intro f one o hone h
    obtain ⟨w4, w6, -, -, -, h1, -, -, -, h2, rfl⟩ := h
    subst hone
    simp only [Int.ediv_one, Int.emod_one] at h1 h2
    exact pack_one_eq h1 h2
  have F4 := (generatedRoot.facts ctx hbody).c4
  have F5 := (generatedRoot.facts ctx hbody).c5
  have e172 := hpack rfl (F4.h172_0 x)
  have e174 := hpack rfl (F5.h174_0 x)
  dsimp only at e172 e174
  rw [e172, e174, hout.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
    hout.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1]
  have h := hrel j
  simp only at ht0 ht1 h
  rw [ht0, ht1] at h
  exact h

/-- **The instance's `y`** is the monomial `X^(2 y[x / 2])` of the exported `y` table. -/
theorem ref_y {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {x : Nat} {ytab : Fin 2 → Int} {y : ExactMatrix modulus_0 8 1 1}
    (h : parallel_parallel_generatedRoot_100_17 backend hashModel params x 0
      (ytab, (((x : Nat) : Int) / 2 * 1, ())) y) (hx : x < 2)
    (h0 : 0 ≤ ytab ⟨x / 2, by omega⟩) (h1 : ytab ⟨x / 2, by omega⟩ ≤ 1) :
    y 0 0 = reducePoly modulus_0 8 (Xe (2 * (ytab ⟨x / 2, by omega⟩).toNat)) := by
  obtain ⟨⟨w5, w81, w82⟩, hc⟩ := h
  obtain ⟨-, -, hget, -, hiter, rfl⟩ := hc
  obtain ⟨p, hp, rfl⟩ := hget
  have hp1 : p = ⟨x / 2, by omega⟩ := Fin.ext (by simp at hp ⊢; omega)
  have hstep := LHProof.iterRuns_one' hiter
  simp only [scope_1196, scope_1196.constraints_0, Prod.mk.injEq] at hstep
  obtain ⟨-, hw, -⟩ := hstep
  have hw' : w82 = 1 := by rw [hw]; simp
  dsimp only
  rw [hp1, hw', show ytab ⟨x / 2, by omega⟩ * 1 * 2 =
      ((2 * (ytab ⟨x / 2, by omega⟩).toNat : Nat) : Int) by push_cast; omega,
    RefreshTopProof.Gen.multiplyMonomial_eq_gen _ (by omega)]
  simp

end Stage_obfuscate
