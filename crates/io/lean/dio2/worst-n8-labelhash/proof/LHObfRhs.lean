import LHObfLast

/-!
# The obfuscation's right-hand side of the last step

`rhs_member` (`LHObfLast`) is the relation of one RHS member of the last step's chunk. The root
publishes the bottom rows of chunk `x` as member `x` of `w_41` and `w_43`
(`dio2/last/rhs/RhsId(0)/family.{0,1}`); the top rows are hash samples that the evaluator samples
again (`rhsTop`).
-/

set_option maxHeartbeats 4000000
set_option autoImplicit false

namespace LHProof

open Mxx.Primitives MxxRuntime

/-- The top row `k` of the last step's RHS of chunk `x`, sampled from the hash key `seed`. -/
noncomputable def rhsTop (hashModel : HashModel) (seed : ByteArray) (x : Int) (k : Int) :
    ExactMatrix Stage_obfuscate.modulus_0 8 1 25 :=
  hashModel.sample Stage_obfuscate.modulus_0 8 1 25 seed (MxxRuntime.completeHashTag ([114, 110, 115, 45, 98, 103, 103, 47, 114, 104, 115, 47, 82, 104, 115, 73, 100, 40, 48, 41, 47, 48, 47, 49]) ([.bytes [112, 97, 114, 97, 109, 101, 116, 101, 114, 115], .decimal (113107624228963781594181033493101362863303517002274961336238933002853352749086), .bytes [112, 114, 111, 103, 114, 97, 109], .decimal (69651077346313943864396058020757492305254423511695592355057284522313460167605), .bytes [109, 101, 109, 98, 101, 114], .integer (0), .bytes [100, 111, 109, 97, 105, 110], .u64Le (1), .u64Le x, .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (k)]))

/-- A packed family of one-member chunks: member `x` is the chunk `x`'s member. -/
theorem pack_one_eq {α : Type} {f : Fin 2 → Fin 1 → α} {x : Fin 2} {w : Fin 1 → α} {o : α}
    (hdiv : familyGetDynamic f ((x.val : Nat) : Int) w)
    (hmod : familyGetDynamic w (0 : Int) o) : o = f x 0 := by
  obtain ⟨p, hp, rfl⟩ := hdiv
  obtain ⟨r, hr, rfl⟩ := hmod
  have e1 : p = x := Fin.ext (by omega)
  have e2 : r = 0 := Fin.ext (by omega)
  rw [e1, e2]

/-- One iteration of a loop. -/
theorem iterRuns_one' {S : Type} {body : Nat → S → S → Prop} {init final : S}
    (h : MxxIR.IterRuns body (Int.toNat 1) init final) : body 0 init final := by
  obtain ⟨cur, h0, h1⟩ := MxxIR.IterRuns.step_of_succ h
  cases h0
  exact h1

end LHProof

namespace Stage_obfuscate

open Mxx.Primitives MxxRuntime MxxExponentLut LHProof

/-- **The RHS of the last step** as the obfuscation publishes it: for chunk `x`,
`t̄ (top₀, top₁) + (w_41 x, w_43 x) = y_x (t̄, 1) G`, with `top_k = rhsTop` of the last hash key and
`y_x` the chunk's exported `y` monomial. -/
theorem last_rhs0 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} (ctx : generatedRoot.Ctx backend hashModel params)
    {outputs : (generatedRoot.OutputType)}
    (hbody : generatedRoot.body backend hashModel params ctx.inputs outputs ctx.witness)
    (x : Fin 2) : ∃ (y : ExactMatrix modulus_0 8 1 1) (G : ExactMatrix modulus_0 8 1 25),
      parallel_parallel_generatedRoot_58_10 backend hashModel params x 0
        (generatedRoot.w_53_0 ctx, (1, ())) y ∧
      gadgetMatrixRuns backend 4096 25 G ∧
      ∀ j : Fin 2, generatedRoot.w_38_0 ctx 0 0 •
          ![rhsTop hashModel (generatedRoot.w_51_0 ctx) x 0,
            rhsTop hashModel (generatedRoot.w_51_0 ctx) x 1] j +
        ![generatedRoot.w_76_0 ctx x, generatedRoot.w_78_0 ctx x] j =
        (y 0 0 * unitPair (generatedRoot.w_38_0 ctx 0 0) j) • G := by
  have F := (generatedRoot.facts ctx hbody).c1
  obtain ⟨w23, hb23⟩ := F.h58_14 x
  obtain ⟨c, hbc, hcin⟩ : ∃ c : parallel_generatedRoot_58.Ctx backend hashModel params x,
      parallel_generatedRoot_58.body backend hashModel params x c.inputs _ c.witness ∧
        (c.inputs.1 = generatedRoot.w_51_0 ctx ∧ c.inputs.2.1 = generatedRoot.w_38_0 ctx ∧
          c.inputs.2.2.2.1 = generatedRoot.w_53_0 ctx) :=
    ⟨⟨_, w23⟩, hb23, rfl, rfl, rfl⟩
  have F23 := parallel_generatedRoot_58.facts c hbc
  have hrhs := F23.c0.h11_3 0
  have hy := F23.c0.h10_0 0
  obtain ⟨top0, top1, G4, G5, h0, h1, hG, hreb, hout11⟩ := hrhs
  have hmem := rhs_member (F23.c0.h11_3 0)
  obtain ⟨G, hG', hrel⟩ := hmem
  have hout := F23.c9.hout
  simp only [parallel_generatedRoot_58.outs, Prod.mk.injEq] at hout
  have hw0 : parallel_generatedRoot_58.w_0_0 c = generatedRoot.w_51_0 ctx := hcin.1
  have hw1 : parallel_generatedRoot_58.w_1_0 c = generatedRoot.w_38_0 ctx := hcin.2.1
  have hw7 : parallel_generatedRoot_58.w_7_0 c = generatedRoot.w_53_0 ctx := hcin.2.2
  refine ⟨parallel_generatedRoot_58.w_10_0 c 0, G, ?_, hG', fun j ↦ ?_⟩
  · rw [← hw7]
    exact hy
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
  have F1 := (generatedRoot.facts ctx hbody).c2
  have e41 := hpack rfl (F1.h76_0 x)
  have e43 := hpack rfl (F1.h78_0 x)
  dsimp only at e41 e43
  rw [e41, e43, hout.2.2.2.2.2.2.2.2.1, hout.2.2.2.2.2.2.2.2.2.1]
  have ht0 : rhsTop hashModel (generatedRoot.w_51_0 ctx) x 0 =
      parallel_generatedRoot_58.w_11_0 c 0 := by
    simp only [Prod.mk.injEq] at hout11
    rw [hout11.1, h0.2.2]
    show _ = hashModel.sample _ _ _ _ (parallel_generatedRoot_58.w_0_0 c) _
    rw [hw0]
    rfl
  have ht1 : rhsTop hashModel (generatedRoot.w_51_0 ctx) x 1 =
      parallel_generatedRoot_58.w_11_1 c 0 := by
    simp only [Prod.mk.injEq] at hout11
    rw [hout11.2.1, h1.2.2]
    show _ = hashModel.sample _ _ _ _ (parallel_generatedRoot_58.w_0_0 c) _
    rw [hw0]
    rfl
  rw [ht0, ht1, ← hw1]
  exact hrel j

/-- **The chunk's `y`** is the monomial `X^(2 y₁)` of the exported `y` table's member `1`. -/
theorem last_y {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {x : Nat} {ytab : Fin 2 → Int} {y : ExactMatrix modulus_0 8 1 1}
    (h : parallel_parallel_generatedRoot_58_10 backend hashModel params x 0 (ytab, (1, ())) y)
    (h0 : 0 ≤ ytab 1) (h1 : ytab 1 ≤ 1) :
    y 0 0 = reducePoly modulus_0 8 (Xe (2 * (ytab 1).toNat)) := by
  obtain ⟨⟨w5, w81, w82⟩, hc⟩ := h
  obtain ⟨-, -, hget, -, hiter, rfl⟩ := hc
  obtain ⟨p, hp, rfl⟩ := hget
  have hp1 : p = 1 := Fin.ext (by simp at hp; omega)
  subst hp1
  have hstep := LHProof.iterRuns_one' hiter
  simp only [scope_1188, scope_1188.constraints_0, Prod.mk.injEq] at hstep
  obtain ⟨-, hw, -⟩ := hstep
  have hw' : w82 = 1 := by rw [hw]; simp
  dsimp only
  rw [hw', show ytab 1 * 1 * 2 = ((2 * (ytab 1).toNat : Nat) : Int) by push_cast; omega,
    RefreshTopProof.Gen.multiplyMonomial_eq_gen _ (by omega)]
  simp

end Stage_obfuscate
