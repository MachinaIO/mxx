import LHObfSwitchHelper
import LHRefSwitch

/-! The actual published helper switching rows, whose coefficient is one. -/
set_option maxHeartbeats 4000000
set_option autoImplicit false
namespace Stage_obfuscate
open Mxx.Primitives MxxRuntime MxxExponentLut LHProof
/-- **The switching ciphertexts of LUT `helper`**: branch `i` satisfies
`σ_i(t) b₀ + b₁ = C_i (t, 1) G` for the payload secret `t = tp`. -/
theorem switching_helper {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} (ctx : generatedRoot.Ctx backend hashModel params) (x : Fin 2)
    (c : parallel_generatedRoot_100.Ctx backend hashModel params x)
    {outs : parallel_generatedRoot_100.OutputType}
    (hc : parallel_generatedRoot_100.body backend hashModel params x c.inputs outs c.witness)
    (hc1 : c.inputs.2.1 = generatedRoot.w_38_0 ctx) {tp : ErrorPoly 8}
    (htp : generatedRoot.w_38_0 ctx = fun _ _ ↦ reducePoly modulus_0 8 tp)
    {G : ExactMatrix modulus_0 8 1 25} (hG : gadgetMatrixRuns backend 4096 25 G) (i : Fin 7)
    (hodd : Odd (MxxIR.selectInt (Int.ofNat i) [3, 5, 7, 9, 11, 13, 15]).toNat) (j : Fin 2) :
    reducePoly modulus_0 8 (substitution
        (MxxIR.selectInt (Int.ofNat i) [3, 5, 7, 9, 11, 13, 15]).toNat hodd tp) •
        ![parallel_generatedRoot_100.w_12_0 c i, parallel_generatedRoot_100.w_12_1 c i] j +
      ![parallel_generatedRoot_100.w_12_2 c i, parallel_generatedRoot_100.w_12_3 c i] j =
      reducePoly modulus_0 8 (unitPair tp j) • G := by
  have C0 := (parallel_generatedRoot_100.facts c hc).c0
  obtain ⟨σt, G', haut, hG', tab, w11, htab, hloop, hrel⟩ := switch_branch_helper (C0.h12_3 i)
  have e1 : parallel_generatedRoot_100.w_1_0 c = fun _ _ ↦ reducePoly modulus_0 8 tp := by
    rw [← htp, ← hc1]
    rfl
  simp only [e1] at haut hrel
  have hσ := RefreshTopProof.Gen.ringAutomorphism_poly (by norm_num [modulus_0]) (by norm_num) hodd haut
  have hσ' : σt = reducePoly modulus_0 8
      (substitution (MxxIR.selectInt (Int.ofNat i) [3, 5, 7, 9, 11, 13, 15]).toNat hodd tp) :=
    congrFun (congrFun hσ 0) 0
  rw [MxxExponentLut.gadgetMatrixRuns_unique hG' hG, hσ'] at hrel
  have hw := helper_coef i.isLt htab hloop
  have h := hrel j
  rw [hw, one_mul] at h
  fin_cases j <;> simpa [unitPair] using h

/-- Member `7 x + i` of a flattening of `f` (seven members per instance) is `f x i`. -/
theorem pack_eq7 {α : Type} {M : Nat} {f : Fin M → Fin 7 → α} {x : Fin M} {i : Fin 7}
    {w : Fin 7 → α} {o : α}
    (hdiv : familyGetDynamic f (((7 * x.val + i.val : Nat) : Int) / 7) w)
    (hmod : familyGetDynamic w (((7 * x.val + i.val : Nat) : Int) % 7) o) : o = f x i := by
  obtain ⟨p, hp, rfl⟩ := hdiv
  obtain ⟨r, hr, rfl⟩ := hmod
  have hx := x.isLt
  have hi := i.isLt
  have e1 : p = x := Fin.ext (by omega)
  have e2 : r = i := Fin.ext (by omega)
  rw [e1, e2]

/-- **The published switching ciphertexts of the refresh LUT `helper`**: branch `i` of instance `x`,
member `7 x + i` of the packed families `w_142`, `w_144`, `w_146`, `w_148`. -/
theorem refresh_switching_helper {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} (ctx : generatedRoot.Ctx backend hashModel params)
    {outputs : generatedRoot.OutputType}
    (hbody : generatedRoot.body backend hashModel params ctx.inputs outputs ctx.witness)
    (x : Fin 2) (i : Fin 7) {tp : ErrorPoly 8}
    (htp : generatedRoot.w_38_0 ctx = fun _ _ ↦ reducePoly modulus_0 8 tp)
    {G : ExactMatrix modulus_0 8 1 25} (hG : gadgetMatrixRuns backend 4096 25 G)
    (hodd : Odd (MxxIR.selectInt (Int.ofNat i) [3, 5, 7, 9, 11, 13, 15]).toNat) (j : Fin 2) :
    reducePoly modulus_0 8 (substitution
        (MxxIR.selectInt (Int.ofNat i) [3, 5, 7, 9, 11, 13, 15]).toNat hodd tp) •
        ![generatedRoot.w_142_0 ctx ⟨7 * x + i, by omega⟩, generatedRoot.w_144_0 ctx ⟨7 * x + i, by omega⟩] j +
      ![generatedRoot.w_146_0 ctx ⟨7 * x + i, by omega⟩, generatedRoot.w_148_0 ctx ⟨7 * x + i, by omega⟩] j =
      reducePoly modulus_0 8 (unitPair tp j) • G := by
  have F2 := (generatedRoot.facts ctx hbody).c2
  have F3 := (generatedRoot.facts ctx hbody).c4
  obtain ⟨w, hb⟩ := F2.h100_48 x
  have hsw := switching_helper ctx x ⟨_, w⟩ hb rfl htp hG i hodd j
  have hout := ((parallel_generatedRoot_100.facts (⟨_, w⟩ : parallel_generatedRoot_100.Ctx backend
    hashModel params x) hb).c9).hout
  simp only [parallel_generatedRoot_100.outs, Prod.mk.injEq] at hout
  have hpack : ∀ {f : Fin 2 → Fin 7 → ExactMatrix modulus_0 8 1 25} {eight : Int}
      {o : ExactMatrix modulus_0 8 1 25} (N : Nat),
      eight = 7 → (∃ (w4 : Fin 7 → ExactMatrix modulus_0 8 1 25) (w6 : ExactMatrix modulus_0 8 1 25),
        (eight ≠ 0 ∧ 0 ≤ ((7 * x.val + i.val : Nat) : Int) / eight ∧ ((7 * x.val + i.val : Nat) : Int) / eight < 2 ∧
          familyGetDynamic f (((7 * x.val + i.val : Nat) : Int) / eight) w4 ∧ eight ≠ 0 ∧
          0 ≤ ((7 * x.val + i.val : Nat) : Int) % eight ∧ ((7 * x.val + i.val : Nat) : Int) % eight < 7 ∧
          familyGetDynamic w4 (((7 * x.val + i.val : Nat) : Int) % eight) w6 ∧ o = w6)) →
        o = f x i := by
    intro f eight o _ hfour h
    obtain ⟨w4, w6, -, -, -, h1, -, -, -, h2, rfl⟩ := h
    subst hfour
    exact pack_eq7 h1 h2
  have e142 := hpack (f := generatedRoot.w_100_20 ctx) 0 rfl (F3.h142_0 ⟨7 * x + i, by omega⟩)
  have e144 := hpack (f := generatedRoot.w_100_21 ctx) 0 rfl (F3.h144_0 ⟨7 * x + i, by omega⟩)
  have e146 := hpack (f := generatedRoot.w_100_22 ctx) 0 rfl (F3.h146_0 ⟨7 * x + i, by omega⟩)
  have e148 := hpack (f := generatedRoot.w_100_23 ctx) 0 rfl (F3.h148_0 ⟨7 * x + i, by omega⟩)
  rw [e142, e144, e146, e148, hout.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hout.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hout.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hout.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1]
  exact hsw


end Stage_obfuscate
