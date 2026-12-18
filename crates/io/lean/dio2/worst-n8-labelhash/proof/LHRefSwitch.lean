import LHObfSwitchStep
import LHObfSwitchMono
import LHObfSwitchMonoStep
import LHObfLast

/-!
# The published switching ciphertexts of the refresh LUTs

The refreshing loop (`parallel_generatedRoot_100`, one lane per refreshing instance `x`) returns
each LUT's branches `b_i` (eight per instance); the obfuscation publishes them flattened, branch
`i` of instance `x` as member `8 x + i` of four packed families. `refresh_switching_r10`: the
published members satisfy `switching_r10`'s relation.
-/

set_option maxHeartbeats 4000000
set_option autoImplicit false

namespace Stage_obfuscate

open Mxx.Primitives MxxRuntime MxxExponentLut LHProof

/-- Member `8 x + i` of a flattening of `f` (eight members per instance) is `f x i`. -/
theorem pack_eq8 {α : Type} {M : Nat} {f : Fin M → Fin 8 → α} {x : Fin M} {i : Fin 8}
    {w : Fin 8 → α} {o : α}
    (hdiv : familyGetDynamic f (((8 * x.val + i.val : Nat) : Int) / 8) w)
    (hmod : familyGetDynamic w (((8 * x.val + i.val : Nat) : Int) % 8) o) : o = f x i := by
  obtain ⟨p, hp, rfl⟩ := hdiv
  obtain ⟨r, hr, rfl⟩ := hmod
  have hx := x.isLt
  have hi := i.isLt
  have e1 : p = x := Fin.ext (by omega)
  have e2 : r = i := Fin.ext (by omega)
  rw [e1, e2]

/-- **The published switching ciphertexts of the refresh LUT `r10`**: branch `i` of instance `x`,
member `8 x + i` of the packed families `w_126`, `w_128`, `w_130`, `w_132`. -/
theorem refresh_switching_r10 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} (ctx : generatedRoot.Ctx backend hashModel params)
    {outputs : generatedRoot.OutputType}
    (hbody : generatedRoot.body backend hashModel params ctx.inputs outputs ctx.witness)
    (x : Fin 2) (i : Fin 8) {tp : ErrorPoly 8}
    (htp : generatedRoot.w_38_0 ctx = fun _ _ ↦ reducePoly modulus_0 8 tp)
    {G : ExactMatrix modulus_0 8 1 25} (hG : gadgetMatrixRuns backend 4096 25 G)
    (hodd : Odd (MxxIR.selectInt (Int.ofNat i) [1, 3, 5, 7, 9, 11, 13, 15]).toNat) (j : Fin 2) :
    reducePoly modulus_0 8 (substitution
        (MxxIR.selectInt (Int.ofNat i) [1, 3, 5, 7, 9, 11, 13, 15]).toNat hodd tp) •
        ![generatedRoot.w_126_0 ctx ⟨8 * x + i, by omega⟩, generatedRoot.w_128_0 ctx ⟨8 * x + i, by omega⟩] j +
      ![generatedRoot.w_130_0 ctx ⟨8 * x + i, by omega⟩, generatedRoot.w_132_0 ctx ⟨8 * x + i, by omega⟩] j =
      coef_r10 i • (reducePoly modulus_0 8 (unitPair tp j) • G) := by
  have F2 := (generatedRoot.facts ctx hbody).c2
  have F3 := (generatedRoot.facts ctx hbody).c3
  obtain ⟨w, hb⟩ := F2.h100_48 x
  have hsw := switching_r10 ctx x ⟨_, w⟩ hb rfl htp hG i hodd j
  have hout := ((parallel_generatedRoot_100.facts (⟨_, w⟩ : parallel_generatedRoot_100.Ctx backend
    hashModel params x) hb).c9).hout
  simp only [parallel_generatedRoot_100.outs, Prod.mk.injEq] at hout
  have hpack : ∀ {f : Fin 2 → Fin 8 → ExactMatrix modulus_0 8 1 25} {eight : Int}
      {o : ExactMatrix modulus_0 8 1 25} (N : Nat),
      eight = 8 → (∃ (w4 : Fin 8 → ExactMatrix modulus_0 8 1 25) (w6 : ExactMatrix modulus_0 8 1 25),
        (eight ≠ 0 ∧ 0 ≤ ((8 * x.val + i.val : Nat) : Int) / eight ∧ ((8 * x.val + i.val : Nat) : Int) / eight < 2 ∧
          familyGetDynamic f (((8 * x.val + i.val : Nat) : Int) / eight) w4 ∧ eight ≠ 0 ∧
          0 ≤ ((8 * x.val + i.val : Nat) : Int) % eight ∧ ((8 * x.val + i.val : Nat) : Int) % eight < 8 ∧
          familyGetDynamic w4 (((8 * x.val + i.val : Nat) : Int) % eight) w6 ∧ o = w6)) →
        o = f x i := by
    intro f eight o _ hfour h
    obtain ⟨w4, w6, -, -, -, h1, -, -, -, h2, rfl⟩ := h
    subst hfour
    exact pack_eq8 h1 h2
  have e126 := hpack (f := generatedRoot.w_100_12 ctx) 0 rfl (F3.h126_0 ⟨8 * x + i, by omega⟩)
  have e128 := hpack (f := generatedRoot.w_100_13 ctx) 0 rfl (F3.h128_0 ⟨8 * x + i, by omega⟩)
  have e130 := hpack (f := generatedRoot.w_100_14 ctx) 0 rfl (F3.h130_0 ⟨8 * x + i, by omega⟩)
  have e132 := hpack (f := generatedRoot.w_100_15 ctx) 0 rfl (F3.h132_0 ⟨8 * x + i, by omega⟩)
  rw [e126, e128, e130, e132, hout.2.2.2.2.2.2.2.2.2.2.2.2.1, hout.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hout.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hout.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1]
  exact hsw

/-- **The published switching ciphertexts of the refresh LUT `r8`**: branch `i` of instance `x`,
member `8 x + i` of the packed families `w_126`, `w_128`, `w_130`, `w_132`. -/
theorem refresh_switching_r8 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} (ctx : generatedRoot.Ctx backend hashModel params)
    {outputs : generatedRoot.OutputType}
    (hbody : generatedRoot.body backend hashModel params ctx.inputs outputs ctx.witness)
    (x : Fin 2) (i : Fin 8) {tp : ErrorPoly 8}
    (htp : generatedRoot.w_38_0 ctx = fun _ _ ↦ reducePoly modulus_0 8 tp)
    {G : ExactMatrix modulus_0 8 1 25} (hG : gadgetMatrixRuns backend 4096 25 G)
    (hodd : Odd (MxxIR.selectInt (Int.ofNat i) [1, 3, 5, 7, 9, 11, 13, 15]).toNat) (j : Fin 2) :
    reducePoly modulus_0 8 (substitution
        (MxxIR.selectInt (Int.ofNat i) [1, 3, 5, 7, 9, 11, 13, 15]).toNat hodd tp) •
        ![generatedRoot.w_110_0 ctx ⟨8 * x + i, by omega⟩, generatedRoot.w_112_0 ctx ⟨8 * x + i, by omega⟩] j +
      ![generatedRoot.w_114_0 ctx ⟨8 * x + i, by omega⟩, generatedRoot.w_116_0 ctx ⟨8 * x + i, by omega⟩] j =
      coef_r8 i • (reducePoly modulus_0 8 (unitPair tp j) • G) := by
  have F2 := (generatedRoot.facts ctx hbody).c2
  have F3 := (generatedRoot.facts ctx hbody).c3
  obtain ⟨w, hb⟩ := F2.h100_48 x
  have hsw := switching_r8 ctx x ⟨_, w⟩ hb rfl htp hG i hodd j
  have hout := ((parallel_generatedRoot_100.facts (⟨_, w⟩ : parallel_generatedRoot_100.Ctx backend
    hashModel params x) hb).c9).hout
  simp only [parallel_generatedRoot_100.outs, Prod.mk.injEq] at hout
  have hpack : ∀ {f : Fin 2 → Fin 8 → ExactMatrix modulus_0 8 1 25} {eight : Int}
      {o : ExactMatrix modulus_0 8 1 25} (N : Nat),
      eight = 8 → (∃ (w4 : Fin 8 → ExactMatrix modulus_0 8 1 25) (w6 : ExactMatrix modulus_0 8 1 25),
        (eight ≠ 0 ∧ 0 ≤ ((8 * x.val + i.val : Nat) : Int) / eight ∧ ((8 * x.val + i.val : Nat) : Int) / eight < 2 ∧
          familyGetDynamic f (((8 * x.val + i.val : Nat) : Int) / eight) w4 ∧ eight ≠ 0 ∧
          0 ≤ ((8 * x.val + i.val : Nat) : Int) % eight ∧ ((8 * x.val + i.val : Nat) : Int) % eight < 8 ∧
          familyGetDynamic w4 (((8 * x.val + i.val : Nat) : Int) % eight) w6 ∧ o = w6)) →
        o = f x i := by
    intro f eight o _ hfour h
    obtain ⟨w4, w6, -, -, -, h1, -, -, -, h2, rfl⟩ := h
    subst hfour
    exact pack_eq8 h1 h2
  have e126 := hpack (f := generatedRoot.w_100_4 ctx) 0 rfl (F3.h110_0 ⟨8 * x + i, by omega⟩)
  have e128 := hpack (f := generatedRoot.w_100_5 ctx) 0 rfl (F3.h112_0 ⟨8 * x + i, by omega⟩)
  have e130 := hpack (f := generatedRoot.w_100_6 ctx) 0 rfl (F3.h114_0 ⟨8 * x + i, by omega⟩)
  have e132 := hpack (f := generatedRoot.w_100_7 ctx) 0 rfl (F3.h116_0 ⟨8 * x + i, by omega⟩)
  rw [e126, e128, e130, e132, hout.2.2.2.2.1, hout.2.2.2.2.2.1, hout.2.2.2.2.2.2.1, hout.2.2.2.2.2.2.2.1]
  exact hsw

/-- **The published switching ciphertexts of the refresh LUT `r9`**: branch `i` of instance `x`,
member `8 x + i` of the packed families `w_126`, `w_128`, `w_130`, `w_132`. -/
theorem refresh_switching_r9 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} (ctx : generatedRoot.Ctx backend hashModel params)
    {outputs : generatedRoot.OutputType}
    (hbody : generatedRoot.body backend hashModel params ctx.inputs outputs ctx.witness)
    (x : Fin 2) (i : Fin 8) {tp : ErrorPoly 8}
    (htp : generatedRoot.w_38_0 ctx = fun _ _ ↦ reducePoly modulus_0 8 tp)
    {G : ExactMatrix modulus_0 8 1 25} (hG : gadgetMatrixRuns backend 4096 25 G)
    (hodd : Odd (MxxIR.selectInt (Int.ofNat i) [1, 3, 5, 7, 9, 11, 13, 15]).toNat) (j : Fin 2) :
    reducePoly modulus_0 8 (substitution
        (MxxIR.selectInt (Int.ofNat i) [1, 3, 5, 7, 9, 11, 13, 15]).toNat hodd tp) •
        ![generatedRoot.w_118_0 ctx ⟨8 * x + i, by omega⟩, generatedRoot.w_120_0 ctx ⟨8 * x + i, by omega⟩] j +
      ![generatedRoot.w_122_0 ctx ⟨8 * x + i, by omega⟩, generatedRoot.w_124_0 ctx ⟨8 * x + i, by omega⟩] j =
      coef_r9 i • (reducePoly modulus_0 8 (unitPair tp j) • G) := by
  have F2 := (generatedRoot.facts ctx hbody).c2
  have F3 := (generatedRoot.facts ctx hbody).c3
  obtain ⟨w, hb⟩ := F2.h100_48 x
  have hsw := switching_r9 ctx x ⟨_, w⟩ hb rfl htp hG i hodd j
  have hout := ((parallel_generatedRoot_100.facts (⟨_, w⟩ : parallel_generatedRoot_100.Ctx backend
    hashModel params x) hb).c9).hout
  simp only [parallel_generatedRoot_100.outs, Prod.mk.injEq] at hout
  have hpack : ∀ {f : Fin 2 → Fin 8 → ExactMatrix modulus_0 8 1 25} {eight : Int}
      {o : ExactMatrix modulus_0 8 1 25} (N : Nat),
      eight = 8 → (∃ (w4 : Fin 8 → ExactMatrix modulus_0 8 1 25) (w6 : ExactMatrix modulus_0 8 1 25),
        (eight ≠ 0 ∧ 0 ≤ ((8 * x.val + i.val : Nat) : Int) / eight ∧ ((8 * x.val + i.val : Nat) : Int) / eight < 2 ∧
          familyGetDynamic f (((8 * x.val + i.val : Nat) : Int) / eight) w4 ∧ eight ≠ 0 ∧
          0 ≤ ((8 * x.val + i.val : Nat) : Int) % eight ∧ ((8 * x.val + i.val : Nat) : Int) % eight < 8 ∧
          familyGetDynamic w4 (((8 * x.val + i.val : Nat) : Int) % eight) w6 ∧ o = w6)) →
        o = f x i := by
    intro f eight o _ hfour h
    obtain ⟨w4, w6, -, -, -, h1, -, -, -, h2, rfl⟩ := h
    subst hfour
    exact pack_eq8 h1 h2
  have e126 := hpack (f := generatedRoot.w_100_8 ctx) 0 rfl (F3.h118_0 ⟨8 * x + i, by omega⟩)
  have e128 := hpack (f := generatedRoot.w_100_9 ctx) 0 rfl (F3.h120_0 ⟨8 * x + i, by omega⟩)
  have e130 := hpack (f := generatedRoot.w_100_10 ctx) 0 rfl (F3.h122_0 ⟨8 * x + i, by omega⟩)
  have e132 := hpack (f := generatedRoot.w_100_11 ctx) 0 rfl (F3.h124_0 ⟨8 * x + i, by omega⟩)
  rw [e126, e128, e130, e132, hout.2.2.2.2.2.2.2.2.1, hout.2.2.2.2.2.2.2.2.2.1, hout.2.2.2.2.2.2.2.2.2.2.1, hout.2.2.2.2.2.2.2.2.2.2.2.1]
  exact hsw

/-- **The published switching ciphertexts of the refresh LUT `r11`**: branch `i` of instance `x`,
member `8 x + i` of the packed families `w_126`, `w_128`, `w_130`, `w_132`. -/
theorem refresh_switching_r11 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} (ctx : generatedRoot.Ctx backend hashModel params)
    {outputs : generatedRoot.OutputType}
    (hbody : generatedRoot.body backend hashModel params ctx.inputs outputs ctx.witness)
    (x : Fin 2) (i : Fin 8) {tp : ErrorPoly 8}
    (htp : generatedRoot.w_38_0 ctx = fun _ _ ↦ reducePoly modulus_0 8 tp)
    {G : ExactMatrix modulus_0 8 1 25} (hG : gadgetMatrixRuns backend 4096 25 G)
    (hodd : Odd (MxxIR.selectInt (Int.ofNat i) [1, 3, 5, 7, 9, 11, 13, 15]).toNat) (j : Fin 2) :
    reducePoly modulus_0 8 (substitution
        (MxxIR.selectInt (Int.ofNat i) [1, 3, 5, 7, 9, 11, 13, 15]).toNat hodd tp) •
        ![generatedRoot.w_134_0 ctx ⟨8 * x + i, by omega⟩, generatedRoot.w_136_0 ctx ⟨8 * x + i, by omega⟩] j +
      ![generatedRoot.w_138_0 ctx ⟨8 * x + i, by omega⟩, generatedRoot.w_140_0 ctx ⟨8 * x + i, by omega⟩] j =
      coef_r11 i • (reducePoly modulus_0 8 (unitPair tp j) • G) := by
  have F2 := (generatedRoot.facts ctx hbody).c2
  have F3 := (generatedRoot.facts ctx hbody).c3
  obtain ⟨w, hb⟩ := F2.h100_48 x
  have hsw := switching_r11 ctx x ⟨_, w⟩ hb rfl htp hG i hodd j
  have hout := ((parallel_generatedRoot_100.facts (⟨_, w⟩ : parallel_generatedRoot_100.Ctx backend
    hashModel params x) hb).c9).hout
  simp only [parallel_generatedRoot_100.outs, Prod.mk.injEq] at hout
  have hpack : ∀ {f : Fin 2 → Fin 8 → ExactMatrix modulus_0 8 1 25} {eight : Int}
      {o : ExactMatrix modulus_0 8 1 25} (N : Nat),
      eight = 8 → (∃ (w4 : Fin 8 → ExactMatrix modulus_0 8 1 25) (w6 : ExactMatrix modulus_0 8 1 25),
        (eight ≠ 0 ∧ 0 ≤ ((8 * x.val + i.val : Nat) : Int) / eight ∧ ((8 * x.val + i.val : Nat) : Int) / eight < 2 ∧
          familyGetDynamic f (((8 * x.val + i.val : Nat) : Int) / eight) w4 ∧ eight ≠ 0 ∧
          0 ≤ ((8 * x.val + i.val : Nat) : Int) % eight ∧ ((8 * x.val + i.val : Nat) : Int) % eight < 8 ∧
          familyGetDynamic w4 (((8 * x.val + i.val : Nat) : Int) % eight) w6 ∧ o = w6)) →
        o = f x i := by
    intro f eight o _ hfour h
    obtain ⟨w4, w6, -, -, -, h1, -, -, -, h2, rfl⟩ := h
    subst hfour
    exact pack_eq8 h1 h2
  have e126 := hpack (f := generatedRoot.w_100_16 ctx) 0 rfl (F3.h134_0 ⟨8 * x + i, by omega⟩)
  have e128 := hpack (f := generatedRoot.w_100_17 ctx) 0 rfl (F3.h136_0 ⟨8 * x + i, by omega⟩)
  have e130 := hpack (f := generatedRoot.w_100_18 ctx) 0 rfl (F3.h138_0 ⟨8 * x + i, by omega⟩)
  have e132 := hpack (f := generatedRoot.w_100_19 ctx) 0 rfl (F3.h140_0 ⟨8 * x + i, by omega⟩)
  rw [e126, e128, e130, e132, hout.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hout.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hout.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hout.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1]
  exact hsw

/-- **The published switching ciphertexts of the refresh LUT `r13`**: branch `i` of instance `x`,
member `8 x + i` of the packed families `w_126`, `w_128`, `w_130`, `w_132`. -/
theorem refresh_switching_r13 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} (ctx : generatedRoot.Ctx backend hashModel params)
    {outputs : generatedRoot.OutputType}
    (hbody : generatedRoot.body backend hashModel params ctx.inputs outputs ctx.witness)
    (x : Fin 2) (i : Fin 8) {tp : ErrorPoly 8}
    (htp : generatedRoot.w_38_0 ctx = fun _ _ ↦ reducePoly modulus_0 8 tp)
    {G : ExactMatrix modulus_0 8 1 25} (hG : gadgetMatrixRuns backend 4096 25 G)
    (hodd : Odd (MxxIR.selectInt (Int.ofNat i) [1, 3, 5, 7, 9, 11, 13, 15]).toNat) (j : Fin 2) :
    reducePoly modulus_0 8 (substitution
        (MxxIR.selectInt (Int.ofNat i) [1, 3, 5, 7, 9, 11, 13, 15]).toNat hodd tp) •
        ![generatedRoot.w_150_0 ctx ⟨8 * x + i, by omega⟩, generatedRoot.w_152_0 ctx ⟨8 * x + i, by omega⟩] j +
      ![generatedRoot.w_154_0 ctx ⟨8 * x + i, by omega⟩, generatedRoot.w_156_0 ctx ⟨8 * x + i, by omega⟩] j =
      coef_r13 i • (reducePoly modulus_0 8 (unitPair tp j) • G) := by
  have F2 := (generatedRoot.facts ctx hbody).c2
  have F4 := (generatedRoot.facts ctx hbody).c4
  obtain ⟨w, hb⟩ := F2.h100_48 x
  have hsw := switching_r13 ctx x ⟨_, w⟩ hb rfl htp hG i hodd j
  have hout := ((parallel_generatedRoot_100.facts (⟨_, w⟩ : parallel_generatedRoot_100.Ctx backend
    hashModel params x) hb).c9).hout
  simp only [parallel_generatedRoot_100.outs, Prod.mk.injEq] at hout
  have hpack : ∀ {f : Fin 2 → Fin 8 → ExactMatrix modulus_0 8 1 25} {eight : Int}
      {o : ExactMatrix modulus_0 8 1 25} (N : Nat),
      eight = 8 → (∃ (w4 : Fin 8 → ExactMatrix modulus_0 8 1 25) (w6 : ExactMatrix modulus_0 8 1 25),
        (eight ≠ 0 ∧ 0 ≤ ((8 * x.val + i.val : Nat) : Int) / eight ∧ ((8 * x.val + i.val : Nat) : Int) / eight < 2 ∧
          familyGetDynamic f (((8 * x.val + i.val : Nat) : Int) / eight) w4 ∧ eight ≠ 0 ∧
          0 ≤ ((8 * x.val + i.val : Nat) : Int) % eight ∧ ((8 * x.val + i.val : Nat) : Int) % eight < 8 ∧
          familyGetDynamic w4 (((8 * x.val + i.val : Nat) : Int) % eight) w6 ∧ o = w6)) →
        o = f x i := by
    intro f eight o _ hfour h
    obtain ⟨w4, w6, -, -, -, h1, -, -, -, h2, rfl⟩ := h
    subst hfour
    exact pack_eq8 h1 h2
  have e126 := hpack (f := generatedRoot.w_100_24 ctx) 0 rfl (F4.h150_0 ⟨8 * x + i, by omega⟩)
  have e128 := hpack (f := generatedRoot.w_100_25 ctx) 0 rfl (F4.h152_0 ⟨8 * x + i, by omega⟩)
  have e130 := hpack (f := generatedRoot.w_100_26 ctx) 0 rfl (F4.h154_0 ⟨8 * x + i, by omega⟩)
  have e132 := hpack (f := generatedRoot.w_100_27 ctx) 0 rfl (F4.h156_0 ⟨8 * x + i, by omega⟩)
  rw [e126, e128, e130, e132, hout.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hout.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hout.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hout.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1]
  exact hsw

end Stage_obfuscate
