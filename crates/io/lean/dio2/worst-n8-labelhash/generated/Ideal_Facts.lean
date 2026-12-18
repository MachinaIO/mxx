import Ideal

set_option maxRecDepth 16384
set_option maxHeartbeats 2000000
set_option linter.unusedVariables false

-- The wire types repeat the ring modulus `X ^ n + 1`; unfolding it while checking a
-- projection against its field type expands it at the ring dimension.
attribute [local irreducible] Mxx.Primitives.negacyclicModulus

noncomputable section

namespace Ideal

set_option genInjectivity false in
set_option genSizeOf false in
structure sequential_generatedRoot_4.Ctx (params : Params) (i_0 : Nat) where
  inputs : Int × (Fin 8 → Int) × (Fin 2 → Int) × (Fin 2 → Int) × Unit
  witness : sequential_generatedRoot_4.Witness

section
variable {params : Params} {i_0 : Nat}
local notation "sequential_generatedRoot_4Ctx" => (sequential_generatedRoot_4.Ctx params i_0)

def sequential_generatedRoot_4.w_3_0  (ctx : sequential_generatedRoot_4Ctx) : Int :=
  ctx.inputs.1

def sequential_generatedRoot_4.w_0_0  (ctx : sequential_generatedRoot_4Ctx) : Fin 8 → Int :=
  ctx.inputs.2.1

def sequential_generatedRoot_4.w_4_0  (ctx : sequential_generatedRoot_4Ctx) : Fin 2 → Int :=
  ctx.inputs.2.2.1

def sequential_generatedRoot_4.w_7_0  (ctx : sequential_generatedRoot_4Ctx) : Fin 2 → Int :=
  ctx.inputs.2.2.2.1

def sequential_generatedRoot_4.w_1_0  (ctx : sequential_generatedRoot_4Ctx) : Int :=
  (Int.ofNat i_0)

def sequential_generatedRoot_4.w_2_0  (ctx : sequential_generatedRoot_4Ctx) : Fin 4 → Int :=
  ctx.witness.w_2_0

def sequential_generatedRoot_4.w_5_0  (ctx : sequential_generatedRoot_4Ctx) : Int :=
  ctx.witness.w_5_0

def sequential_generatedRoot_4.w_6_0  (ctx : sequential_generatedRoot_4Ctx) : Int :=
  ((sequential_generatedRoot_4.w_3_0 ctx) + (sequential_generatedRoot_4.w_5_0 ctx))

def sequential_generatedRoot_4.w_8_0  (ctx : sequential_generatedRoot_4Ctx) : Int :=
  1

def sequential_generatedRoot_4.w_9_0  (ctx : sequential_generatedRoot_4Ctx) : Int :=
  ((sequential_generatedRoot_4.w_1_0 ctx) * (sequential_generatedRoot_4.w_8_0 ctx))

def sequential_generatedRoot_4.w_10_0  (ctx : sequential_generatedRoot_4Ctx) : Int :=
  0

def sequential_generatedRoot_4.w_11_0  (ctx : sequential_generatedRoot_4Ctx) : Int :=
  ((sequential_generatedRoot_4.w_9_0 ctx) + (sequential_generatedRoot_4.w_10_0 ctx))

def sequential_generatedRoot_4.w_12_0  (ctx : sequential_generatedRoot_4Ctx) : Int :=
  ctx.witness.w_12_0

def sequential_generatedRoot_4.w_13_0  (ctx : sequential_generatedRoot_4Ctx) : Int :=
  1

def sequential_generatedRoot_4.w_14_0  (ctx : sequential_generatedRoot_4Ctx) : Int :=
  ((sequential_generatedRoot_4.w_12_0 ctx) * (sequential_generatedRoot_4.w_13_0 ctx))

def sequential_generatedRoot_4.w_15_0  (ctx : sequential_generatedRoot_4Ctx) : Int :=
  ((sequential_generatedRoot_4.w_6_0 ctx) + (sequential_generatedRoot_4.w_14_0 ctx))

def sequential_generatedRoot_4.w_16_0  (ctx : sequential_generatedRoot_4Ctx) : Int :=
  ctx.witness.w_16_0

def sequential_generatedRoot_4.outs  (ctx : sequential_generatedRoot_4Ctx) : Int :=
  (sequential_generatedRoot_4.w_16_0 ctx)

structure sequential_generatedRoot_4.Facts_0  (ctx : sequential_generatedRoot_4Ctx) (outputs : Int) : Prop where
  t0 : (4) = 4
  h2_0 : (∀ i : Fin 4, parallel_sequential_generatedRoot_4_2 params i_0 i ((sequential_generatedRoot_4.w_0_0 ctx), ((sequential_generatedRoot_4.w_1_0 ctx), ())) ((sequential_generatedRoot_4.w_2_0 ctx) i))
  h1_0 : 0 ≤ (sequential_generatedRoot_4.w_1_0 ctx)
  h1_0_1 : (sequential_generatedRoot_4.w_1_0 ctx) < 2
  h5_0 : MxxRuntime.familyGetDynamic (sequential_generatedRoot_4.w_4_0 ctx) (sequential_generatedRoot_4.w_1_0 ctx) (sequential_generatedRoot_4.w_5_0 ctx)
  h11_0 : 0 ≤ (sequential_generatedRoot_4.w_11_0 ctx)
  h11_0_1 : (sequential_generatedRoot_4.w_11_0 ctx) < 2
  h12_0 : MxxRuntime.familyGetDynamic (sequential_generatedRoot_4.w_7_0 ctx) (sequential_generatedRoot_4.w_11_0 ctx) (sequential_generatedRoot_4.w_12_0 ctx)
  h15_0 : 0 ≤ (sequential_generatedRoot_4.w_15_0 ctx)
  h15_0_1 : (sequential_generatedRoot_4.w_15_0 ctx) < 4
  h16_0 : MxxRuntime.familyGetDynamic (sequential_generatedRoot_4.w_2_0 ctx) (sequential_generatedRoot_4.w_15_0 ctx) (sequential_generatedRoot_4.w_16_0 ctx)
  hout : outputs = sequential_generatedRoot_4.outs ctx

theorem sequential_generatedRoot_4.facts_0  {ctx : sequential_generatedRoot_4Ctx} {outputs : Int}
    (h : sequential_generatedRoot_4.constraints_0 params i_0 (sequential_generatedRoot_4.w_0_0 ctx) (sequential_generatedRoot_4.w_4_0 ctx) (sequential_generatedRoot_4.w_7_0 ctx) (sequential_generatedRoot_4.w_1_0 ctx) (sequential_generatedRoot_4.w_2_0 ctx) (sequential_generatedRoot_4.w_5_0 ctx) (sequential_generatedRoot_4.w_11_0 ctx) (sequential_generatedRoot_4.w_12_0 ctx) (sequential_generatedRoot_4.w_15_0 ctx) (sequential_generatedRoot_4.w_16_0 ctx) outputs) :
    sequential_generatedRoot_4.Facts_0 ctx outputs :=
  ⟨h.1, h.2.1, h.2.2.1, h.2.2.2.1, h.2.2.2.2.1, h.2.2.2.2.2.1, h.2.2.2.2.2.2.1, h.2.2.2.2.2.2.2.1, h.2.2.2.2.2.2.2.2.1, h.2.2.2.2.2.2.2.2.2.1, h.2.2.2.2.2.2.2.2.2.2.1, h.2.2.2.2.2.2.2.2.2.2.2⟩

structure sequential_generatedRoot_4.Facts  (ctx : sequential_generatedRoot_4Ctx) (outputs : Int) : Prop where
  c0 : sequential_generatedRoot_4.Facts_0 ctx outputs

theorem sequential_generatedRoot_4.facts  (ctx : sequential_generatedRoot_4Ctx) {outputs : Int}
    (h : sequential_generatedRoot_4.body params i_0 ctx.inputs outputs ctx.witness) :
    sequential_generatedRoot_4.Facts ctx outputs :=
  have t0 := h
  have r0 := sequential_generatedRoot_4.facts_0 (ctx := ctx) (outputs := outputs) t0
  ⟨r0⟩

end

set_option genInjectivity false in
set_option genSizeOf false in
structure generatedRoot.Ctx (params : Params) where
  inputs : Int × (Fin 8 → Int) × (Fin 2 → Int) × (Fin 2 → Int) × Unit
  witness : generatedRoot.Witness

section
variable {params : Params}
local notation "generatedRootCtx" => (generatedRoot.Ctx params)

def generatedRoot.w_0_0  (ctx : generatedRootCtx) : Int :=
  ctx.inputs.1

def generatedRoot.w_1_0  (ctx : generatedRootCtx) : Fin 8 → Int :=
  ctx.inputs.2.1

def generatedRoot.w_2_0  (ctx : generatedRootCtx) : Fin 2 → Int :=
  ctx.inputs.2.2.1

def generatedRoot.w_3_0  (ctx : generatedRootCtx) : Fin 2 → Int :=
  ctx.inputs.2.2.2.1

def generatedRoot.w_4_0  (ctx : generatedRootCtx) : Int :=
  ctx.witness.w_4_0

def generatedRoot.outs  (ctx : generatedRootCtx) : Int :=
  (generatedRoot.w_4_0 ctx)

structure generatedRoot.Facts_0  (ctx : generatedRootCtx) (outputs : Int) : Prop where
  t0 : 0 ≤ (2)
  h4_0 : MxxIR.IterRuns (fun (i : Nat) (current next : Int) => sequential_generatedRoot_4 params i (current, ((generatedRoot.w_1_0 ctx), ((generatedRoot.w_2_0 ctx), ((generatedRoot.w_3_0 ctx), ())))) next) (Int.toNat (2)) (generatedRoot.w_0_0 ctx) (generatedRoot.w_4_0 ctx)
  hout : outputs = generatedRoot.outs ctx

theorem generatedRoot.facts_0  {ctx : generatedRootCtx} {outputs : Int}
    (h : generatedRoot.constraints_0 params (generatedRoot.w_0_0 ctx) (generatedRoot.w_1_0 ctx) (generatedRoot.w_2_0 ctx) (generatedRoot.w_3_0 ctx) (generatedRoot.w_4_0 ctx) outputs) :
    generatedRoot.Facts_0 ctx outputs :=
  ⟨h.1, h.2.1, h.2.2⟩

structure generatedRoot.Facts  (ctx : generatedRootCtx) (outputs : Int) : Prop where
  c0 : generatedRoot.Facts_0 ctx outputs

theorem generatedRoot.facts  (ctx : generatedRootCtx) {outputs : Int}
    (h : generatedRoot.body params ctx.inputs outputs ctx.witness) :
    generatedRoot.Facts ctx outputs :=
  have t0 := h
  have r0 := generatedRoot.facts_0 (ctx := ctx) (outputs := outputs) t0
  ⟨r0⟩

end

end Ideal

end
