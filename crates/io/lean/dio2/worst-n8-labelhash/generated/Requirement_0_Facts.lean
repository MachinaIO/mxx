import Requirement_0

set_option maxRecDepth 16384
set_option maxHeartbeats 2000000
set_option linter.unusedVariables false

-- The wire types repeat the ring modulus `X ^ n + 1`; unfolding it while checking a
-- projection against its field type expands it at the ring dimension.
attribute [local irreducible] Mxx.Primitives.negacyclicModulus

noncomputable section

namespace Requirement_0

set_option genInjectivity false in
set_option genSizeOf false in
structure sequential_generatedRoot_2.Ctx (params : Params) (i_0 : Nat) where
  inputs : Bool × (Fin 176000 → Int) × Unit
  witness : sequential_generatedRoot_2.Witness

section
variable {params : Params} {i_0 : Nat}
local notation "sequential_generatedRoot_2Ctx" => (sequential_generatedRoot_2.Ctx params i_0)

def sequential_generatedRoot_2.w_0_0  (ctx : sequential_generatedRoot_2Ctx) : Bool :=
  ctx.inputs.1

def sequential_generatedRoot_2.w_3_0  (ctx : sequential_generatedRoot_2Ctx) : Fin 176000 → Int :=
  ctx.inputs.2.1

def sequential_generatedRoot_2.w_1_0  (ctx : sequential_generatedRoot_2Ctx) : Int :=
  if (sequential_generatedRoot_2.w_0_0 ctx) then 1 else 0

def sequential_generatedRoot_2.w_2_0  (ctx : sequential_generatedRoot_2Ctx) : Int :=
  0

def sequential_generatedRoot_2.w_4_0  (ctx : sequential_generatedRoot_2Ctx) : Int :=
  (Int.ofNat i_0)

def sequential_generatedRoot_2.w_5_0  (ctx : sequential_generatedRoot_2Ctx) : Int :=
  ctx.witness.w_5_0

def sequential_generatedRoot_2.w_6_0  (ctx : sequential_generatedRoot_2Ctx) : Int :=
  1

def sequential_generatedRoot_2.w_7_0  (ctx : sequential_generatedRoot_2Ctx) : Bool :=
  decide ((sequential_generatedRoot_2.w_5_0 ctx) = (sequential_generatedRoot_2.w_6_0 ctx))

def sequential_generatedRoot_2.w_8_0  (ctx : sequential_generatedRoot_2Ctx) : Int :=
  if (sequential_generatedRoot_2.w_7_0 ctx) then 1 else 0

def sequential_generatedRoot_2.w_9_0  (ctx : sequential_generatedRoot_2Ctx) : Int :=
  ((sequential_generatedRoot_2.w_1_0 ctx) + (sequential_generatedRoot_2.w_8_0 ctx))

def sequential_generatedRoot_2.w_10_0  (ctx : sequential_generatedRoot_2Ctx) : Int :=
  2

def sequential_generatedRoot_2.w_11_0  (ctx : sequential_generatedRoot_2Ctx) : Bool :=
  decide ((sequential_generatedRoot_2.w_9_0 ctx) = (sequential_generatedRoot_2.w_10_0 ctx))

def sequential_generatedRoot_2.outs  (ctx : sequential_generatedRoot_2Ctx) : Bool :=
  (sequential_generatedRoot_2.w_11_0 ctx)

structure sequential_generatedRoot_2.Facts_0  (ctx : sequential_generatedRoot_2Ctx) (outputs : Bool) : Prop where
  t0 : 0 ≤ (2)
  h5_0 : MxxIR.IterRuns (fun (i : Nat) (current next : Int) => sequential_sequential_generatedRoot_2_5 params i_0 i (current, ((sequential_generatedRoot_2.w_3_0 ctx), ((sequential_generatedRoot_2.w_4_0 ctx), ()))) next) (Int.toNat (2)) (sequential_generatedRoot_2.w_2_0 ctx) (sequential_generatedRoot_2.w_5_0 ctx)
  hout : outputs = sequential_generatedRoot_2.outs ctx

theorem sequential_generatedRoot_2.facts_0  {ctx : sequential_generatedRoot_2Ctx} {outputs : Bool}
    (h : sequential_generatedRoot_2.constraints_0 params i_0 (sequential_generatedRoot_2.w_3_0 ctx) (sequential_generatedRoot_2.w_2_0 ctx) (sequential_generatedRoot_2.w_4_0 ctx) (sequential_generatedRoot_2.w_5_0 ctx) (sequential_generatedRoot_2.w_11_0 ctx) outputs) :
    sequential_generatedRoot_2.Facts_0 ctx outputs :=
  ⟨h.1, h.2.1, h.2.2⟩

structure sequential_generatedRoot_2.Facts  (ctx : sequential_generatedRoot_2Ctx) (outputs : Bool) : Prop where
  c0 : sequential_generatedRoot_2.Facts_0 ctx outputs

theorem sequential_generatedRoot_2.facts  (ctx : sequential_generatedRoot_2Ctx) {outputs : Bool}
    (h : sequential_generatedRoot_2.body params i_0 ctx.inputs outputs ctx.witness) :
    sequential_generatedRoot_2.Facts ctx outputs :=
  have t0 := h
  have r0 := sequential_generatedRoot_2.facts_0 (ctx := ctx) (outputs := outputs) t0
  ⟨r0⟩

end

set_option genInjectivity false in
set_option genSizeOf false in
structure sequential_generatedRoot_4.Ctx (params : Params) (i_0 : Nat) where
  inputs : Bool × (Fin 176000 → Int) × Unit
  witness : sequential_generatedRoot_4.Witness

section
variable {params : Params} {i_0 : Nat}
local notation "sequential_generatedRoot_4Ctx" => (sequential_generatedRoot_4.Ctx params i_0)

def sequential_generatedRoot_4.w_0_0  (ctx : sequential_generatedRoot_4Ctx) : Bool :=
  ctx.inputs.1

def sequential_generatedRoot_4.w_3_0  (ctx : sequential_generatedRoot_4Ctx) : Fin 176000 → Int :=
  ctx.inputs.2.1

def sequential_generatedRoot_4.w_1_0  (ctx : sequential_generatedRoot_4Ctx) : Int :=
  if (sequential_generatedRoot_4.w_0_0 ctx) then 1 else 0

def sequential_generatedRoot_4.w_2_0  (ctx : sequential_generatedRoot_4Ctx) : Int :=
  0

def sequential_generatedRoot_4.w_4_0  (ctx : sequential_generatedRoot_4Ctx) : Int :=
  (Int.ofNat i_0)

def sequential_generatedRoot_4.w_5_0  (ctx : sequential_generatedRoot_4Ctx) : Int :=
  ctx.witness.w_5_0

def sequential_generatedRoot_4.w_6_0  (ctx : sequential_generatedRoot_4Ctx) : Int :=
  1

def sequential_generatedRoot_4.w_7_0  (ctx : sequential_generatedRoot_4Ctx) : Bool :=
  decide ((sequential_generatedRoot_4.w_5_0 ctx) = (sequential_generatedRoot_4.w_6_0 ctx))

def sequential_generatedRoot_4.w_8_0  (ctx : sequential_generatedRoot_4Ctx) : Int :=
  if (sequential_generatedRoot_4.w_7_0 ctx) then 1 else 0

def sequential_generatedRoot_4.w_9_0  (ctx : sequential_generatedRoot_4Ctx) : Int :=
  ((sequential_generatedRoot_4.w_1_0 ctx) + (sequential_generatedRoot_4.w_8_0 ctx))

def sequential_generatedRoot_4.w_10_0  (ctx : sequential_generatedRoot_4Ctx) : Int :=
  2

def sequential_generatedRoot_4.w_11_0  (ctx : sequential_generatedRoot_4Ctx) : Bool :=
  decide ((sequential_generatedRoot_4.w_9_0 ctx) = (sequential_generatedRoot_4.w_10_0 ctx))

def sequential_generatedRoot_4.outs  (ctx : sequential_generatedRoot_4Ctx) : Bool :=
  (sequential_generatedRoot_4.w_11_0 ctx)

structure sequential_generatedRoot_4.Facts_0  (ctx : sequential_generatedRoot_4Ctx) (outputs : Bool) : Prop where
  t0 : 0 ≤ (2)
  h5_0 : MxxIR.IterRuns (fun (i : Nat) (current next : Int) => sequential_sequential_generatedRoot_4_5 params i_0 i (current, ((sequential_generatedRoot_4.w_3_0 ctx), ((sequential_generatedRoot_4.w_4_0 ctx), ()))) next) (Int.toNat (2)) (sequential_generatedRoot_4.w_2_0 ctx) (sequential_generatedRoot_4.w_5_0 ctx)
  hout : outputs = sequential_generatedRoot_4.outs ctx

theorem sequential_generatedRoot_4.facts_0  {ctx : sequential_generatedRoot_4Ctx} {outputs : Bool}
    (h : sequential_generatedRoot_4.constraints_0 params i_0 (sequential_generatedRoot_4.w_3_0 ctx) (sequential_generatedRoot_4.w_2_0 ctx) (sequential_generatedRoot_4.w_4_0 ctx) (sequential_generatedRoot_4.w_5_0 ctx) (sequential_generatedRoot_4.w_11_0 ctx) outputs) :
    sequential_generatedRoot_4.Facts_0 ctx outputs :=
  ⟨h.1, h.2.1, h.2.2⟩

structure sequential_generatedRoot_4.Facts  (ctx : sequential_generatedRoot_4Ctx) (outputs : Bool) : Prop where
  c0 : sequential_generatedRoot_4.Facts_0 ctx outputs

theorem sequential_generatedRoot_4.facts  (ctx : sequential_generatedRoot_4Ctx) {outputs : Bool}
    (h : sequential_generatedRoot_4.body params i_0 ctx.inputs outputs ctx.witness) :
    sequential_generatedRoot_4.Facts ctx outputs :=
  have t0 := h
  have r0 := sequential_generatedRoot_4.facts_0 (ctx := ctx) (outputs := outputs) t0
  ⟨r0⟩

end

set_option genInjectivity false in
set_option genSizeOf false in
structure sequential_generatedRoot_6.Ctx (params : Params) (i_0 : Nat) where
  inputs : Bool × (Fin 32 → Int) × Unit
  witness : sequential_generatedRoot_6.Witness

section
variable {params : Params} {i_0 : Nat}
local notation "sequential_generatedRoot_6Ctx" => (sequential_generatedRoot_6.Ctx params i_0)

def sequential_generatedRoot_6.w_0_0  (ctx : sequential_generatedRoot_6Ctx) : Bool :=
  ctx.inputs.1

def sequential_generatedRoot_6.w_3_0  (ctx : sequential_generatedRoot_6Ctx) : Fin 32 → Int :=
  ctx.inputs.2.1

def sequential_generatedRoot_6.w_1_0  (ctx : sequential_generatedRoot_6Ctx) : Int :=
  if (sequential_generatedRoot_6.w_0_0 ctx) then 1 else 0

def sequential_generatedRoot_6.w_2_0  (ctx : sequential_generatedRoot_6Ctx) : Int :=
  0

def sequential_generatedRoot_6.w_4_0  (ctx : sequential_generatedRoot_6Ctx) : Int :=
  (Int.ofNat i_0)

def sequential_generatedRoot_6.w_5_0  (ctx : sequential_generatedRoot_6Ctx) : Int :=
  ctx.witness.w_5_0

def sequential_generatedRoot_6.w_6_0  (ctx : sequential_generatedRoot_6Ctx) : Int :=
  1

def sequential_generatedRoot_6.w_7_0  (ctx : sequential_generatedRoot_6Ctx) : Bool :=
  decide ((sequential_generatedRoot_6.w_5_0 ctx) = (sequential_generatedRoot_6.w_6_0 ctx))

def sequential_generatedRoot_6.w_8_0  (ctx : sequential_generatedRoot_6Ctx) : Int :=
  if (sequential_generatedRoot_6.w_7_0 ctx) then 1 else 0

def sequential_generatedRoot_6.w_9_0  (ctx : sequential_generatedRoot_6Ctx) : Int :=
  ((sequential_generatedRoot_6.w_1_0 ctx) + (sequential_generatedRoot_6.w_8_0 ctx))

def sequential_generatedRoot_6.w_10_0  (ctx : sequential_generatedRoot_6Ctx) : Int :=
  2

def sequential_generatedRoot_6.w_11_0  (ctx : sequential_generatedRoot_6Ctx) : Bool :=
  decide ((sequential_generatedRoot_6.w_9_0 ctx) = (sequential_generatedRoot_6.w_10_0 ctx))

def sequential_generatedRoot_6.outs  (ctx : sequential_generatedRoot_6Ctx) : Bool :=
  (sequential_generatedRoot_6.w_11_0 ctx)

structure sequential_generatedRoot_6.Facts_0  (ctx : sequential_generatedRoot_6Ctx) (outputs : Bool) : Prop where
  t0 : 0 ≤ (2)
  h5_0 : MxxIR.IterRuns (fun (i : Nat) (current next : Int) => sequential_sequential_generatedRoot_6_5 params i_0 i (current, ((sequential_generatedRoot_6.w_3_0 ctx), ((sequential_generatedRoot_6.w_4_0 ctx), ()))) next) (Int.toNat (2)) (sequential_generatedRoot_6.w_2_0 ctx) (sequential_generatedRoot_6.w_5_0 ctx)
  hout : outputs = sequential_generatedRoot_6.outs ctx

theorem sequential_generatedRoot_6.facts_0  {ctx : sequential_generatedRoot_6Ctx} {outputs : Bool}
    (h : sequential_generatedRoot_6.constraints_0 params i_0 (sequential_generatedRoot_6.w_3_0 ctx) (sequential_generatedRoot_6.w_2_0 ctx) (sequential_generatedRoot_6.w_4_0 ctx) (sequential_generatedRoot_6.w_5_0 ctx) (sequential_generatedRoot_6.w_11_0 ctx) outputs) :
    sequential_generatedRoot_6.Facts_0 ctx outputs :=
  ⟨h.1, h.2.1, h.2.2⟩

structure sequential_generatedRoot_6.Facts  (ctx : sequential_generatedRoot_6Ctx) (outputs : Bool) : Prop where
  c0 : sequential_generatedRoot_6.Facts_0 ctx outputs

theorem sequential_generatedRoot_6.facts  (ctx : sequential_generatedRoot_6Ctx) {outputs : Bool}
    (h : sequential_generatedRoot_6.body params i_0 ctx.inputs outputs ctx.witness) :
    sequential_generatedRoot_6.Facts ctx outputs :=
  have t0 := h
  have r0 := sequential_generatedRoot_6.facts_0 (ctx := ctx) (outputs := outputs) t0
  ⟨r0⟩

end

set_option genInjectivity false in
set_option genSizeOf false in
structure sequential_generatedRoot_8.Ctx (params : Params) (i_0 : Nat) where
  inputs : Bool × (Fin 32 → Int) × Unit
  witness : sequential_generatedRoot_8.Witness

section
variable {params : Params} {i_0 : Nat}
local notation "sequential_generatedRoot_8Ctx" => (sequential_generatedRoot_8.Ctx params i_0)

def sequential_generatedRoot_8.w_0_0  (ctx : sequential_generatedRoot_8Ctx) : Bool :=
  ctx.inputs.1

def sequential_generatedRoot_8.w_3_0  (ctx : sequential_generatedRoot_8Ctx) : Fin 32 → Int :=
  ctx.inputs.2.1

def sequential_generatedRoot_8.w_1_0  (ctx : sequential_generatedRoot_8Ctx) : Int :=
  if (sequential_generatedRoot_8.w_0_0 ctx) then 1 else 0

def sequential_generatedRoot_8.w_2_0  (ctx : sequential_generatedRoot_8Ctx) : Int :=
  0

def sequential_generatedRoot_8.w_4_0  (ctx : sequential_generatedRoot_8Ctx) : Int :=
  (Int.ofNat i_0)

def sequential_generatedRoot_8.w_5_0  (ctx : sequential_generatedRoot_8Ctx) : Int :=
  ctx.witness.w_5_0

def sequential_generatedRoot_8.w_6_0  (ctx : sequential_generatedRoot_8Ctx) : Int :=
  1

def sequential_generatedRoot_8.w_7_0  (ctx : sequential_generatedRoot_8Ctx) : Bool :=
  decide ((sequential_generatedRoot_8.w_5_0 ctx) = (sequential_generatedRoot_8.w_6_0 ctx))

def sequential_generatedRoot_8.w_8_0  (ctx : sequential_generatedRoot_8Ctx) : Int :=
  if (sequential_generatedRoot_8.w_7_0 ctx) then 1 else 0

def sequential_generatedRoot_8.w_9_0  (ctx : sequential_generatedRoot_8Ctx) : Int :=
  ((sequential_generatedRoot_8.w_1_0 ctx) + (sequential_generatedRoot_8.w_8_0 ctx))

def sequential_generatedRoot_8.w_10_0  (ctx : sequential_generatedRoot_8Ctx) : Int :=
  2

def sequential_generatedRoot_8.w_11_0  (ctx : sequential_generatedRoot_8Ctx) : Bool :=
  decide ((sequential_generatedRoot_8.w_9_0 ctx) = (sequential_generatedRoot_8.w_10_0 ctx))

def sequential_generatedRoot_8.outs  (ctx : sequential_generatedRoot_8Ctx) : Bool :=
  (sequential_generatedRoot_8.w_11_0 ctx)

structure sequential_generatedRoot_8.Facts_0  (ctx : sequential_generatedRoot_8Ctx) (outputs : Bool) : Prop where
  t0 : 0 ≤ (2)
  h5_0 : MxxIR.IterRuns (fun (i : Nat) (current next : Int) => sequential_sequential_generatedRoot_8_5 params i_0 i (current, ((sequential_generatedRoot_8.w_3_0 ctx), ((sequential_generatedRoot_8.w_4_0 ctx), ()))) next) (Int.toNat (2)) (sequential_generatedRoot_8.w_2_0 ctx) (sequential_generatedRoot_8.w_5_0 ctx)
  hout : outputs = sequential_generatedRoot_8.outs ctx

theorem sequential_generatedRoot_8.facts_0  {ctx : sequential_generatedRoot_8Ctx} {outputs : Bool}
    (h : sequential_generatedRoot_8.constraints_0 params i_0 (sequential_generatedRoot_8.w_3_0 ctx) (sequential_generatedRoot_8.w_2_0 ctx) (sequential_generatedRoot_8.w_4_0 ctx) (sequential_generatedRoot_8.w_5_0 ctx) (sequential_generatedRoot_8.w_11_0 ctx) outputs) :
    sequential_generatedRoot_8.Facts_0 ctx outputs :=
  ⟨h.1, h.2.1, h.2.2⟩

structure sequential_generatedRoot_8.Facts  (ctx : sequential_generatedRoot_8Ctx) (outputs : Bool) : Prop where
  c0 : sequential_generatedRoot_8.Facts_0 ctx outputs

theorem sequential_generatedRoot_8.facts  (ctx : sequential_generatedRoot_8Ctx) {outputs : Bool}
    (h : sequential_generatedRoot_8.body params i_0 ctx.inputs outputs ctx.witness) :
    sequential_generatedRoot_8.Facts ctx outputs :=
  have t0 := h
  have r0 := sequential_generatedRoot_8.facts_0 (ctx := ctx) (outputs := outputs) t0
  ⟨r0⟩

end

set_option genInjectivity false in
set_option genSizeOf false in
structure sequential_generatedRoot_10.Ctx (params : Params) (i_0 : Nat) where
  inputs : Bool × (Fin 35200 → Int) × Unit
  witness : sequential_generatedRoot_10.Witness

section
variable {params : Params} {i_0 : Nat}
local notation "sequential_generatedRoot_10Ctx" => (sequential_generatedRoot_10.Ctx params i_0)

def sequential_generatedRoot_10.w_0_0  (ctx : sequential_generatedRoot_10Ctx) : Bool :=
  ctx.inputs.1

def sequential_generatedRoot_10.w_3_0  (ctx : sequential_generatedRoot_10Ctx) : Fin 35200 → Int :=
  ctx.inputs.2.1

def sequential_generatedRoot_10.w_1_0  (ctx : sequential_generatedRoot_10Ctx) : Int :=
  if (sequential_generatedRoot_10.w_0_0 ctx) then 1 else 0

def sequential_generatedRoot_10.w_2_0  (ctx : sequential_generatedRoot_10Ctx) : Int :=
  0

def sequential_generatedRoot_10.w_4_0  (ctx : sequential_generatedRoot_10Ctx) : Int :=
  (Int.ofNat i_0)

def sequential_generatedRoot_10.w_5_0  (ctx : sequential_generatedRoot_10Ctx) : Int :=
  ctx.witness.w_5_0

def sequential_generatedRoot_10.w_6_0  (ctx : sequential_generatedRoot_10Ctx) : Int :=
  1

def sequential_generatedRoot_10.w_7_0  (ctx : sequential_generatedRoot_10Ctx) : Bool :=
  decide ((sequential_generatedRoot_10.w_5_0 ctx) = (sequential_generatedRoot_10.w_6_0 ctx))

def sequential_generatedRoot_10.w_8_0  (ctx : sequential_generatedRoot_10Ctx) : Int :=
  if (sequential_generatedRoot_10.w_7_0 ctx) then 1 else 0

def sequential_generatedRoot_10.w_9_0  (ctx : sequential_generatedRoot_10Ctx) : Int :=
  ((sequential_generatedRoot_10.w_1_0 ctx) + (sequential_generatedRoot_10.w_8_0 ctx))

def sequential_generatedRoot_10.w_10_0  (ctx : sequential_generatedRoot_10Ctx) : Int :=
  2

def sequential_generatedRoot_10.w_11_0  (ctx : sequential_generatedRoot_10Ctx) : Bool :=
  decide ((sequential_generatedRoot_10.w_9_0 ctx) = (sequential_generatedRoot_10.w_10_0 ctx))

def sequential_generatedRoot_10.outs  (ctx : sequential_generatedRoot_10Ctx) : Bool :=
  (sequential_generatedRoot_10.w_11_0 ctx)

structure sequential_generatedRoot_10.Facts_0  (ctx : sequential_generatedRoot_10Ctx) (outputs : Bool) : Prop where
  t0 : 0 ≤ (2)
  h5_0 : MxxIR.IterRuns (fun (i : Nat) (current next : Int) => sequential_sequential_generatedRoot_10_5 params i_0 i (current, ((sequential_generatedRoot_10.w_3_0 ctx), ((sequential_generatedRoot_10.w_4_0 ctx), ()))) next) (Int.toNat (2)) (sequential_generatedRoot_10.w_2_0 ctx) (sequential_generatedRoot_10.w_5_0 ctx)
  hout : outputs = sequential_generatedRoot_10.outs ctx

theorem sequential_generatedRoot_10.facts_0  {ctx : sequential_generatedRoot_10Ctx} {outputs : Bool}
    (h : sequential_generatedRoot_10.constraints_0 params i_0 (sequential_generatedRoot_10.w_3_0 ctx) (sequential_generatedRoot_10.w_2_0 ctx) (sequential_generatedRoot_10.w_4_0 ctx) (sequential_generatedRoot_10.w_5_0 ctx) (sequential_generatedRoot_10.w_11_0 ctx) outputs) :
    sequential_generatedRoot_10.Facts_0 ctx outputs :=
  ⟨h.1, h.2.1, h.2.2⟩

structure sequential_generatedRoot_10.Facts  (ctx : sequential_generatedRoot_10Ctx) (outputs : Bool) : Prop where
  c0 : sequential_generatedRoot_10.Facts_0 ctx outputs

theorem sequential_generatedRoot_10.facts  (ctx : sequential_generatedRoot_10Ctx) {outputs : Bool}
    (h : sequential_generatedRoot_10.body params i_0 ctx.inputs outputs ctx.witness) :
    sequential_generatedRoot_10.Facts ctx outputs :=
  have t0 := h
  have r0 := sequential_generatedRoot_10.facts_0 (ctx := ctx) (outputs := outputs) t0
  ⟨r0⟩

end

set_option genInjectivity false in
set_option genSizeOf false in
structure sequential_generatedRoot_12.Ctx (params : Params) (i_0 : Nat) where
  inputs : Bool × (Fin 35200 → Int) × Unit
  witness : sequential_generatedRoot_12.Witness

section
variable {params : Params} {i_0 : Nat}
local notation "sequential_generatedRoot_12Ctx" => (sequential_generatedRoot_12.Ctx params i_0)

def sequential_generatedRoot_12.w_0_0  (ctx : sequential_generatedRoot_12Ctx) : Bool :=
  ctx.inputs.1

def sequential_generatedRoot_12.w_3_0  (ctx : sequential_generatedRoot_12Ctx) : Fin 35200 → Int :=
  ctx.inputs.2.1

def sequential_generatedRoot_12.w_1_0  (ctx : sequential_generatedRoot_12Ctx) : Int :=
  if (sequential_generatedRoot_12.w_0_0 ctx) then 1 else 0

def sequential_generatedRoot_12.w_2_0  (ctx : sequential_generatedRoot_12Ctx) : Int :=
  0

def sequential_generatedRoot_12.w_4_0  (ctx : sequential_generatedRoot_12Ctx) : Int :=
  (Int.ofNat i_0)

def sequential_generatedRoot_12.w_5_0  (ctx : sequential_generatedRoot_12Ctx) : Int :=
  ctx.witness.w_5_0

def sequential_generatedRoot_12.w_6_0  (ctx : sequential_generatedRoot_12Ctx) : Int :=
  1

def sequential_generatedRoot_12.w_7_0  (ctx : sequential_generatedRoot_12Ctx) : Bool :=
  decide ((sequential_generatedRoot_12.w_5_0 ctx) = (sequential_generatedRoot_12.w_6_0 ctx))

def sequential_generatedRoot_12.w_8_0  (ctx : sequential_generatedRoot_12Ctx) : Int :=
  if (sequential_generatedRoot_12.w_7_0 ctx) then 1 else 0

def sequential_generatedRoot_12.w_9_0  (ctx : sequential_generatedRoot_12Ctx) : Int :=
  ((sequential_generatedRoot_12.w_1_0 ctx) + (sequential_generatedRoot_12.w_8_0 ctx))

def sequential_generatedRoot_12.w_10_0  (ctx : sequential_generatedRoot_12Ctx) : Int :=
  2

def sequential_generatedRoot_12.w_11_0  (ctx : sequential_generatedRoot_12Ctx) : Bool :=
  decide ((sequential_generatedRoot_12.w_9_0 ctx) = (sequential_generatedRoot_12.w_10_0 ctx))

def sequential_generatedRoot_12.outs  (ctx : sequential_generatedRoot_12Ctx) : Bool :=
  (sequential_generatedRoot_12.w_11_0 ctx)

structure sequential_generatedRoot_12.Facts_0  (ctx : sequential_generatedRoot_12Ctx) (outputs : Bool) : Prop where
  t0 : 0 ≤ (2)
  h5_0 : MxxIR.IterRuns (fun (i : Nat) (current next : Int) => sequential_sequential_generatedRoot_12_5 params i_0 i (current, ((sequential_generatedRoot_12.w_3_0 ctx), ((sequential_generatedRoot_12.w_4_0 ctx), ()))) next) (Int.toNat (2)) (sequential_generatedRoot_12.w_2_0 ctx) (sequential_generatedRoot_12.w_5_0 ctx)
  hout : outputs = sequential_generatedRoot_12.outs ctx

theorem sequential_generatedRoot_12.facts_0  {ctx : sequential_generatedRoot_12Ctx} {outputs : Bool}
    (h : sequential_generatedRoot_12.constraints_0 params i_0 (sequential_generatedRoot_12.w_3_0 ctx) (sequential_generatedRoot_12.w_2_0 ctx) (sequential_generatedRoot_12.w_4_0 ctx) (sequential_generatedRoot_12.w_5_0 ctx) (sequential_generatedRoot_12.w_11_0 ctx) outputs) :
    sequential_generatedRoot_12.Facts_0 ctx outputs :=
  ⟨h.1, h.2.1, h.2.2⟩

structure sequential_generatedRoot_12.Facts  (ctx : sequential_generatedRoot_12Ctx) (outputs : Bool) : Prop where
  c0 : sequential_generatedRoot_12.Facts_0 ctx outputs

theorem sequential_generatedRoot_12.facts  (ctx : sequential_generatedRoot_12Ctx) {outputs : Bool}
    (h : sequential_generatedRoot_12.body params i_0 ctx.inputs outputs ctx.witness) :
    sequential_generatedRoot_12.Facts ctx outputs :=
  have t0 := h
  have r0 := sequential_generatedRoot_12.facts_0 (ctx := ctx) (outputs := outputs) t0
  ⟨r0⟩

end

set_option genInjectivity false in
set_option genSizeOf false in
structure sequential_generatedRoot_14.Ctx (params : Params) (i_0 : Nat) where
  inputs : Bool × (Fin 32 → Int) × Unit
  witness : sequential_generatedRoot_14.Witness

section
variable {params : Params} {i_0 : Nat}
local notation "sequential_generatedRoot_14Ctx" => (sequential_generatedRoot_14.Ctx params i_0)

def sequential_generatedRoot_14.w_0_0  (ctx : sequential_generatedRoot_14Ctx) : Bool :=
  ctx.inputs.1

def sequential_generatedRoot_14.w_3_0  (ctx : sequential_generatedRoot_14Ctx) : Fin 32 → Int :=
  ctx.inputs.2.1

def sequential_generatedRoot_14.w_1_0  (ctx : sequential_generatedRoot_14Ctx) : Int :=
  if (sequential_generatedRoot_14.w_0_0 ctx) then 1 else 0

def sequential_generatedRoot_14.w_2_0  (ctx : sequential_generatedRoot_14Ctx) : Int :=
  0

def sequential_generatedRoot_14.w_4_0  (ctx : sequential_generatedRoot_14Ctx) : Int :=
  (Int.ofNat i_0)

def sequential_generatedRoot_14.w_5_0  (ctx : sequential_generatedRoot_14Ctx) : Int :=
  ctx.witness.w_5_0

def sequential_generatedRoot_14.w_6_0  (ctx : sequential_generatedRoot_14Ctx) : Int :=
  1

def sequential_generatedRoot_14.w_7_0  (ctx : sequential_generatedRoot_14Ctx) : Bool :=
  decide ((sequential_generatedRoot_14.w_5_0 ctx) = (sequential_generatedRoot_14.w_6_0 ctx))

def sequential_generatedRoot_14.w_8_0  (ctx : sequential_generatedRoot_14Ctx) : Int :=
  if (sequential_generatedRoot_14.w_7_0 ctx) then 1 else 0

def sequential_generatedRoot_14.w_9_0  (ctx : sequential_generatedRoot_14Ctx) : Int :=
  ((sequential_generatedRoot_14.w_1_0 ctx) + (sequential_generatedRoot_14.w_8_0 ctx))

def sequential_generatedRoot_14.w_10_0  (ctx : sequential_generatedRoot_14Ctx) : Int :=
  2

def sequential_generatedRoot_14.w_11_0  (ctx : sequential_generatedRoot_14Ctx) : Bool :=
  decide ((sequential_generatedRoot_14.w_9_0 ctx) = (sequential_generatedRoot_14.w_10_0 ctx))

def sequential_generatedRoot_14.outs  (ctx : sequential_generatedRoot_14Ctx) : Bool :=
  (sequential_generatedRoot_14.w_11_0 ctx)

structure sequential_generatedRoot_14.Facts_0  (ctx : sequential_generatedRoot_14Ctx) (outputs : Bool) : Prop where
  t0 : 0 ≤ (2)
  h5_0 : MxxIR.IterRuns (fun (i : Nat) (current next : Int) => sequential_sequential_generatedRoot_14_5 params i_0 i (current, ((sequential_generatedRoot_14.w_3_0 ctx), ((sequential_generatedRoot_14.w_4_0 ctx), ()))) next) (Int.toNat (2)) (sequential_generatedRoot_14.w_2_0 ctx) (sequential_generatedRoot_14.w_5_0 ctx)
  hout : outputs = sequential_generatedRoot_14.outs ctx

theorem sequential_generatedRoot_14.facts_0  {ctx : sequential_generatedRoot_14Ctx} {outputs : Bool}
    (h : sequential_generatedRoot_14.constraints_0 params i_0 (sequential_generatedRoot_14.w_3_0 ctx) (sequential_generatedRoot_14.w_2_0 ctx) (sequential_generatedRoot_14.w_4_0 ctx) (sequential_generatedRoot_14.w_5_0 ctx) (sequential_generatedRoot_14.w_11_0 ctx) outputs) :
    sequential_generatedRoot_14.Facts_0 ctx outputs :=
  ⟨h.1, h.2.1, h.2.2⟩

structure sequential_generatedRoot_14.Facts  (ctx : sequential_generatedRoot_14Ctx) (outputs : Bool) : Prop where
  c0 : sequential_generatedRoot_14.Facts_0 ctx outputs

theorem sequential_generatedRoot_14.facts  (ctx : sequential_generatedRoot_14Ctx) {outputs : Bool}
    (h : sequential_generatedRoot_14.body params i_0 ctx.inputs outputs ctx.witness) :
    sequential_generatedRoot_14.Facts ctx outputs :=
  have t0 := h
  have r0 := sequential_generatedRoot_14.facts_0 (ctx := ctx) (outputs := outputs) t0
  ⟨r0⟩

end

set_option genInjectivity false in
set_option genSizeOf false in
structure sequential_generatedRoot_16.Ctx (params : Params) (i_0 : Nat) where
  inputs : Bool × (Fin 32 → Int) × Unit
  witness : sequential_generatedRoot_16.Witness

section
variable {params : Params} {i_0 : Nat}
local notation "sequential_generatedRoot_16Ctx" => (sequential_generatedRoot_16.Ctx params i_0)

def sequential_generatedRoot_16.w_0_0  (ctx : sequential_generatedRoot_16Ctx) : Bool :=
  ctx.inputs.1

def sequential_generatedRoot_16.w_3_0  (ctx : sequential_generatedRoot_16Ctx) : Fin 32 → Int :=
  ctx.inputs.2.1

def sequential_generatedRoot_16.w_1_0  (ctx : sequential_generatedRoot_16Ctx) : Int :=
  if (sequential_generatedRoot_16.w_0_0 ctx) then 1 else 0

def sequential_generatedRoot_16.w_2_0  (ctx : sequential_generatedRoot_16Ctx) : Int :=
  0

def sequential_generatedRoot_16.w_4_0  (ctx : sequential_generatedRoot_16Ctx) : Int :=
  (Int.ofNat i_0)

def sequential_generatedRoot_16.w_5_0  (ctx : sequential_generatedRoot_16Ctx) : Int :=
  ctx.witness.w_5_0

def sequential_generatedRoot_16.w_6_0  (ctx : sequential_generatedRoot_16Ctx) : Int :=
  1

def sequential_generatedRoot_16.w_7_0  (ctx : sequential_generatedRoot_16Ctx) : Bool :=
  decide ((sequential_generatedRoot_16.w_5_0 ctx) = (sequential_generatedRoot_16.w_6_0 ctx))

def sequential_generatedRoot_16.w_8_0  (ctx : sequential_generatedRoot_16Ctx) : Int :=
  if (sequential_generatedRoot_16.w_7_0 ctx) then 1 else 0

def sequential_generatedRoot_16.w_9_0  (ctx : sequential_generatedRoot_16Ctx) : Int :=
  ((sequential_generatedRoot_16.w_1_0 ctx) + (sequential_generatedRoot_16.w_8_0 ctx))

def sequential_generatedRoot_16.w_10_0  (ctx : sequential_generatedRoot_16Ctx) : Int :=
  2

def sequential_generatedRoot_16.w_11_0  (ctx : sequential_generatedRoot_16Ctx) : Bool :=
  decide ((sequential_generatedRoot_16.w_9_0 ctx) = (sequential_generatedRoot_16.w_10_0 ctx))

def sequential_generatedRoot_16.outs  (ctx : sequential_generatedRoot_16Ctx) : Bool :=
  (sequential_generatedRoot_16.w_11_0 ctx)

structure sequential_generatedRoot_16.Facts_0  (ctx : sequential_generatedRoot_16Ctx) (outputs : Bool) : Prop where
  t0 : 0 ≤ (2)
  h5_0 : MxxIR.IterRuns (fun (i : Nat) (current next : Int) => sequential_sequential_generatedRoot_16_5 params i_0 i (current, ((sequential_generatedRoot_16.w_3_0 ctx), ((sequential_generatedRoot_16.w_4_0 ctx), ()))) next) (Int.toNat (2)) (sequential_generatedRoot_16.w_2_0 ctx) (sequential_generatedRoot_16.w_5_0 ctx)
  hout : outputs = sequential_generatedRoot_16.outs ctx

theorem sequential_generatedRoot_16.facts_0  {ctx : sequential_generatedRoot_16Ctx} {outputs : Bool}
    (h : sequential_generatedRoot_16.constraints_0 params i_0 (sequential_generatedRoot_16.w_3_0 ctx) (sequential_generatedRoot_16.w_2_0 ctx) (sequential_generatedRoot_16.w_4_0 ctx) (sequential_generatedRoot_16.w_5_0 ctx) (sequential_generatedRoot_16.w_11_0 ctx) outputs) :
    sequential_generatedRoot_16.Facts_0 ctx outputs :=
  ⟨h.1, h.2.1, h.2.2⟩

structure sequential_generatedRoot_16.Facts  (ctx : sequential_generatedRoot_16Ctx) (outputs : Bool) : Prop where
  c0 : sequential_generatedRoot_16.Facts_0 ctx outputs

theorem sequential_generatedRoot_16.facts  (ctx : sequential_generatedRoot_16Ctx) {outputs : Bool}
    (h : sequential_generatedRoot_16.body params i_0 ctx.inputs outputs ctx.witness) :
    sequential_generatedRoot_16.Facts ctx outputs :=
  have t0 := h
  have r0 := sequential_generatedRoot_16.facts_0 (ctx := ctx) (outputs := outputs) t0
  ⟨r0⟩

end

set_option genInjectivity false in
set_option genSizeOf false in
structure generatedRoot.Ctx (params : Params) where
  inputs : (Fin 176000 → Int) × (Fin 176000 → Int) × (Fin 32 → Int) × (Fin 32 → Int) × (Fin 35200 → Int) × (Fin 35200 → Int) × (Fin 32 → Int) × (Fin 32 → Int) × Unit
  witness : generatedRoot.Witness

section
variable {params : Params}
local notation "generatedRootCtx" => (generatedRoot.Ctx params)

def generatedRoot.w_1_0  (ctx : generatedRootCtx) : Fin 176000 → Int :=
  ctx.inputs.1

def generatedRoot.w_3_0  (ctx : generatedRootCtx) : Fin 176000 → Int :=
  ctx.inputs.2.1

def generatedRoot.w_5_0  (ctx : generatedRootCtx) : Fin 32 → Int :=
  ctx.inputs.2.2.1

def generatedRoot.w_7_0  (ctx : generatedRootCtx) : Fin 32 → Int :=
  ctx.inputs.2.2.2.1

def generatedRoot.w_9_0  (ctx : generatedRootCtx) : Fin 35200 → Int :=
  ctx.inputs.2.2.2.2.1

def generatedRoot.w_11_0  (ctx : generatedRootCtx) : Fin 35200 → Int :=
  ctx.inputs.2.2.2.2.2.1

def generatedRoot.w_13_0  (ctx : generatedRootCtx) : Fin 32 → Int :=
  ctx.inputs.2.2.2.2.2.2.1

def generatedRoot.w_15_0  (ctx : generatedRootCtx) : Fin 32 → Int :=
  ctx.inputs.2.2.2.2.2.2.2.1

def generatedRoot.w_0_0  (ctx : generatedRootCtx) : Bool :=
  true

def generatedRoot.w_2_0  (ctx : generatedRootCtx) : Bool :=
  ctx.witness.w_2_0

def generatedRoot.w_4_0  (ctx : generatedRootCtx) : Bool :=
  ctx.witness.w_4_0

def generatedRoot.w_6_0  (ctx : generatedRootCtx) : Bool :=
  ctx.witness.w_6_0

def generatedRoot.w_8_0  (ctx : generatedRootCtx) : Bool :=
  ctx.witness.w_8_0

def generatedRoot.w_10_0  (ctx : generatedRootCtx) : Bool :=
  ctx.witness.w_10_0

def generatedRoot.w_12_0  (ctx : generatedRootCtx) : Bool :=
  ctx.witness.w_12_0

def generatedRoot.w_14_0  (ctx : generatedRootCtx) : Bool :=
  ctx.witness.w_14_0

def generatedRoot.w_16_0  (ctx : generatedRootCtx) : Bool :=
  ctx.witness.w_16_0

def generatedRoot.outs  (ctx : generatedRootCtx) : Bool :=
  (generatedRoot.w_16_0 ctx)

structure generatedRoot.Facts_0  (ctx : generatedRootCtx) (outputs : Bool) : Prop where
  t0 : 0 ≤ (88000)
  h2_0 : MxxIR.IterRuns (fun (i : Nat) (current next : Bool) => sequential_generatedRoot_2 params i (current, ((generatedRoot.w_1_0 ctx), ())) next) (Int.toNat (88000)) (generatedRoot.w_0_0 ctx) (generatedRoot.w_2_0 ctx)
  t2 : 0 ≤ (88000)
  h4_0 : MxxIR.IterRuns (fun (i : Nat) (current next : Bool) => sequential_generatedRoot_4 params i (current, ((generatedRoot.w_3_0 ctx), ())) next) (Int.toNat (88000)) (generatedRoot.w_2_0 ctx) (generatedRoot.w_4_0 ctx)
  t4 : 0 ≤ (16)
  h6_0 : MxxIR.IterRuns (fun (i : Nat) (current next : Bool) => sequential_generatedRoot_6 params i (current, ((generatedRoot.w_5_0 ctx), ())) next) (Int.toNat (16)) (generatedRoot.w_4_0 ctx) (generatedRoot.w_6_0 ctx)
  t6 : 0 ≤ (16)
  h8_0 : MxxIR.IterRuns (fun (i : Nat) (current next : Bool) => sequential_generatedRoot_8 params i (current, ((generatedRoot.w_7_0 ctx), ())) next) (Int.toNat (16)) (generatedRoot.w_6_0 ctx) (generatedRoot.w_8_0 ctx)
  t8 : 0 ≤ (17600)
  h10_0 : MxxIR.IterRuns (fun (i : Nat) (current next : Bool) => sequential_generatedRoot_10 params i (current, ((generatedRoot.w_9_0 ctx), ())) next) (Int.toNat (17600)) (generatedRoot.w_8_0 ctx) (generatedRoot.w_10_0 ctx)
  t10 : 0 ≤ (17600)
  h12_0 : MxxIR.IterRuns (fun (i : Nat) (current next : Bool) => sequential_generatedRoot_12 params i (current, ((generatedRoot.w_11_0 ctx), ())) next) (Int.toNat (17600)) (generatedRoot.w_10_0 ctx) (generatedRoot.w_12_0 ctx)
  t12 : 0 ≤ (16)
  h14_0 : MxxIR.IterRuns (fun (i : Nat) (current next : Bool) => sequential_generatedRoot_14 params i (current, ((generatedRoot.w_13_0 ctx), ())) next) (Int.toNat (16)) (generatedRoot.w_12_0 ctx) (generatedRoot.w_14_0 ctx)
  t14 : 0 ≤ (16)
  h16_0 : MxxIR.IterRuns (fun (i : Nat) (current next : Bool) => sequential_generatedRoot_16 params i (current, ((generatedRoot.w_15_0 ctx), ())) next) (Int.toNat (16)) (generatedRoot.w_14_0 ctx) (generatedRoot.w_16_0 ctx)
  hout : outputs = generatedRoot.outs ctx

theorem generatedRoot.facts_0  {ctx : generatedRootCtx} {outputs : Bool}
    (h : generatedRoot.constraints_0 params (generatedRoot.w_1_0 ctx) (generatedRoot.w_3_0 ctx) (generatedRoot.w_5_0 ctx) (generatedRoot.w_7_0 ctx) (generatedRoot.w_9_0 ctx) (generatedRoot.w_11_0 ctx) (generatedRoot.w_13_0 ctx) (generatedRoot.w_15_0 ctx) (generatedRoot.w_0_0 ctx) (generatedRoot.w_2_0 ctx) (generatedRoot.w_4_0 ctx) (generatedRoot.w_6_0 ctx) (generatedRoot.w_8_0 ctx) (generatedRoot.w_10_0 ctx) (generatedRoot.w_12_0 ctx) (generatedRoot.w_14_0 ctx) (generatedRoot.w_16_0 ctx) outputs) :
    generatedRoot.Facts_0 ctx outputs :=
  ⟨h.1, h.2.1, h.2.2.1, h.2.2.2.1, h.2.2.2.2.1, h.2.2.2.2.2.1, h.2.2.2.2.2.2.1, h.2.2.2.2.2.2.2.1, h.2.2.2.2.2.2.2.2.1, h.2.2.2.2.2.2.2.2.2.1, h.2.2.2.2.2.2.2.2.2.2.1, h.2.2.2.2.2.2.2.2.2.2.2.1, h.2.2.2.2.2.2.2.2.2.2.2.2.1, h.2.2.2.2.2.2.2.2.2.2.2.2.2.1, h.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, h.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, h.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2⟩

structure generatedRoot.Facts  (ctx : generatedRootCtx) (outputs : Bool) : Prop where
  c0 : generatedRoot.Facts_0 ctx outputs

theorem generatedRoot.facts  (ctx : generatedRootCtx) {outputs : Bool}
    (h : generatedRoot.body params ctx.inputs outputs ctx.witness) :
    generatedRoot.Facts ctx outputs :=
  have t0 := h
  have r0 := generatedRoot.facts_0 (ctx := ctx) (outputs := outputs) t0
  ⟨r0⟩

end

end Requirement_0

end
