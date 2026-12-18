import MxxIR
import MxxRuntime

set_option maxRecDepth 16384
set_option maxHeartbeats 2000000

namespace Requirement_0

structure Params where
  unit : Unit

abbrev sequential_sequential_generatedRoot_2_5.constraints_0 (w_1_0 : Fin 176000 → Int) (w_6_0 : Int) (w_7_0 : Int) (w_8_0 : Int) (outputs : Int) : Prop :=
  0 ≤ w_6_0 ∧
  w_6_0 < 176000 ∧
  MxxRuntime.familyGetDynamic w_1_0 w_6_0 w_7_0 ∧
  outputs = w_8_0

def sequential_sequential_generatedRoot_2_5 (params : Params) (_ : Nat) (i_1 : Nat) (inputs : Int × (Fin 176000 → Int) × Int × Unit) (outputs : Int) : Prop :=
  let _params := params
  let w_0_0 : Int := inputs.1
  let w_1_0 : Fin 176000 → Int := inputs.2.1
  let w_2_0 : Int := inputs.2.2.1
  let w_3_0 : Int := 2
  let w_4_0 : Int := (w_2_0 * w_3_0)
  let w_5_0 : Int := (Int.ofNat i_1)
  let w_6_0 : Int := (w_4_0 + w_5_0)
  ∃ (w_7_0 : Int),
    let w_8_0 : Int := (w_0_0 + w_7_0)
    sequential_sequential_generatedRoot_2_5.constraints_0 w_1_0 w_6_0 w_7_0 w_8_0 outputs

set_option genInjectivity false in
set_option genSizeOf false in
structure sequential_generatedRoot_2.Witness where
  w_5_0 : Int

abbrev sequential_generatedRoot_2.constraints_0 (params : Params) (i_0 : Nat) (w_3_0 : Fin 176000 → Int) (w_2_0 : Int) (w_4_0 : Int) (w_5_0 : Int) (w_11_0 : Bool) (outputs : Bool) : Prop :=
  0 ≤ (2) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : Int) => sequential_sequential_generatedRoot_2_5 params i_0 i (current, (w_3_0, (w_4_0, ()))) next) (Int.toNat (2)) w_2_0 w_5_0 ∧
  outputs = w_11_0

abbrev sequential_generatedRoot_2.body (params : Params) (i_0 : Nat) (inputs : Bool × (Fin 176000 → Int) × Unit) (outputs : Bool) (witness : sequential_generatedRoot_2.Witness) : Prop :=
  let _params := params
  let w_0_0 : Bool := inputs.1
  let w_3_0 : Fin 176000 → Int := inputs.2.1
  let w_1_0 : Int := if w_0_0 then 1 else 0
  let w_2_0 : Int := 0
  let w_4_0 : Int := (Int.ofNat i_0)
  let w_5_0 := witness.w_5_0
  let w_6_0 : Int := 1
  let w_7_0 : Bool := decide (w_5_0 = w_6_0)
  let w_8_0 : Int := if w_7_0 then 1 else 0
  let w_9_0 : Int := (w_1_0 + w_8_0)
  let w_10_0 : Int := 2
  let w_11_0 : Bool := decide (w_9_0 = w_10_0)
  sequential_generatedRoot_2.constraints_0 params i_0 w_3_0 w_2_0 w_4_0 w_5_0 w_11_0 outputs

def sequential_generatedRoot_2 (params : Params) (i_0 : Nat) (inputs : Bool × (Fin 176000 → Int) × Unit) (outputs : Bool) : Prop :=
  ∃ witness : sequential_generatedRoot_2.Witness,
    sequential_generatedRoot_2.body params i_0 inputs outputs witness

abbrev sequential_sequential_generatedRoot_4_5.constraints_0 (w_1_0 : Fin 176000 → Int) (w_6_0 : Int) (w_7_0 : Int) (w_8_0 : Int) (outputs : Int) : Prop :=
  0 ≤ w_6_0 ∧
  w_6_0 < 176000 ∧
  MxxRuntime.familyGetDynamic w_1_0 w_6_0 w_7_0 ∧
  outputs = w_8_0

def sequential_sequential_generatedRoot_4_5 (params : Params) (_ : Nat) (i_1 : Nat) (inputs : Int × (Fin 176000 → Int) × Int × Unit) (outputs : Int) : Prop :=
  let _params := params
  let w_0_0 : Int := inputs.1
  let w_1_0 : Fin 176000 → Int := inputs.2.1
  let w_2_0 : Int := inputs.2.2.1
  let w_3_0 : Int := 2
  let w_4_0 : Int := (w_2_0 * w_3_0)
  let w_5_0 : Int := (Int.ofNat i_1)
  let w_6_0 : Int := (w_4_0 + w_5_0)
  ∃ (w_7_0 : Int),
    let w_8_0 : Int := (w_0_0 + w_7_0)
    sequential_sequential_generatedRoot_4_5.constraints_0 w_1_0 w_6_0 w_7_0 w_8_0 outputs

set_option genInjectivity false in
set_option genSizeOf false in
structure sequential_generatedRoot_4.Witness where
  w_5_0 : Int

abbrev sequential_generatedRoot_4.constraints_0 (params : Params) (i_0 : Nat) (w_3_0 : Fin 176000 → Int) (w_2_0 : Int) (w_4_0 : Int) (w_5_0 : Int) (w_11_0 : Bool) (outputs : Bool) : Prop :=
  0 ≤ (2) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : Int) => sequential_sequential_generatedRoot_4_5 params i_0 i (current, (w_3_0, (w_4_0, ()))) next) (Int.toNat (2)) w_2_0 w_5_0 ∧
  outputs = w_11_0

abbrev sequential_generatedRoot_4.body (params : Params) (i_0 : Nat) (inputs : Bool × (Fin 176000 → Int) × Unit) (outputs : Bool) (witness : sequential_generatedRoot_4.Witness) : Prop :=
  let _params := params
  let w_0_0 : Bool := inputs.1
  let w_3_0 : Fin 176000 → Int := inputs.2.1
  let w_1_0 : Int := if w_0_0 then 1 else 0
  let w_2_0 : Int := 0
  let w_4_0 : Int := (Int.ofNat i_0)
  let w_5_0 := witness.w_5_0
  let w_6_0 : Int := 1
  let w_7_0 : Bool := decide (w_5_0 = w_6_0)
  let w_8_0 : Int := if w_7_0 then 1 else 0
  let w_9_0 : Int := (w_1_0 + w_8_0)
  let w_10_0 : Int := 2
  let w_11_0 : Bool := decide (w_9_0 = w_10_0)
  sequential_generatedRoot_4.constraints_0 params i_0 w_3_0 w_2_0 w_4_0 w_5_0 w_11_0 outputs

def sequential_generatedRoot_4 (params : Params) (i_0 : Nat) (inputs : Bool × (Fin 176000 → Int) × Unit) (outputs : Bool) : Prop :=
  ∃ witness : sequential_generatedRoot_4.Witness,
    sequential_generatedRoot_4.body params i_0 inputs outputs witness

abbrev sequential_sequential_generatedRoot_6_5.constraints_0 (w_1_0 : Fin 32 → Int) (w_6_0 : Int) (w_7_0 : Int) (w_8_0 : Int) (outputs : Int) : Prop :=
  0 ≤ w_6_0 ∧
  w_6_0 < 32 ∧
  MxxRuntime.familyGetDynamic w_1_0 w_6_0 w_7_0 ∧
  outputs = w_8_0

def sequential_sequential_generatedRoot_6_5 (params : Params) (_ : Nat) (i_1 : Nat) (inputs : Int × (Fin 32 → Int) × Int × Unit) (outputs : Int) : Prop :=
  let _params := params
  let w_0_0 : Int := inputs.1
  let w_1_0 : Fin 32 → Int := inputs.2.1
  let w_2_0 : Int := inputs.2.2.1
  let w_3_0 : Int := 2
  let w_4_0 : Int := (w_2_0 * w_3_0)
  let w_5_0 : Int := (Int.ofNat i_1)
  let w_6_0 : Int := (w_4_0 + w_5_0)
  ∃ (w_7_0 : Int),
    let w_8_0 : Int := (w_0_0 + w_7_0)
    sequential_sequential_generatedRoot_6_5.constraints_0 w_1_0 w_6_0 w_7_0 w_8_0 outputs

set_option genInjectivity false in
set_option genSizeOf false in
structure sequential_generatedRoot_6.Witness where
  w_5_0 : Int

abbrev sequential_generatedRoot_6.constraints_0 (params : Params) (i_0 : Nat) (w_3_0 : Fin 32 → Int) (w_2_0 : Int) (w_4_0 : Int) (w_5_0 : Int) (w_11_0 : Bool) (outputs : Bool) : Prop :=
  0 ≤ (2) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : Int) => sequential_sequential_generatedRoot_6_5 params i_0 i (current, (w_3_0, (w_4_0, ()))) next) (Int.toNat (2)) w_2_0 w_5_0 ∧
  outputs = w_11_0

abbrev sequential_generatedRoot_6.body (params : Params) (i_0 : Nat) (inputs : Bool × (Fin 32 → Int) × Unit) (outputs : Bool) (witness : sequential_generatedRoot_6.Witness) : Prop :=
  let _params := params
  let w_0_0 : Bool := inputs.1
  let w_3_0 : Fin 32 → Int := inputs.2.1
  let w_1_0 : Int := if w_0_0 then 1 else 0
  let w_2_0 : Int := 0
  let w_4_0 : Int := (Int.ofNat i_0)
  let w_5_0 := witness.w_5_0
  let w_6_0 : Int := 1
  let w_7_0 : Bool := decide (w_5_0 = w_6_0)
  let w_8_0 : Int := if w_7_0 then 1 else 0
  let w_9_0 : Int := (w_1_0 + w_8_0)
  let w_10_0 : Int := 2
  let w_11_0 : Bool := decide (w_9_0 = w_10_0)
  sequential_generatedRoot_6.constraints_0 params i_0 w_3_0 w_2_0 w_4_0 w_5_0 w_11_0 outputs

def sequential_generatedRoot_6 (params : Params) (i_0 : Nat) (inputs : Bool × (Fin 32 → Int) × Unit) (outputs : Bool) : Prop :=
  ∃ witness : sequential_generatedRoot_6.Witness,
    sequential_generatedRoot_6.body params i_0 inputs outputs witness

abbrev sequential_sequential_generatedRoot_8_5.constraints_0 (w_1_0 : Fin 32 → Int) (w_6_0 : Int) (w_7_0 : Int) (w_8_0 : Int) (outputs : Int) : Prop :=
  0 ≤ w_6_0 ∧
  w_6_0 < 32 ∧
  MxxRuntime.familyGetDynamic w_1_0 w_6_0 w_7_0 ∧
  outputs = w_8_0

def sequential_sequential_generatedRoot_8_5 (params : Params) (_ : Nat) (i_1 : Nat) (inputs : Int × (Fin 32 → Int) × Int × Unit) (outputs : Int) : Prop :=
  let _params := params
  let w_0_0 : Int := inputs.1
  let w_1_0 : Fin 32 → Int := inputs.2.1
  let w_2_0 : Int := inputs.2.2.1
  let w_3_0 : Int := 2
  let w_4_0 : Int := (w_2_0 * w_3_0)
  let w_5_0 : Int := (Int.ofNat i_1)
  let w_6_0 : Int := (w_4_0 + w_5_0)
  ∃ (w_7_0 : Int),
    let w_8_0 : Int := (w_0_0 + w_7_0)
    sequential_sequential_generatedRoot_8_5.constraints_0 w_1_0 w_6_0 w_7_0 w_8_0 outputs

set_option genInjectivity false in
set_option genSizeOf false in
structure sequential_generatedRoot_8.Witness where
  w_5_0 : Int

abbrev sequential_generatedRoot_8.constraints_0 (params : Params) (i_0 : Nat) (w_3_0 : Fin 32 → Int) (w_2_0 : Int) (w_4_0 : Int) (w_5_0 : Int) (w_11_0 : Bool) (outputs : Bool) : Prop :=
  0 ≤ (2) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : Int) => sequential_sequential_generatedRoot_8_5 params i_0 i (current, (w_3_0, (w_4_0, ()))) next) (Int.toNat (2)) w_2_0 w_5_0 ∧
  outputs = w_11_0

abbrev sequential_generatedRoot_8.body (params : Params) (i_0 : Nat) (inputs : Bool × (Fin 32 → Int) × Unit) (outputs : Bool) (witness : sequential_generatedRoot_8.Witness) : Prop :=
  let _params := params
  let w_0_0 : Bool := inputs.1
  let w_3_0 : Fin 32 → Int := inputs.2.1
  let w_1_0 : Int := if w_0_0 then 1 else 0
  let w_2_0 : Int := 0
  let w_4_0 : Int := (Int.ofNat i_0)
  let w_5_0 := witness.w_5_0
  let w_6_0 : Int := 1
  let w_7_0 : Bool := decide (w_5_0 = w_6_0)
  let w_8_0 : Int := if w_7_0 then 1 else 0
  let w_9_0 : Int := (w_1_0 + w_8_0)
  let w_10_0 : Int := 2
  let w_11_0 : Bool := decide (w_9_0 = w_10_0)
  sequential_generatedRoot_8.constraints_0 params i_0 w_3_0 w_2_0 w_4_0 w_5_0 w_11_0 outputs

def sequential_generatedRoot_8 (params : Params) (i_0 : Nat) (inputs : Bool × (Fin 32 → Int) × Unit) (outputs : Bool) : Prop :=
  ∃ witness : sequential_generatedRoot_8.Witness,
    sequential_generatedRoot_8.body params i_0 inputs outputs witness

abbrev sequential_sequential_generatedRoot_10_5.constraints_0 (w_1_0 : Fin 35200 → Int) (w_6_0 : Int) (w_7_0 : Int) (w_8_0 : Int) (outputs : Int) : Prop :=
  0 ≤ w_6_0 ∧
  w_6_0 < 35200 ∧
  MxxRuntime.familyGetDynamic w_1_0 w_6_0 w_7_0 ∧
  outputs = w_8_0

def sequential_sequential_generatedRoot_10_5 (params : Params) (_ : Nat) (i_1 : Nat) (inputs : Int × (Fin 35200 → Int) × Int × Unit) (outputs : Int) : Prop :=
  let _params := params
  let w_0_0 : Int := inputs.1
  let w_1_0 : Fin 35200 → Int := inputs.2.1
  let w_2_0 : Int := inputs.2.2.1
  let w_3_0 : Int := 2
  let w_4_0 : Int := (w_2_0 * w_3_0)
  let w_5_0 : Int := (Int.ofNat i_1)
  let w_6_0 : Int := (w_4_0 + w_5_0)
  ∃ (w_7_0 : Int),
    let w_8_0 : Int := (w_0_0 + w_7_0)
    sequential_sequential_generatedRoot_10_5.constraints_0 w_1_0 w_6_0 w_7_0 w_8_0 outputs

set_option genInjectivity false in
set_option genSizeOf false in
structure sequential_generatedRoot_10.Witness where
  w_5_0 : Int

abbrev sequential_generatedRoot_10.constraints_0 (params : Params) (i_0 : Nat) (w_3_0 : Fin 35200 → Int) (w_2_0 : Int) (w_4_0 : Int) (w_5_0 : Int) (w_11_0 : Bool) (outputs : Bool) : Prop :=
  0 ≤ (2) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : Int) => sequential_sequential_generatedRoot_10_5 params i_0 i (current, (w_3_0, (w_4_0, ()))) next) (Int.toNat (2)) w_2_0 w_5_0 ∧
  outputs = w_11_0

abbrev sequential_generatedRoot_10.body (params : Params) (i_0 : Nat) (inputs : Bool × (Fin 35200 → Int) × Unit) (outputs : Bool) (witness : sequential_generatedRoot_10.Witness) : Prop :=
  let _params := params
  let w_0_0 : Bool := inputs.1
  let w_3_0 : Fin 35200 → Int := inputs.2.1
  let w_1_0 : Int := if w_0_0 then 1 else 0
  let w_2_0 : Int := 0
  let w_4_0 : Int := (Int.ofNat i_0)
  let w_5_0 := witness.w_5_0
  let w_6_0 : Int := 1
  let w_7_0 : Bool := decide (w_5_0 = w_6_0)
  let w_8_0 : Int := if w_7_0 then 1 else 0
  let w_9_0 : Int := (w_1_0 + w_8_0)
  let w_10_0 : Int := 2
  let w_11_0 : Bool := decide (w_9_0 = w_10_0)
  sequential_generatedRoot_10.constraints_0 params i_0 w_3_0 w_2_0 w_4_0 w_5_0 w_11_0 outputs

def sequential_generatedRoot_10 (params : Params) (i_0 : Nat) (inputs : Bool × (Fin 35200 → Int) × Unit) (outputs : Bool) : Prop :=
  ∃ witness : sequential_generatedRoot_10.Witness,
    sequential_generatedRoot_10.body params i_0 inputs outputs witness

abbrev sequential_sequential_generatedRoot_12_5.constraints_0 (w_1_0 : Fin 35200 → Int) (w_6_0 : Int) (w_7_0 : Int) (w_8_0 : Int) (outputs : Int) : Prop :=
  0 ≤ w_6_0 ∧
  w_6_0 < 35200 ∧
  MxxRuntime.familyGetDynamic w_1_0 w_6_0 w_7_0 ∧
  outputs = w_8_0

def sequential_sequential_generatedRoot_12_5 (params : Params) (_ : Nat) (i_1 : Nat) (inputs : Int × (Fin 35200 → Int) × Int × Unit) (outputs : Int) : Prop :=
  let _params := params
  let w_0_0 : Int := inputs.1
  let w_1_0 : Fin 35200 → Int := inputs.2.1
  let w_2_0 : Int := inputs.2.2.1
  let w_3_0 : Int := 2
  let w_4_0 : Int := (w_2_0 * w_3_0)
  let w_5_0 : Int := (Int.ofNat i_1)
  let w_6_0 : Int := (w_4_0 + w_5_0)
  ∃ (w_7_0 : Int),
    let w_8_0 : Int := (w_0_0 + w_7_0)
    sequential_sequential_generatedRoot_12_5.constraints_0 w_1_0 w_6_0 w_7_0 w_8_0 outputs

set_option genInjectivity false in
set_option genSizeOf false in
structure sequential_generatedRoot_12.Witness where
  w_5_0 : Int

abbrev sequential_generatedRoot_12.constraints_0 (params : Params) (i_0 : Nat) (w_3_0 : Fin 35200 → Int) (w_2_0 : Int) (w_4_0 : Int) (w_5_0 : Int) (w_11_0 : Bool) (outputs : Bool) : Prop :=
  0 ≤ (2) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : Int) => sequential_sequential_generatedRoot_12_5 params i_0 i (current, (w_3_0, (w_4_0, ()))) next) (Int.toNat (2)) w_2_0 w_5_0 ∧
  outputs = w_11_0

abbrev sequential_generatedRoot_12.body (params : Params) (i_0 : Nat) (inputs : Bool × (Fin 35200 → Int) × Unit) (outputs : Bool) (witness : sequential_generatedRoot_12.Witness) : Prop :=
  let _params := params
  let w_0_0 : Bool := inputs.1
  let w_3_0 : Fin 35200 → Int := inputs.2.1
  let w_1_0 : Int := if w_0_0 then 1 else 0
  let w_2_0 : Int := 0
  let w_4_0 : Int := (Int.ofNat i_0)
  let w_5_0 := witness.w_5_0
  let w_6_0 : Int := 1
  let w_7_0 : Bool := decide (w_5_0 = w_6_0)
  let w_8_0 : Int := if w_7_0 then 1 else 0
  let w_9_0 : Int := (w_1_0 + w_8_0)
  let w_10_0 : Int := 2
  let w_11_0 : Bool := decide (w_9_0 = w_10_0)
  sequential_generatedRoot_12.constraints_0 params i_0 w_3_0 w_2_0 w_4_0 w_5_0 w_11_0 outputs

def sequential_generatedRoot_12 (params : Params) (i_0 : Nat) (inputs : Bool × (Fin 35200 → Int) × Unit) (outputs : Bool) : Prop :=
  ∃ witness : sequential_generatedRoot_12.Witness,
    sequential_generatedRoot_12.body params i_0 inputs outputs witness

abbrev sequential_sequential_generatedRoot_14_5.constraints_0 (w_1_0 : Fin 32 → Int) (w_6_0 : Int) (w_7_0 : Int) (w_8_0 : Int) (outputs : Int) : Prop :=
  0 ≤ w_6_0 ∧
  w_6_0 < 32 ∧
  MxxRuntime.familyGetDynamic w_1_0 w_6_0 w_7_0 ∧
  outputs = w_8_0

def sequential_sequential_generatedRoot_14_5 (params : Params) (_ : Nat) (i_1 : Nat) (inputs : Int × (Fin 32 → Int) × Int × Unit) (outputs : Int) : Prop :=
  let _params := params
  let w_0_0 : Int := inputs.1
  let w_1_0 : Fin 32 → Int := inputs.2.1
  let w_2_0 : Int := inputs.2.2.1
  let w_3_0 : Int := 2
  let w_4_0 : Int := (w_2_0 * w_3_0)
  let w_5_0 : Int := (Int.ofNat i_1)
  let w_6_0 : Int := (w_4_0 + w_5_0)
  ∃ (w_7_0 : Int),
    let w_8_0 : Int := (w_0_0 + w_7_0)
    sequential_sequential_generatedRoot_14_5.constraints_0 w_1_0 w_6_0 w_7_0 w_8_0 outputs

set_option genInjectivity false in
set_option genSizeOf false in
structure sequential_generatedRoot_14.Witness where
  w_5_0 : Int

abbrev sequential_generatedRoot_14.constraints_0 (params : Params) (i_0 : Nat) (w_3_0 : Fin 32 → Int) (w_2_0 : Int) (w_4_0 : Int) (w_5_0 : Int) (w_11_0 : Bool) (outputs : Bool) : Prop :=
  0 ≤ (2) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : Int) => sequential_sequential_generatedRoot_14_5 params i_0 i (current, (w_3_0, (w_4_0, ()))) next) (Int.toNat (2)) w_2_0 w_5_0 ∧
  outputs = w_11_0

abbrev sequential_generatedRoot_14.body (params : Params) (i_0 : Nat) (inputs : Bool × (Fin 32 → Int) × Unit) (outputs : Bool) (witness : sequential_generatedRoot_14.Witness) : Prop :=
  let _params := params
  let w_0_0 : Bool := inputs.1
  let w_3_0 : Fin 32 → Int := inputs.2.1
  let w_1_0 : Int := if w_0_0 then 1 else 0
  let w_2_0 : Int := 0
  let w_4_0 : Int := (Int.ofNat i_0)
  let w_5_0 := witness.w_5_0
  let w_6_0 : Int := 1
  let w_7_0 : Bool := decide (w_5_0 = w_6_0)
  let w_8_0 : Int := if w_7_0 then 1 else 0
  let w_9_0 : Int := (w_1_0 + w_8_0)
  let w_10_0 : Int := 2
  let w_11_0 : Bool := decide (w_9_0 = w_10_0)
  sequential_generatedRoot_14.constraints_0 params i_0 w_3_0 w_2_0 w_4_0 w_5_0 w_11_0 outputs

def sequential_generatedRoot_14 (params : Params) (i_0 : Nat) (inputs : Bool × (Fin 32 → Int) × Unit) (outputs : Bool) : Prop :=
  ∃ witness : sequential_generatedRoot_14.Witness,
    sequential_generatedRoot_14.body params i_0 inputs outputs witness

abbrev sequential_sequential_generatedRoot_16_5.constraints_0 (w_1_0 : Fin 32 → Int) (w_6_0 : Int) (w_7_0 : Int) (w_8_0 : Int) (outputs : Int) : Prop :=
  0 ≤ w_6_0 ∧
  w_6_0 < 32 ∧
  MxxRuntime.familyGetDynamic w_1_0 w_6_0 w_7_0 ∧
  outputs = w_8_0

def sequential_sequential_generatedRoot_16_5 (params : Params) (_ : Nat) (i_1 : Nat) (inputs : Int × (Fin 32 → Int) × Int × Unit) (outputs : Int) : Prop :=
  let _params := params
  let w_0_0 : Int := inputs.1
  let w_1_0 : Fin 32 → Int := inputs.2.1
  let w_2_0 : Int := inputs.2.2.1
  let w_3_0 : Int := 2
  let w_4_0 : Int := (w_2_0 * w_3_0)
  let w_5_0 : Int := (Int.ofNat i_1)
  let w_6_0 : Int := (w_4_0 + w_5_0)
  ∃ (w_7_0 : Int),
    let w_8_0 : Int := (w_0_0 + w_7_0)
    sequential_sequential_generatedRoot_16_5.constraints_0 w_1_0 w_6_0 w_7_0 w_8_0 outputs

set_option genInjectivity false in
set_option genSizeOf false in
structure sequential_generatedRoot_16.Witness where
  w_5_0 : Int

abbrev sequential_generatedRoot_16.constraints_0 (params : Params) (i_0 : Nat) (w_3_0 : Fin 32 → Int) (w_2_0 : Int) (w_4_0 : Int) (w_5_0 : Int) (w_11_0 : Bool) (outputs : Bool) : Prop :=
  0 ≤ (2) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : Int) => sequential_sequential_generatedRoot_16_5 params i_0 i (current, (w_3_0, (w_4_0, ()))) next) (Int.toNat (2)) w_2_0 w_5_0 ∧
  outputs = w_11_0

abbrev sequential_generatedRoot_16.body (params : Params) (i_0 : Nat) (inputs : Bool × (Fin 32 → Int) × Unit) (outputs : Bool) (witness : sequential_generatedRoot_16.Witness) : Prop :=
  let _params := params
  let w_0_0 : Bool := inputs.1
  let w_3_0 : Fin 32 → Int := inputs.2.1
  let w_1_0 : Int := if w_0_0 then 1 else 0
  let w_2_0 : Int := 0
  let w_4_0 : Int := (Int.ofNat i_0)
  let w_5_0 := witness.w_5_0
  let w_6_0 : Int := 1
  let w_7_0 : Bool := decide (w_5_0 = w_6_0)
  let w_8_0 : Int := if w_7_0 then 1 else 0
  let w_9_0 : Int := (w_1_0 + w_8_0)
  let w_10_0 : Int := 2
  let w_11_0 : Bool := decide (w_9_0 = w_10_0)
  sequential_generatedRoot_16.constraints_0 params i_0 w_3_0 w_2_0 w_4_0 w_5_0 w_11_0 outputs

def sequential_generatedRoot_16 (params : Params) (i_0 : Nat) (inputs : Bool × (Fin 32 → Int) × Unit) (outputs : Bool) : Prop :=
  ∃ witness : sequential_generatedRoot_16.Witness,
    sequential_generatedRoot_16.body params i_0 inputs outputs witness

set_option genInjectivity false in
set_option genSizeOf false in
structure generatedRoot.Witness where
  w_2_0 : Bool
  w_4_0 : Bool
  w_6_0 : Bool
  w_8_0 : Bool
  w_10_0 : Bool
  w_12_0 : Bool
  w_14_0 : Bool
  w_16_0 : Bool

abbrev generatedRoot.constraints_0 (params : Params) (w_1_0 : Fin 176000 → Int) (w_3_0 : Fin 176000 → Int) (w_5_0 : Fin 32 → Int) (w_7_0 : Fin 32 → Int) (w_9_0 : Fin 35200 → Int) (w_11_0 : Fin 35200 → Int) (w_13_0 : Fin 32 → Int) (w_15_0 : Fin 32 → Int) (w_0_0 : Bool) (w_2_0 : Bool) (w_4_0 : Bool) (w_6_0 : Bool) (w_8_0 : Bool) (w_10_0 : Bool) (w_12_0 : Bool) (w_14_0 : Bool) (w_16_0 : Bool) (outputs : Bool) : Prop :=
  0 ≤ (88000) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : Bool) => sequential_generatedRoot_2 params i (current, (w_1_0, ())) next) (Int.toNat (88000)) w_0_0 w_2_0 ∧
  0 ≤ (88000) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : Bool) => sequential_generatedRoot_4 params i (current, (w_3_0, ())) next) (Int.toNat (88000)) w_2_0 w_4_0 ∧
  0 ≤ (16) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : Bool) => sequential_generatedRoot_6 params i (current, (w_5_0, ())) next) (Int.toNat (16)) w_4_0 w_6_0 ∧
  0 ≤ (16) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : Bool) => sequential_generatedRoot_8 params i (current, (w_7_0, ())) next) (Int.toNat (16)) w_6_0 w_8_0 ∧
  0 ≤ (17600) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : Bool) => sequential_generatedRoot_10 params i (current, (w_9_0, ())) next) (Int.toNat (17600)) w_8_0 w_10_0 ∧
  0 ≤ (17600) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : Bool) => sequential_generatedRoot_12 params i (current, (w_11_0, ())) next) (Int.toNat (17600)) w_10_0 w_12_0 ∧
  0 ≤ (16) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : Bool) => sequential_generatedRoot_14 params i (current, (w_13_0, ())) next) (Int.toNat (16)) w_12_0 w_14_0 ∧
  0 ≤ (16) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : Bool) => sequential_generatedRoot_16 params i (current, (w_15_0, ())) next) (Int.toNat (16)) w_14_0 w_16_0 ∧
  outputs = w_16_0

abbrev generatedRoot.body (params : Params) (inputs : (Fin 176000 → Int) × (Fin 176000 → Int) × (Fin 32 → Int) × (Fin 32 → Int) × (Fin 35200 → Int) × (Fin 35200 → Int) × (Fin 32 → Int) × (Fin 32 → Int) × Unit) (outputs : Bool) (witness : generatedRoot.Witness) : Prop :=
  let _params := params
  let w_1_0 : Fin 176000 → Int := inputs.1
  let w_3_0 : Fin 176000 → Int := inputs.2.1
  let w_5_0 : Fin 32 → Int := inputs.2.2.1
  let w_7_0 : Fin 32 → Int := inputs.2.2.2.1
  let w_9_0 : Fin 35200 → Int := inputs.2.2.2.2.1
  let w_11_0 : Fin 35200 → Int := inputs.2.2.2.2.2.1
  let w_13_0 : Fin 32 → Int := inputs.2.2.2.2.2.2.1
  let w_15_0 : Fin 32 → Int := inputs.2.2.2.2.2.2.2.1
  let w_0_0 : Bool := true
  let w_2_0 := witness.w_2_0
  let w_4_0 := witness.w_4_0
  let w_6_0 := witness.w_6_0
  let w_8_0 := witness.w_8_0
  let w_10_0 := witness.w_10_0
  let w_12_0 := witness.w_12_0
  let w_14_0 := witness.w_14_0
  let w_16_0 := witness.w_16_0
  generatedRoot.constraints_0 params w_1_0 w_3_0 w_5_0 w_7_0 w_9_0 w_11_0 w_13_0 w_15_0 w_0_0 w_2_0 w_4_0 w_6_0 w_8_0 w_10_0 w_12_0 w_14_0 w_16_0 outputs

def generatedRoot (params : Params) (inputs : (Fin 176000 → Int) × (Fin 176000 → Int) × (Fin 32 → Int) × (Fin 32 → Int) × (Fin 35200 → Int) × (Fin 35200 → Int) × (Fin 32 → Int) × (Fin 32 → Int) × Unit) (outputs : Bool) : Prop :=
  ∃ witness : generatedRoot.Witness,
    generatedRoot.body params inputs outputs witness


end Requirement_0
