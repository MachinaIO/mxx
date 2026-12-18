import MxxIR
import MxxRuntime

set_option maxRecDepth 16384
set_option maxHeartbeats 2000000

namespace Ideal

structure Params where
  unit : Unit

abbrev parallel_sequential_generatedRoot_4_2.constraints_0 (w_0_0 : Fin 440 → Int) (w_5_0 : Int) (w_6_0 : Int) (outputs : Int) : Prop :=
  0 ≤ w_5_0 ∧
  w_5_0 < 440 ∧
  MxxRuntime.familyGetDynamic w_0_0 w_5_0 w_6_0 ∧
  outputs = w_6_0

def parallel_sequential_generatedRoot_4_2 (_ : MxxRuntime.SampleTape) (_ : List Nat) (params : Params) (_ : Nat) (i_1 : Nat) (inputs : (Fin 440 → Int) × Int × Unit) (outputs : Int) : Prop :=
  let _params := params
  let w_0_0 : Fin 440 → Int := inputs.1
  let w_1_0 : Int := inputs.2.1
  let w_2_0 : Int := 4
  let w_3_0 : Int := (w_1_0 * w_2_0)
  let w_4_0 : Int := (Int.ofNat i_1)
  let w_5_0 : Int := (w_3_0 + w_4_0)
  ∃ (w_6_0 : Int),
    parallel_sequential_generatedRoot_4_2.constraints_0 w_0_0 w_5_0 w_6_0 outputs

set_option genInjectivity false in
set_option genSizeOf false in
structure sequential_generatedRoot_4.Witness where
  w_2_0 : Fin 4 → Int
  w_5_0 : Int
  w_12_0 : Int
  w_16_0 : Int

abbrev sequential_generatedRoot_4.constraints_0 (tape : MxxRuntime.SampleTape) (path : List Nat) (params : Params) (i_0 : Nat) (w_0_0 : Fin 440 → Int) (w_4_0 : Fin 110 → Int) (w_7_0 : Fin 110 → Int) (w_1_0 : Int) (w_2_0 : Fin 4 → Int) (w_5_0 : Int) (w_11_0 : Int) (w_12_0 : Int) (w_15_0 : Int) (w_16_0 : Int) (outputs : Int) : Prop :=
  (4) = 4 ∧
  (∀ i : Fin 4, parallel_sequential_generatedRoot_4_2 tape (path ++ [2, i.val]) params i_0 i (w_0_0, (w_1_0, ())) (w_2_0 i)) ∧
  0 ≤ w_1_0 ∧
  w_1_0 < 110 ∧
  MxxRuntime.familyGetDynamic w_4_0 w_1_0 w_5_0 ∧
  0 ≤ w_11_0 ∧
  w_11_0 < 110 ∧
  MxxRuntime.familyGetDynamic w_7_0 w_11_0 w_12_0 ∧
  0 ≤ w_15_0 ∧
  w_15_0 < 4 ∧
  MxxRuntime.familyGetDynamic w_2_0 w_15_0 w_16_0 ∧
  outputs = w_16_0

abbrev sequential_generatedRoot_4.body (tape : MxxRuntime.SampleTape) (path : List Nat) (params : Params) (i_0 : Nat) (inputs : Int × (Fin 440 → Int) × (Fin 110 → Int) × (Fin 110 → Int) × Unit) (outputs : Int) (witness : sequential_generatedRoot_4.Witness) : Prop :=
  let _params := params
  let w_3_0 : Int := inputs.1
  let w_0_0 : Fin 440 → Int := inputs.2.1
  let w_4_0 : Fin 110 → Int := inputs.2.2.1
  let w_7_0 : Fin 110 → Int := inputs.2.2.2.1
  let w_1_0 : Int := (Int.ofNat i_0)
  let w_2_0 := witness.w_2_0
  let w_5_0 := witness.w_5_0
  let w_6_0 : Int := (w_3_0 + w_5_0)
  let w_8_0 : Int := 1
  let w_9_0 : Int := (w_1_0 * w_8_0)
  let w_10_0 : Int := 0
  let w_11_0 : Int := (w_9_0 + w_10_0)
  let w_12_0 := witness.w_12_0
  let w_13_0 : Int := 1
  let w_14_0 : Int := (w_12_0 * w_13_0)
  let w_15_0 : Int := (w_6_0 + w_14_0)
  let w_16_0 := witness.w_16_0
  sequential_generatedRoot_4.constraints_0 tape path params i_0 w_0_0 w_4_0 w_7_0 w_1_0 w_2_0 w_5_0 w_11_0 w_12_0 w_15_0 w_16_0 outputs

def sequential_generatedRoot_4 (tape : MxxRuntime.SampleTape) (path : List Nat) (params : Params) (i_0 : Nat) (inputs : Int × (Fin 440 → Int) × (Fin 110 → Int) × (Fin 110 → Int) × Unit) (outputs : Int) : Prop :=
  ∃ witness : sequential_generatedRoot_4.Witness,
    sequential_generatedRoot_4.body tape path params i_0 inputs outputs witness

set_option genInjectivity false in
set_option genSizeOf false in
structure generatedRoot.Witness where
  w_4_0 : Int

abbrev generatedRoot.constraints_0 (tape : MxxRuntime.SampleTape) (path : List Nat) (params : Params) (w_0_0 : Int) (w_1_0 : Fin 440 → Int) (w_2_0 : Fin 110 → Int) (w_3_0 : Fin 110 → Int) (w_4_0 : Int) (outputs : Int) : Prop :=
  0 ≤ (110) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : Int) => sequential_generatedRoot_4 tape (path ++ [4, i]) params i (current, (w_1_0, (w_2_0, (w_3_0, ())))) next) (Int.toNat (110)) w_0_0 w_4_0 ∧
  outputs = w_4_0

abbrev generatedRoot.body (tape : MxxRuntime.SampleTape) (path : List Nat) (params : Params) (inputs : Int × (Fin 440 → Int) × (Fin 110 → Int) × (Fin 110 → Int) × Unit) (outputs : Int) (witness : generatedRoot.Witness) : Prop :=
  let _params := params
  let w_0_0 : Int := inputs.1
  let w_1_0 : Fin 440 → Int := inputs.2.1
  let w_2_0 : Fin 110 → Int := inputs.2.2.1
  let w_3_0 : Fin 110 → Int := inputs.2.2.2.1
  let w_4_0 := witness.w_4_0
  generatedRoot.constraints_0 tape path params w_0_0 w_1_0 w_2_0 w_3_0 w_4_0 outputs

def generatedRoot (tape : MxxRuntime.SampleTape) (path : List Nat) (params : Params) (inputs : Int × (Fin 440 → Int) × (Fin 110 → Int) × (Fin 110 → Int) × Unit) (outputs : Int) : Prop :=
  ∃ witness : generatedRoot.Witness,
    generatedRoot.body tape path params inputs outputs witness


end Ideal
