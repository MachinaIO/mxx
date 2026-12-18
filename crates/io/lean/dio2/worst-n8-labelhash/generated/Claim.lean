import Backend
import Stage_obfuscate
import Stage_evaluate
import Requirement_0
import Ideal

set_option maxRecDepth 16384
set_option maxHeartbeats 2000000

namespace GeneratedClaim

local notation "mxxNat0" => 1809251394327365744250316798798350396453362684746139641520435240552807944993
local notation "mxxMat0" => Mxx.Primitives.ExactMatrix mxxNat0 8 2 54
local notation "mxxMat1" => Mxx.Primitives.ExactMatrix mxxNat0 8 1 25
local notation "mxxMat2" => Mxx.Primitives.ExactMatrix mxxNat0 8 1 54
local notation "mxxMat3" => Mxx.Primitives.ExactMatrix mxxNat0 8 54 1

structure ExternalInputs where
  input_0 : Fin 1 → Int
  input_1 : Fin 8 → Int
  input_2 : ByteArray
  input_3 : ByteArray
  input_4 : ByteArray
  input_5 : Fin 8 → Int
  input_6 : Fin 35200 → Int
  input_7 : Fin 35200 → Int
  input_8 : Fin 32 → Int
  input_9 : Fin 32 → Int
  input_10 : Fin 32 → Int
  input_11 : Fin 32 → Int
  input_12 : Fin 176000 → Int
  input_13 : Fin 176000 → Int
  input_14 : Fin 35200 → Int
  input_15 : Fin 35200 → Int
  input_16 : Fin 32 → Int
  input_17 : Fin 32 → Int
  input_18 : Fin 32 → Int
  input_19 : Fin 32 → Int
  input_20 : Fin 176000 → Int
  input_21 : Fin 176000 → Int
  input_22 : Fin 2 → Int
  input_23 : Fin 2 → Int
  input_24 : Int

def ValidExternals (external : ExternalInputs) : Prop :=
  (∀ contract_i_0 : Fin 1, ((0 : Int) ≤ (external.input_0 contract_i_0) ∧ (external.input_0 contract_i_0) ≤ (15 : Int))) ∧
  (∀ contract_i_0 : Fin 8, ((0 : Int) ≤ (external.input_1 contract_i_0) ∧ (external.input_1 contract_i_0) ≤ (1 : Int))) ∧
  (external.input_2).size = 32 ∧
  (external.input_3).size = 32 ∧
  (external.input_4).size = 32 ∧
  (∀ contract_i_0 : Fin 8, ((0 : Int) ≤ (external.input_5 contract_i_0) ∧ (external.input_5 contract_i_0) ≤ (1 : Int))) ∧
  (∀ contract_i_0 : Fin 35200, ((0 : Int) ≤ (external.input_6 contract_i_0) ∧ (external.input_6 contract_i_0) ≤ (1 : Int))) ∧
  (∀ contract_i_0 : Fin 35200, ((0 : Int) ≤ (external.input_7 contract_i_0) ∧ (external.input_7 contract_i_0) ≤ (1 : Int))) ∧
  (∀ contract_i_0 : Fin 32, ((0 : Int) ≤ (external.input_8 contract_i_0) ∧ (external.input_8 contract_i_0) ≤ (1 : Int))) ∧
  (∀ contract_i_0 : Fin 32, ((0 : Int) ≤ (external.input_9 contract_i_0) ∧ (external.input_9 contract_i_0) ≤ (1 : Int))) ∧
  (∀ contract_i_0 : Fin 32, ((0 : Int) ≤ (external.input_10 contract_i_0) ∧ (external.input_10 contract_i_0) ≤ (1 : Int))) ∧
  (∀ contract_i_0 : Fin 32, ((0 : Int) ≤ (external.input_11 contract_i_0) ∧ (external.input_11 contract_i_0) ≤ (1 : Int))) ∧
  (∀ contract_i_0 : Fin 176000, ((0 : Int) ≤ (external.input_12 contract_i_0) ∧ (external.input_12 contract_i_0) ≤ (1 : Int))) ∧
  (∀ contract_i_0 : Fin 176000, ((0 : Int) ≤ (external.input_13 contract_i_0) ∧ (external.input_13 contract_i_0) ≤ (1 : Int))) ∧
  (∀ contract_i_0 : Fin 35200, ((0 : Int) ≤ (external.input_14 contract_i_0) ∧ (external.input_14 contract_i_0) ≤ (1 : Int))) ∧
  (∀ contract_i_0 : Fin 35200, ((0 : Int) ≤ (external.input_15 contract_i_0) ∧ (external.input_15 contract_i_0) ≤ (1 : Int))) ∧
  (∀ contract_i_0 : Fin 32, ((0 : Int) ≤ (external.input_16 contract_i_0) ∧ (external.input_16 contract_i_0) ≤ (1 : Int))) ∧
  (∀ contract_i_0 : Fin 32, ((0 : Int) ≤ (external.input_17 contract_i_0) ∧ (external.input_17 contract_i_0) ≤ (1 : Int))) ∧
  (∀ contract_i_0 : Fin 32, ((0 : Int) ≤ (external.input_18 contract_i_0) ∧ (external.input_18 contract_i_0) ≤ (1 : Int))) ∧
  (∀ contract_i_0 : Fin 32, ((0 : Int) ≤ (external.input_19 contract_i_0) ∧ (external.input_19 contract_i_0) ≤ (1 : Int))) ∧
  (∀ contract_i_0 : Fin 176000, ((0 : Int) ≤ (external.input_20 contract_i_0) ∧ (external.input_20 contract_i_0) ≤ (1 : Int))) ∧
  (∀ contract_i_0 : Fin 176000, ((0 : Int) ≤ (external.input_21 contract_i_0) ∧ (external.input_21 contract_i_0) ≤ (1 : Int))) ∧
  (∀ contract_i_0 : Fin 2, ((0 : Int) ≤ (external.input_22 contract_i_0) ∧ (external.input_22 contract_i_0) ≤ (1 : Int))) ∧
  (∀ contract_i_0 : Fin 2, ((0 : Int) ≤ (external.input_23 contract_i_0) ∧ (external.input_23 contract_i_0) ≤ (1 : Int))) ∧
  ((0 : Int) ≤ external.input_24 ∧ external.input_24 ≤ (1 : Int))

structure Execution where
  «stage_0» : (Fin 1 → mxxMat0) × (Fin 640 → mxxMat1) × (Fin 640 → mxxMat1) × (Fin 640 → mxxMat1) × (Fin 640 → mxxMat1) × (Fin 3200 → mxxMat1) × (Fin 3200 → mxxMat1) × (Fin 3200 → mxxMat1) × (Fin 3200 → mxxMat1) × (Fin 2 → mxxMat1) × (Fin 2 → mxxMat1) × (Fin 2 → mxxMat1) × (Fin 2 → mxxMat1) × (Fin 16 → mxxMat1) × (Fin 16 → mxxMat1) × (Fin 16 → mxxMat1) × (Fin 16 → mxxMat1) × (Fin 1 → mxxMat1) × (Fin 1 → mxxMat1) × (Fin 1 → mxxMat1) × (Fin 1 → mxxMat1) × (Fin 1 → mxxMat2) × (Fin 1 → mxxMat1) × (Fin 1 → mxxMat1) × (Fin 1 → mxxMat1) × (Fin 1 → mxxMat1) × (Fin 8 → mxxMat1) × (Fin 8 → mxxMat1) × (Fin 8 → mxxMat1) × (Fin 8 → mxxMat1) × (Fin 8 → mxxMat1) × (Fin 8 → mxxMat1) × (Fin 8 → mxxMat1) × (Fin 8 → mxxMat1) × (Fin 16 → mxxMat1) × (Fin 16 → mxxMat1) × (Fin 16 → mxxMat1) × (Fin 16 → mxxMat1) × (Fin 2 → mxxMat3) × (Fin 2 → mxxMat1) × (Fin 2 → mxxMat1) × (Fin 32 → mxxMat1) × (Fin 32 → mxxMat1) × (Fin 32 → mxxMat1) × (Fin 32 → mxxMat1) × (Fin 8 → mxxMat1) × (Fin 8 → mxxMat1) × (Fin 8 → mxxMat1) × (Fin 8 → mxxMat1) × (Fin 16 → mxxMat1) × (Fin 16 → mxxMat1) × (Fin 16 → mxxMat1) × (Fin 16 → mxxMat1) × (Fin 16 → mxxMat1) × (Fin 16 → mxxMat1) × (Fin 16 → mxxMat1) × (Fin 16 → mxxMat1) × (Fin 16 → mxxMat1) × (Fin 16 → mxxMat1) × (Fin 16 → mxxMat1) × (Fin 16 → mxxMat1) × (Fin 16 → mxxMat1) × (Fin 16 → mxxMat1) × (Fin 16 → mxxMat1) × (Fin 16 → mxxMat1) × (Fin 14 → mxxMat1) × (Fin 14 → mxxMat1) × (Fin 14 → mxxMat1) × (Fin 14 → mxxMat1) × (Fin 16 → mxxMat1) × (Fin 16 → mxxMat1) × (Fin 16 → mxxMat1) × (Fin 16 → mxxMat1) × (Fin 540 → mxxMat3) × (Fin 4000 → mxxMat3) × (Fin 4000 → mxxMat3) × (Fin 500 → mxxMat3) × (Fin 500 → mxxMat3) × (Fin 500 → mxxMat3) × (Fin 500 → mxxMat3) × (Fin 2 → mxxMat1) × (Fin 2 → mxxMat1) × (Fin 32 → mxxMat1) × (Fin 32 → mxxMat1) × (Fin 32 → mxxMat1) × (Fin 32 → mxxMat1) × (Fin 35200 → mxxMat1) × (Fin 35200 → mxxMat1) × (Fin 35200 → mxxMat1) × (Fin 35200 → mxxMat1) × (Fin 176000 → mxxMat1) × (Fin 176000 → mxxMat1) × (Fin 176000 → mxxMat1) × (Fin 176000 → mxxMat1) × Unit
  «stage_1» : Int
  «requirement_0» : Bool
  «ideal» : Int

def stage_0_params : Stage_obfuscate.Params := { «unit» := () }

def stage_1_params : Stage_evaluate.Params := { «unit» := () }

def requirement_0_params : Requirement_0.Params := { «unit» := () }

def ideal_params : Ideal.Params := { «unit» := () }

def Runs (hashModel : MxxRuntime.HashModel) (external : ExternalInputs)
    (execution : Execution) : Prop :=
  ValidExternals external ∧
  Stage_obfuscate.generatedRoot Backend.backend hashModel stage_0_params ((external.input_4, external.input_24, external.input_0, external.input_1, external.input_2, external.input_5, external.input_23, external.input_10, external.input_11, external.input_19, external.input_18, external.input_3, external.input_8, external.input_9, external.input_6, external.input_7, external.input_12, external.input_13, external.input_17, external.input_16, external.input_15, external.input_14, external.input_21, external.input_20, ())) execution.«stage_0» ∧
  Stage_evaluate.generatedRoot Backend.backend hashModel stage_1_params ((execution.«stage_0».2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, execution.«stage_0».2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, execution.«stage_0».2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, execution.«stage_0».2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, execution.«stage_0».2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, execution.«stage_0».2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, execution.«stage_0».2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, execution.«stage_0».2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, execution.«stage_0».2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, execution.«stage_0».2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, execution.«stage_0».2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, execution.«stage_0».2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, execution.«stage_0».2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, external.input_0, external.input_1, execution.«stage_0».2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, external.input_22, execution.«stage_0».2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, execution.«stage_0».2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, execution.«stage_0».2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, execution.«stage_0».2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, external.input_4, execution.«stage_0».2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, execution.«stage_0».2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, execution.«stage_0».2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, execution.«stage_0».2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, external.input_17, external.input_16, external.input_3, execution.«stage_0».2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, execution.«stage_0».2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, execution.«stage_0».2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, execution.«stage_0».2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, execution.«stage_0».2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, execution.«stage_0».2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, execution.«stage_0».2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, execution.«stage_0».2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, execution.«stage_0».2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, execution.«stage_0».2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, execution.«stage_0».2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, execution.«stage_0».2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, external.input_15, external.input_14, execution.«stage_0».2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, execution.«stage_0».2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, execution.«stage_0».2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, execution.«stage_0».2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, execution.«stage_0».2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, execution.«stage_0».2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, execution.«stage_0».2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, execution.«stage_0».2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, external.input_21, external.input_20, execution.«stage_0».2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, execution.«stage_0».2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, execution.«stage_0».2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, execution.«stage_0».2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, execution.«stage_0».2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, execution.«stage_0».2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, execution.«stage_0».2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, execution.«stage_0».2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, execution.«stage_0».2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, execution.«stage_0».2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, execution.«stage_0».2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, execution.«stage_0».2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, execution.«stage_0».2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, execution.«stage_0».2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, execution.«stage_0».2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, execution.«stage_0».2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, execution.«stage_0».2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, execution.«stage_0».2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, execution.«stage_0».2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, execution.«stage_0».2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, execution.«stage_0».1, execution.«stage_0».2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, execution.«stage_0».2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, execution.«stage_0».2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, execution.«stage_0».2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, execution.«stage_0».2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, external.input_2, execution.«stage_0».2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, execution.«stage_0».2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, execution.«stage_0».2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, execution.«stage_0».2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, execution.«stage_0».2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, execution.«stage_0».2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, external.input_19, external.input_18, execution.«stage_0».2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, execution.«stage_0».2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, execution.«stage_0».2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, execution.«stage_0».2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, ())) execution.«stage_1» ∧
  Requirement_0.generatedRoot requirement_0_params ((external.input_12, external.input_13, external.input_8, external.input_9, external.input_6, external.input_7, external.input_10, external.input_11, ())) execution.«requirement_0» ∧
  Ideal.generatedRoot ideal_params ((external.input_24, external.input_5, external.input_22, external.input_23, ())) execution.«ideal» ∧
  execution.«requirement_0» = true

/-- Every execution's endpoint equals the ideal one. -/
def CorrectnessClaim : Prop :=
  ∀ hashModel external execution, Runs hashModel external execution →
    execution.«stage_1» = execution.«ideal»

end GeneratedClaim
