import LHHashIndices
import Stage_obfuscate_Facts

/-! Generated matching actual label hash operand indices. -/
set_option autoImplicit false
set_option maxHeartbeats 4000000
namespace LHProof
open Mxx.Primitives MxxRuntime MxxExponentLut
/-- Actual parity index 685/167, with the selected published-family offset. -/
theorem hash_key_index_685 {backend : BackendContext} {model : HashModel}
    {pe : Stage_evaluate.Params} {po : Stage_obfuscate.Params}
    (cS : Stage_evaluate.sequential_generatedRoot_79.Ctx backend model pe 0) {outE : _}
    (hbS : Stage_evaluate.sequential_generatedRoot_79.body backend model pe 0 cS.inputs outE cS.witness)
    (x : Fin 2) (cP : Stage_obfuscate.parallel_generatedRoot_20.Ctx backend model po x) {outO : _}
    (hbP : Stage_obfuscate.parallel_generatedRoot_20.body backend model po x cP.inputs outO cP.witness) :
    Stage_obfuscate.parallel_generatedRoot_20.w_167_0 cP 0 =
      1600 * (Int.ofNat x) + Stage_evaluate.sequential_generatedRoot_79.w_685_0 cS 0 := by
  have h := (Stage_obfuscate.parallel_generatedRoot_20.facts cP hbP).c9.h167_0 (0 : Fin 1)
  rw [Stage_evaluate.hash_index_685 cS hbS]
  norm_num [Stage_obfuscate.parallel_parallel_generatedRoot_20_167, Stage_obfuscate.parallel_parallel_generatedRoot_20_167.constraints_0,
    Stage_obfuscate.parallel_generatedRoot_20.w_6_0, Stage_obfuscate.parallel_generatedRoot_20.w_5_0,
    Stage_obfuscate.parallel_generatedRoot_20.w_3_0, Stage_obfuscate.parallel_generatedRoot_20.w_2_0,
    Stage_obfuscate.parallel_generatedRoot_20.w_1_0, MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  have hx := x.isLt
  omega
/-- Actual parity index 696/178, with the selected published-family offset. -/
theorem hash_key_index_696 {backend : BackendContext} {model : HashModel}
    {pe : Stage_evaluate.Params} {po : Stage_obfuscate.Params}
    (cS : Stage_evaluate.sequential_generatedRoot_79.Ctx backend model pe 0) {outE : _}
    (hbS : Stage_evaluate.sequential_generatedRoot_79.body backend model pe 0 cS.inputs outE cS.witness)
    (x : Fin 2) (cP : Stage_obfuscate.parallel_generatedRoot_20.Ctx backend model po x) {outO : _}
    (hbP : Stage_obfuscate.parallel_generatedRoot_20.body backend model po x cP.inputs outO cP.witness) :
    Stage_obfuscate.parallel_generatedRoot_20.w_178_0 cP 0 =
      1600 * (Int.ofNat x) + Stage_evaluate.sequential_generatedRoot_79.w_696_0 cS 0 := by
  have h := (Stage_obfuscate.parallel_generatedRoot_20.facts cP hbP).c10.h178_0 (0 : Fin 1)
  rw [Stage_evaluate.hash_index_696 cS hbS]
  norm_num [Stage_obfuscate.parallel_parallel_generatedRoot_20_178, Stage_obfuscate.parallel_parallel_generatedRoot_20_178.constraints_0,
    Stage_obfuscate.parallel_generatedRoot_20.w_6_0, Stage_obfuscate.parallel_generatedRoot_20.w_5_0,
    Stage_obfuscate.parallel_generatedRoot_20.w_3_0, Stage_obfuscate.parallel_generatedRoot_20.w_2_0,
    Stage_obfuscate.parallel_generatedRoot_20.w_1_0, MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  have hx := x.isLt
  omega
/-- Actual parity index 684/166, with the selected published-family offset. -/
theorem hash_key_index_684 {backend : BackendContext} {model : HashModel}
    {pe : Stage_evaluate.Params} {po : Stage_obfuscate.Params}
    (cS : Stage_evaluate.sequential_generatedRoot_79.Ctx backend model pe 0) {outE : _}
    (hbS : Stage_evaluate.sequential_generatedRoot_79.body backend model pe 0 cS.inputs outE cS.witness)
    (x : Fin 2) (cP : Stage_obfuscate.parallel_generatedRoot_20.Ctx backend model po x) {outO : _}
    (hbP : Stage_obfuscate.parallel_generatedRoot_20.body backend model po x cP.inputs outO cP.witness) :
    Stage_obfuscate.parallel_generatedRoot_20.w_166_0 cP 0 =
      1600 * (Int.ofNat x) + Stage_evaluate.sequential_generatedRoot_79.w_684_0 cS 0 := by
  have h := (Stage_obfuscate.parallel_generatedRoot_20.facts cP hbP).c9.h166_0 (0 : Fin 1)
  rw [Stage_evaluate.hash_index_684 cS hbS]
  norm_num [Stage_obfuscate.parallel_parallel_generatedRoot_20_166, Stage_obfuscate.parallel_parallel_generatedRoot_20_166.constraints_0,
    Stage_obfuscate.parallel_generatedRoot_20.w_6_0, Stage_obfuscate.parallel_generatedRoot_20.w_5_0,
    Stage_obfuscate.parallel_generatedRoot_20.w_3_0, Stage_obfuscate.parallel_generatedRoot_20.w_2_0,
    Stage_obfuscate.parallel_generatedRoot_20.w_1_0, MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  have hx := x.isLt
  omega
/-- Actual parity index 695/177, with the selected published-family offset. -/
theorem hash_key_index_695 {backend : BackendContext} {model : HashModel}
    {pe : Stage_evaluate.Params} {po : Stage_obfuscate.Params}
    (cS : Stage_evaluate.sequential_generatedRoot_79.Ctx backend model pe 0) {outE : _}
    (hbS : Stage_evaluate.sequential_generatedRoot_79.body backend model pe 0 cS.inputs outE cS.witness)
    (x : Fin 2) (cP : Stage_obfuscate.parallel_generatedRoot_20.Ctx backend model po x) {outO : _}
    (hbP : Stage_obfuscate.parallel_generatedRoot_20.body backend model po x cP.inputs outO cP.witness) :
    Stage_obfuscate.parallel_generatedRoot_20.w_177_0 cP 0 =
      1600 * (Int.ofNat x) + Stage_evaluate.sequential_generatedRoot_79.w_695_0 cS 0 := by
  have h := (Stage_obfuscate.parallel_generatedRoot_20.facts cP hbP).c10.h177_0 (0 : Fin 1)
  rw [Stage_evaluate.hash_index_695 cS hbS]
  norm_num [Stage_obfuscate.parallel_parallel_generatedRoot_20_177, Stage_obfuscate.parallel_parallel_generatedRoot_20_177.constraints_0,
    Stage_obfuscate.parallel_generatedRoot_20.w_6_0, Stage_obfuscate.parallel_generatedRoot_20.w_5_0,
    Stage_obfuscate.parallel_generatedRoot_20.w_3_0, Stage_obfuscate.parallel_generatedRoot_20.w_2_0,
    Stage_obfuscate.parallel_generatedRoot_20.w_1_0, MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  have hx := x.isLt
  omega
/-- Actual parity index 683/165, with the selected published-family offset. -/
theorem hash_key_index_683 {backend : BackendContext} {model : HashModel}
    {pe : Stage_evaluate.Params} {po : Stage_obfuscate.Params}
    (cS : Stage_evaluate.sequential_generatedRoot_79.Ctx backend model pe 0) {outE : _}
    (hbS : Stage_evaluate.sequential_generatedRoot_79.body backend model pe 0 cS.inputs outE cS.witness)
    (x : Fin 2) (cP : Stage_obfuscate.parallel_generatedRoot_20.Ctx backend model po x) {outO : _}
    (hbP : Stage_obfuscate.parallel_generatedRoot_20.body backend model po x cP.inputs outO cP.witness) :
    Stage_obfuscate.parallel_generatedRoot_20.w_165_0 cP 0 =
      1600 * (Int.ofNat x) + Stage_evaluate.sequential_generatedRoot_79.w_683_0 cS 0 := by
  have h := (Stage_obfuscate.parallel_generatedRoot_20.facts cP hbP).c9.h165_0 (0 : Fin 1)
  rw [Stage_evaluate.hash_index_683 cS hbS]
  norm_num [Stage_obfuscate.parallel_parallel_generatedRoot_20_165, Stage_obfuscate.parallel_parallel_generatedRoot_20_165.constraints_0,
    Stage_obfuscate.parallel_generatedRoot_20.w_6_0, Stage_obfuscate.parallel_generatedRoot_20.w_5_0,
    Stage_obfuscate.parallel_generatedRoot_20.w_3_0, Stage_obfuscate.parallel_generatedRoot_20.w_2_0,
    Stage_obfuscate.parallel_generatedRoot_20.w_1_0, MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  have hx := x.isLt
  omega
/-- Actual parity index 694/176, with the selected published-family offset. -/
theorem hash_key_index_694 {backend : BackendContext} {model : HashModel}
    {pe : Stage_evaluate.Params} {po : Stage_obfuscate.Params}
    (cS : Stage_evaluate.sequential_generatedRoot_79.Ctx backend model pe 0) {outE : _}
    (hbS : Stage_evaluate.sequential_generatedRoot_79.body backend model pe 0 cS.inputs outE cS.witness)
    (x : Fin 2) (cP : Stage_obfuscate.parallel_generatedRoot_20.Ctx backend model po x) {outO : _}
    (hbP : Stage_obfuscate.parallel_generatedRoot_20.body backend model po x cP.inputs outO cP.witness) :
    Stage_obfuscate.parallel_generatedRoot_20.w_176_0 cP 0 =
      1600 * (Int.ofNat x) + Stage_evaluate.sequential_generatedRoot_79.w_694_0 cS 0 := by
  have h := (Stage_obfuscate.parallel_generatedRoot_20.facts cP hbP).c10.h176_0 (0 : Fin 1)
  rw [Stage_evaluate.hash_index_694 cS hbS]
  norm_num [Stage_obfuscate.parallel_parallel_generatedRoot_20_176, Stage_obfuscate.parallel_parallel_generatedRoot_20_176.constraints_0,
    Stage_obfuscate.parallel_generatedRoot_20.w_6_0, Stage_obfuscate.parallel_generatedRoot_20.w_5_0,
    Stage_obfuscate.parallel_generatedRoot_20.w_3_0, Stage_obfuscate.parallel_generatedRoot_20.w_2_0,
    Stage_obfuscate.parallel_generatedRoot_20.w_1_0, MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  have hx := x.isLt
  omega
/-- Actual parity index 682/164, with the selected published-family offset. -/
theorem hash_key_index_682 {backend : BackendContext} {model : HashModel}
    {pe : Stage_evaluate.Params} {po : Stage_obfuscate.Params}
    (cS : Stage_evaluate.sequential_generatedRoot_79.Ctx backend model pe 0) {outE : _}
    (hbS : Stage_evaluate.sequential_generatedRoot_79.body backend model pe 0 cS.inputs outE cS.witness)
    (x : Fin 2) (cP : Stage_obfuscate.parallel_generatedRoot_20.Ctx backend model po x) {outO : _}
    (hbP : Stage_obfuscate.parallel_generatedRoot_20.body backend model po x cP.inputs outO cP.witness) :
    Stage_obfuscate.parallel_generatedRoot_20.w_164_0 cP 0 =
      1600 * (Int.ofNat x) + Stage_evaluate.sequential_generatedRoot_79.w_682_0 cS 0 := by
  have h := (Stage_obfuscate.parallel_generatedRoot_20.facts cP hbP).c9.h164_0 (0 : Fin 1)
  rw [Stage_evaluate.hash_index_682 cS hbS]
  norm_num [Stage_obfuscate.parallel_parallel_generatedRoot_20_164, Stage_obfuscate.parallel_parallel_generatedRoot_20_164.constraints_0,
    Stage_obfuscate.parallel_generatedRoot_20.w_6_0, Stage_obfuscate.parallel_generatedRoot_20.w_5_0,
    Stage_obfuscate.parallel_generatedRoot_20.w_3_0, Stage_obfuscate.parallel_generatedRoot_20.w_2_0,
    Stage_obfuscate.parallel_generatedRoot_20.w_1_0, MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  have hx := x.isLt
  omega
/-- Actual parity index 693/175, with the selected published-family offset. -/
theorem hash_key_index_693 {backend : BackendContext} {model : HashModel}
    {pe : Stage_evaluate.Params} {po : Stage_obfuscate.Params}
    (cS : Stage_evaluate.sequential_generatedRoot_79.Ctx backend model pe 0) {outE : _}
    (hbS : Stage_evaluate.sequential_generatedRoot_79.body backend model pe 0 cS.inputs outE cS.witness)
    (x : Fin 2) (cP : Stage_obfuscate.parallel_generatedRoot_20.Ctx backend model po x) {outO : _}
    (hbP : Stage_obfuscate.parallel_generatedRoot_20.body backend model po x cP.inputs outO cP.witness) :
    Stage_obfuscate.parallel_generatedRoot_20.w_175_0 cP 0 =
      1600 * (Int.ofNat x) + Stage_evaluate.sequential_generatedRoot_79.w_693_0 cS 0 := by
  have h := (Stage_obfuscate.parallel_generatedRoot_20.facts cP hbP).c10.h175_0 (0 : Fin 1)
  rw [Stage_evaluate.hash_index_693 cS hbS]
  norm_num [Stage_obfuscate.parallel_parallel_generatedRoot_20_175, Stage_obfuscate.parallel_parallel_generatedRoot_20_175.constraints_0,
    Stage_obfuscate.parallel_generatedRoot_20.w_6_0, Stage_obfuscate.parallel_generatedRoot_20.w_5_0,
    Stage_obfuscate.parallel_generatedRoot_20.w_3_0, Stage_obfuscate.parallel_generatedRoot_20.w_2_0,
    Stage_obfuscate.parallel_generatedRoot_20.w_1_0, MxxIR.selectInt, Int.fmod, Int.fdiv] at h ⊢
  have hx := x.isLt
  omega
end LHProof
