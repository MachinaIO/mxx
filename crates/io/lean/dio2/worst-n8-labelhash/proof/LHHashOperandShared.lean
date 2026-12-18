import LHHashSigns
import LHLastInput

/-! Generated equality of actual duplicated initial chi operands. -/
set_option autoImplicit false
set_option maxHeartbeats 4000000
set_option maxRecDepth 200000
namespace Stage_evaluate
open Mxx.Primitives MxxRuntime MxxExponentLut LHProof
/-- Actual duplicate operand outputs 136 and 206 agree. -/
theorem hash_operand_shared_136_206 {backend : BackendContext} {model : HashModel} {params : Params}
    {step member : Nat} (c : parallel_sequential_generatedRoot_79_526.Ctx backend model params step member) {out : _}
    (hb : parallel_sequential_generatedRoot_79_526.body backend model params step member c.inputs out c.witness) :
    parallel_sequential_generatedRoot_79_526.w_136_0 c = parallel_sequential_generatedRoot_79_526.w_206_0 c := by
  have F := parallel_sequential_generatedRoot_79_526.facts c hb
  have h0 : parallel_sequential_generatedRoot_79_526.w_129_0 c = parallel_sequential_generatedRoot_79_526.w_199_0 c := by
    rw [LHProof.hashSample_eq F.c5.h129_0, LHProof.hashSample_eq F.c7.h199_0]
    all_goals rfl
  have h2 : parallel_sequential_generatedRoot_79_526.w_130_0 c = parallel_sequential_generatedRoot_79_526.w_200_0 c := by
    rw [LHProof.hashSample_eq F.c5.h130_0, LHProof.hashSample_eq F.c7.h200_0]
    all_goals rfl
  have h1 : parallel_sequential_generatedRoot_79_526.w_135_0 c = parallel_sequential_generatedRoot_79_526.w_205_0 c := by
    change multiplyMonomial (parallel_sequential_generatedRoot_79_526.w_130_0 c) (parallel_sequential_generatedRoot_79_526.w_134_0 c) =
      multiplyMonomial (parallel_sequential_generatedRoot_79_526.w_200_0 c) (parallel_sequential_generatedRoot_79_526.w_134_0 c)
    exact congrArg (fun v ↦ multiplyMonomial v (parallel_sequential_generatedRoot_79_526.w_134_0 c)) h2
  apply hash_select_unique F.c5.h136_0
  have h := F.c8.h206_0
  change select (parallel_sequential_generatedRoot_79_526.w_128_0 c)
    [parallel_sequential_generatedRoot_79_526.w_199_0 c, parallel_sequential_generatedRoot_79_526.w_205_0 c, parallel_sequential_generatedRoot_79_526.w_200_0 c] (parallel_sequential_generatedRoot_79_526.w_206_0 c) at h
  simpa only [← h0, ← h1, ← h2] using h

/-- Actual duplicate operand outputs 140 and 213 agree. -/
theorem hash_operand_shared_140_213 {backend : BackendContext} {model : HashModel} {params : Params}
    {step member : Nat} (c : parallel_sequential_generatedRoot_79_526.Ctx backend model params step member) {out : _}
    (hb : parallel_sequential_generatedRoot_79_526.body backend model params step member c.inputs out c.witness) :
    parallel_sequential_generatedRoot_79_526.w_140_0 c = parallel_sequential_generatedRoot_79_526.w_213_0 c := by
  have F := parallel_sequential_generatedRoot_79_526.facts c hb
  have h0 : parallel_sequential_generatedRoot_79_526.w_137_0 c = parallel_sequential_generatedRoot_79_526.w_210_0 c := by
    rw [LHProof.hashSample_eq F.c5.h137_0, LHProof.hashSample_eq F.c8.h210_0]
    all_goals rfl
  have h2 : parallel_sequential_generatedRoot_79_526.w_138_0 c = parallel_sequential_generatedRoot_79_526.w_211_0 c := by
    rw [LHProof.hashSample_eq F.c5.h138_0, LHProof.hashSample_eq F.c8.h211_0]
    all_goals rfl
  have h1 : parallel_sequential_generatedRoot_79_526.w_139_0 c = parallel_sequential_generatedRoot_79_526.w_212_0 c := by
    change multiplyMonomial (parallel_sequential_generatedRoot_79_526.w_138_0 c) (parallel_sequential_generatedRoot_79_526.w_134_0 c) =
      multiplyMonomial (parallel_sequential_generatedRoot_79_526.w_211_0 c) (parallel_sequential_generatedRoot_79_526.w_134_0 c)
    exact congrArg (fun v ↦ multiplyMonomial v (parallel_sequential_generatedRoot_79_526.w_134_0 c)) h2
  apply hash_select_unique F.c5.h140_0
  have h := F.c8.h213_0
  change select (parallel_sequential_generatedRoot_79_526.w_128_0 c)
    [parallel_sequential_generatedRoot_79_526.w_210_0 c, parallel_sequential_generatedRoot_79_526.w_212_0 c, parallel_sequential_generatedRoot_79_526.w_211_0 c] (parallel_sequential_generatedRoot_79_526.w_213_0 c) at h
  simpa only [← h0, ← h1, ← h2] using h

/-- Actual duplicate operand outputs 144 and 223 agree. -/
theorem hash_operand_shared_144_223 {backend : BackendContext} {model : HashModel} {params : Params}
    {step member : Nat} (c : parallel_sequential_generatedRoot_79_526.Ctx backend model params step member) {out : _}
    (hb : parallel_sequential_generatedRoot_79_526.body backend model params step member c.inputs out c.witness) :
    parallel_sequential_generatedRoot_79_526.w_144_0 c = parallel_sequential_generatedRoot_79_526.w_223_0 c := by
  have F := parallel_sequential_generatedRoot_79_526.facts c hb
  have h0 : parallel_sequential_generatedRoot_79_526.w_141_0 c = parallel_sequential_generatedRoot_79_526.w_220_0 c := by
    rw [LHProof.hashSample_eq F.c5.h141_0, LHProof.hashSample_eq F.c9.h220_0]
    all_goals rfl
  have h2 : parallel_sequential_generatedRoot_79_526.w_142_0 c = parallel_sequential_generatedRoot_79_526.w_221_0 c := by
    rw [LHProof.hashSample_eq F.c5.h142_0, LHProof.hashSample_eq F.c9.h221_0]
    all_goals rfl
  have h1 : parallel_sequential_generatedRoot_79_526.w_143_0 c = parallel_sequential_generatedRoot_79_526.w_222_0 c := by
    change multiplyMonomial (parallel_sequential_generatedRoot_79_526.w_142_0 c) (parallel_sequential_generatedRoot_79_526.w_134_0 c) =
      multiplyMonomial (parallel_sequential_generatedRoot_79_526.w_221_0 c) (parallel_sequential_generatedRoot_79_526.w_134_0 c)
    exact congrArg (fun v ↦ multiplyMonomial v (parallel_sequential_generatedRoot_79_526.w_134_0 c)) h2
  apply hash_select_unique F.c5.h144_0
  have h := F.c9.h223_0
  change select (parallel_sequential_generatedRoot_79_526.w_128_0 c)
    [parallel_sequential_generatedRoot_79_526.w_220_0 c, parallel_sequential_generatedRoot_79_526.w_222_0 c, parallel_sequential_generatedRoot_79_526.w_221_0 c] (parallel_sequential_generatedRoot_79_526.w_223_0 c) at h
  simpa only [← h0, ← h1, ← h2] using h

/-- Actual duplicate operand outputs 148 and 227 agree. -/
theorem hash_operand_shared_148_227 {backend : BackendContext} {model : HashModel} {params : Params}
    {step member : Nat} (c : parallel_sequential_generatedRoot_79_526.Ctx backend model params step member) {out : _}
    (hb : parallel_sequential_generatedRoot_79_526.body backend model params step member c.inputs out c.witness) :
    parallel_sequential_generatedRoot_79_526.w_148_0 c = parallel_sequential_generatedRoot_79_526.w_227_0 c := by
  have F := parallel_sequential_generatedRoot_79_526.facts c hb
  have h0 : parallel_sequential_generatedRoot_79_526.w_145_0 c = parallel_sequential_generatedRoot_79_526.w_224_0 c := by
    rw [LHProof.hashSample_eq F.c6.h145_0, LHProof.hashSample_eq F.c9.h224_0]
    all_goals rfl
  have h2 : parallel_sequential_generatedRoot_79_526.w_146_0 c = parallel_sequential_generatedRoot_79_526.w_225_0 c := by
    rw [LHProof.hashSample_eq F.c6.h146_0, LHProof.hashSample_eq F.c9.h225_0]
    all_goals rfl
  have h1 : parallel_sequential_generatedRoot_79_526.w_147_0 c = parallel_sequential_generatedRoot_79_526.w_226_0 c := by
    change multiplyMonomial (parallel_sequential_generatedRoot_79_526.w_146_0 c) (parallel_sequential_generatedRoot_79_526.w_134_0 c) =
      multiplyMonomial (parallel_sequential_generatedRoot_79_526.w_225_0 c) (parallel_sequential_generatedRoot_79_526.w_134_0 c)
    exact congrArg (fun v ↦ multiplyMonomial v (parallel_sequential_generatedRoot_79_526.w_134_0 c)) h2
  apply hash_select_unique F.c6.h148_0
  have h := F.c10.h227_0
  change select (parallel_sequential_generatedRoot_79_526.w_128_0 c)
    [parallel_sequential_generatedRoot_79_526.w_224_0 c, parallel_sequential_generatedRoot_79_526.w_226_0 c, parallel_sequential_generatedRoot_79_526.w_225_0 c] (parallel_sequential_generatedRoot_79_526.w_227_0 c) at h
  simpa only [← h0, ← h1, ← h2] using h

/-- Actual duplicate operand outputs 168 and 247 agree. -/
theorem hash_operand_shared_168_247 {backend : BackendContext} {model : HashModel} {params : Params}
    {step member : Nat} (c : parallel_sequential_generatedRoot_79_526.Ctx backend model params step member) {out : _}
    (hb : parallel_sequential_generatedRoot_79_526.body backend model params step member c.inputs out c.witness) :
    parallel_sequential_generatedRoot_79_526.w_168_0 c = parallel_sequential_generatedRoot_79_526.w_247_0 c := by
  have F := parallel_sequential_generatedRoot_79_526.facts c hb
  have h0 : parallel_sequential_generatedRoot_79_526.w_162_0 c = parallel_sequential_generatedRoot_79_526.w_241_0 c := by
    exact (familyGetDynamic_at F.c6.h162_0).trans
      (familyGetDynamic_at F.c10.h241_0).symm
  have h2 : parallel_sequential_generatedRoot_79_526.w_89_0 c = parallel_sequential_generatedRoot_79_526.w_89_0 c := by
    rfl
  have h1 : parallel_sequential_generatedRoot_79_526.w_167_0 c = parallel_sequential_generatedRoot_79_526.w_246_0 c := by
    change multiplyMonomial (parallel_sequential_generatedRoot_79_526.w_89_0 c) (parallel_sequential_generatedRoot_79_526.w_166_0 c) =
      multiplyMonomial (parallel_sequential_generatedRoot_79_526.w_89_0 c) (parallel_sequential_generatedRoot_79_526.w_166_0 c)
    exact congrArg (fun v ↦ multiplyMonomial v (parallel_sequential_generatedRoot_79_526.w_166_0 c)) h2
  apply hash_select_unique F.c6.h168_0
  have h := F.c10.h247_0
  change select (parallel_sequential_generatedRoot_79_526.w_159_0 c)
    [parallel_sequential_generatedRoot_79_526.w_241_0 c, parallel_sequential_generatedRoot_79_526.w_246_0 c, parallel_sequential_generatedRoot_79_526.w_89_0 c] (parallel_sequential_generatedRoot_79_526.w_247_0 c) at h
  simpa only [← h0, ← h1, ← h2] using h

/-- Actual duplicate operand outputs 171 and 250 agree. -/
theorem hash_operand_shared_171_250 {backend : BackendContext} {model : HashModel} {params : Params}
    {step member : Nat} (c : parallel_sequential_generatedRoot_79_526.Ctx backend model params step member) {out : _}
    (hb : parallel_sequential_generatedRoot_79_526.body backend model params step member c.inputs out c.witness) :
    parallel_sequential_generatedRoot_79_526.w_171_0 c = parallel_sequential_generatedRoot_79_526.w_250_0 c := by
  have F := parallel_sequential_generatedRoot_79_526.facts c hb
  have h0 : parallel_sequential_generatedRoot_79_526.w_169_0 c = parallel_sequential_generatedRoot_79_526.w_248_0 c := by
    exact (familyGetDynamic_at F.c6.h169_0).trans
      (familyGetDynamic_at F.c10.h248_0).symm
  have h2 : parallel_sequential_generatedRoot_79_526.w_98_0 c = parallel_sequential_generatedRoot_79_526.w_98_0 c := by
    rfl
  have h1 : parallel_sequential_generatedRoot_79_526.w_170_0 c = parallel_sequential_generatedRoot_79_526.w_249_0 c := by
    change multiplyMonomial (parallel_sequential_generatedRoot_79_526.w_98_0 c) (parallel_sequential_generatedRoot_79_526.w_166_0 c) =
      multiplyMonomial (parallel_sequential_generatedRoot_79_526.w_98_0 c) (parallel_sequential_generatedRoot_79_526.w_166_0 c)
    exact congrArg (fun v ↦ multiplyMonomial v (parallel_sequential_generatedRoot_79_526.w_166_0 c)) h2
  apply hash_select_unique F.c6.h171_0
  have h := F.c10.h250_0
  change select (parallel_sequential_generatedRoot_79_526.w_159_0 c)
    [parallel_sequential_generatedRoot_79_526.w_248_0 c, parallel_sequential_generatedRoot_79_526.w_249_0 c, parallel_sequential_generatedRoot_79_526.w_98_0 c] (parallel_sequential_generatedRoot_79_526.w_250_0 c) at h
  simpa only [← h0, ← h1, ← h2] using h

end Stage_evaluate
