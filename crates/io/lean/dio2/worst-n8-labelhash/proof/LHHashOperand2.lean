import LHHashRelAlgebra
import LHHashSigns
import LHLastInput
import Stage_evaluate_Facts
import GenRel

/-! Generated initial hash-operand contracts from actual selectors. -/
set_option autoImplicit false
set_option maxHeartbeats 4000000
set_option maxRecDepth 200000
namespace Stage_evaluate
open Mxx.Primitives MxxRuntime MxxExponentLut LHProof RefreshTopProof.Gen
/-- Actual input operand 2: a selected initial bit or known public sign. -/
theorem hash_operand_2 {backend : BackendContext} {model : HashModel} {params : Params}
    {step member : Nat} (c : parallel_sequential_generatedRoot_79_526.Ctx backend model params step member) {out : _}
    (hb : parallel_sequential_generatedRoot_79_526.body backend model params step member c.inputs out c.witness)
    {sm : ErrorPoly 8} {G : ExactMatrix modulus_0 8 1 25} (μ : Fin 8 → ErrorPoly 8)
    (hμ : ∀ i, μ i = 1 ∨ μ i = -1)
    (hclear : ∀ i, parallel_sequential_generatedRoot_79_526.w_338_0 c i = fun _ _ ↦ reducePoly modulus_0 8 (μ i))
    (hchain : ∀ i : Fin 8, Rel sm (rootKey model (parallel_sequential_generatedRoot_79_526.w_12_0 c) tagChain
      [.bytes wMember, .integer (Int.ofNat i)] (Int.ofNat step))
      (fun j ↦ reducePoly modulus_0 8 (μ i * unitPair sm j) • G)
      ![parallel_sequential_generatedRoot_79_526.w_85_0 c i, parallel_sequential_generatedRoot_79_526.w_96_0 c i] 1)
    (hpub : Rel sm (rootKey model (parallel_sequential_generatedRoot_79_526.w_12_0 c) tagLabel
      [.bytes wMember, .integer 1] (Int.ofNat step))
      (fun j ↦ reducePoly modulus_0 8 (unitPair sm j) • G)
      ![parallel_sequential_generatedRoot_79_526.w_89_0 c, parallel_sequential_generatedRoot_79_526.w_98_0 c] 1) :
    ∃ α : ErrorPoly 8, (α = 1 ∨ α = -1) ∧
      Rel sm ![![parallel_sequential_generatedRoot_79_526.w_206_0 c, parallel_sequential_generatedRoot_79_526.w_213_0 c], ![parallel_sequential_generatedRoot_79_526.w_223_0 c, parallel_sequential_generatedRoot_79_526.w_227_0 c]] (fun j ↦ reducePoly modulus_0 8 (α * unitPair sm j) • G)
        ![parallel_sequential_generatedRoot_79_526.w_247_0 c, parallel_sequential_generatedRoot_79_526.w_250_0 c] 1 ∧ parallel_sequential_generatedRoot_79_526.w_406_0 c = fun _ _ ↦ reducePoly modulus_0 8 α := by
  have F := parallel_sequential_generatedRoot_79_526.facts c hb
  obtain ⟨pos, hpos, hread⟩ := F.c10.h241_0
  have hkey_chain : ![![parallel_sequential_generatedRoot_79_526.w_199_0 c, parallel_sequential_generatedRoot_79_526.w_210_0 c], ![parallel_sequential_generatedRoot_79_526.w_220_0 c, parallel_sequential_generatedRoot_79_526.w_224_0 c]] = rootKey model (parallel_sequential_generatedRoot_79_526.w_12_0 c) tagChain
      [.bytes wMember, .integer (Int.fmod (parallel_sequential_generatedRoot_79_526.w_188_0 c) 8)] (Int.ofNat step) := by
    rw [LHProof.hashSample_eq F.c7.h199_0, LHProof.hashSample_eq F.c8.h210_0, LHProof.hashSample_eq F.c9.h220_0, LHProof.hashSample_eq F.c9.h224_0]
    rfl
  have hkey_pub : ![![parallel_sequential_generatedRoot_79_526.w_200_0 c, parallel_sequential_generatedRoot_79_526.w_211_0 c], ![parallel_sequential_generatedRoot_79_526.w_221_0 c, parallel_sequential_generatedRoot_79_526.w_225_0 c]] = rootKey model (parallel_sequential_generatedRoot_79_526.w_12_0 c) tagLabel
      [.bytes wMember, .integer (1)] (Int.ofNat step) := by
    rw [LHProof.hashSample_eq F.c7.h200_0, LHProof.hashSample_eq F.c8.h211_0, LHProof.hashSample_eq F.c9.h221_0, LHProof.hashSample_eq F.c9.h225_0]
    rfl
  have hpos' : Int.ofNat pos = Int.fmod (parallel_sequential_generatedRoot_79_526.w_188_0 c) 8 := by
    simpa only [parallel_sequential_generatedRoot_79_526.w_239_0, parallel_sequential_generatedRoot_79_526.w_240_0, Int.fmod_eq_emod_of_nonneg _ (by decide : (0 : Int) ≤ 8)] using hpos
  rw [← hpos'] at hkey_chain
  have hR0 : ![parallel_sequential_generatedRoot_79_526.w_241_0 c, parallel_sequential_generatedRoot_79_526.w_248_0 c] = ![parallel_sequential_generatedRoot_79_526.w_85_0 c pos, parallel_sequential_generatedRoot_79_526.w_96_0 c pos] := by
    funext j
    fin_cases j
    · exact hash_family_at F.c10.h241_0 pos hpos
    · exact hash_family_at F.c10.h248_0 pos hpos
  have h0 : Rel sm ![![parallel_sequential_generatedRoot_79_526.w_199_0 c, parallel_sequential_generatedRoot_79_526.w_210_0 c], ![parallel_sequential_generatedRoot_79_526.w_220_0 c, parallel_sequential_generatedRoot_79_526.w_224_0 c]]
      (fun j ↦ reducePoly modulus_0 8 (μ pos * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_526.w_241_0 c, parallel_sequential_generatedRoot_79_526.w_248_0 c] 1 := by
    rw [hkey_chain, hR0]
    exact hchain pos
  have h2 : Rel sm ![![parallel_sequential_generatedRoot_79_526.w_200_0 c, parallel_sequential_generatedRoot_79_526.w_211_0 c], ![parallel_sequential_generatedRoot_79_526.w_221_0 c, parallel_sequential_generatedRoot_79_526.w_225_0 c]]
      (fun j ↦ reducePoly modulus_0 8 ((1 : ErrorPoly 8) * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_526.w_89_0 c, parallel_sequential_generatedRoot_79_526.w_98_0 c] 1 := by
    rw [hkey_pub]
    simpa only [one_mul] using hpub
  have hphase : ((parallel_sequential_generatedRoot_79_526.w_403_0 c) % 16).toNat < 16 := by
    have h0 := Int.emod_nonneg (parallel_sequential_generatedRoot_79_526.w_403_0 c) (by decide : (16 : Int) ≠ 0)
    have h1 := Int.emod_lt_of_pos (parallel_sequential_generatedRoot_79_526.w_403_0 c) (by decide : (0 : Int) < 16)
    omega
  have h1 : Rel sm ![![parallel_sequential_generatedRoot_79_526.w_205_0 c, parallel_sequential_generatedRoot_79_526.w_212_0 c], ![parallel_sequential_generatedRoot_79_526.w_222_0 c, parallel_sequential_generatedRoot_79_526.w_226_0 c]]
      (fun j ↦ reducePoly modulus_0 8 ((Xe ((parallel_sequential_generatedRoot_79_526.w_403_0 c) % 16).toNat : ErrorPoly 8) * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_526.w_246_0 c, parallel_sequential_generatedRoot_79_526.w_249_0 c] 1 := by
    have h := hash_rel_scale_message (smulGain_root_pow (n := 8) (by decide) ((parallel_sequential_generatedRoot_79_526.w_403_0 c) % 16).toNat) h2
    simp only [mul_one, one_mul] at h
    convert h using 1
    · funext a j r column
      fin_cases a <;> fin_cases j <;>
        norm_num [parallel_sequential_generatedRoot_79_526.w_203_0, parallel_sequential_generatedRoot_79_526.w_204_0, parallel_sequential_generatedRoot_79_526.w_205_0, parallel_sequential_generatedRoot_79_526.w_212_0, parallel_sequential_generatedRoot_79_526.w_222_0, parallel_sequential_generatedRoot_79_526.w_226_0, parallel_sequential_generatedRoot_79_526.w_244_0, parallel_sequential_generatedRoot_79_526.w_245_0, parallel_sequential_generatedRoot_79_526.w_246_0, parallel_sequential_generatedRoot_79_526.w_249_0, parallel_sequential_generatedRoot_79_526.w_403_0, parallel_sequential_generatedRoot_79_526.w_402_0,
          multiplyMonomial, reducePoly_Xe, Matrix.cons_val_zero, Matrix.cons_val_one,
          Matrix.smul_apply, smul_eq_mul]
      all_goals ring
      all_goals rfl
    · funext j r column
      fin_cases j <;>
        norm_num [parallel_sequential_generatedRoot_79_526.w_203_0, parallel_sequential_generatedRoot_79_526.w_204_0, parallel_sequential_generatedRoot_79_526.w_205_0, parallel_sequential_generatedRoot_79_526.w_212_0, parallel_sequential_generatedRoot_79_526.w_222_0, parallel_sequential_generatedRoot_79_526.w_226_0, parallel_sequential_generatedRoot_79_526.w_244_0, parallel_sequential_generatedRoot_79_526.w_245_0, parallel_sequential_generatedRoot_79_526.w_246_0, parallel_sequential_generatedRoot_79_526.w_249_0, parallel_sequential_generatedRoot_79_526.w_403_0, parallel_sequential_generatedRoot_79_526.w_402_0,
          multiplyMonomial, reducePoly_Xe, Matrix.cons_val_zero, Matrix.cons_val_one,
          Matrix.smul_apply, smul_eq_mul]
      all_goals ring
      all_goals rfl
  have hP0 : parallel_sequential_generatedRoot_79_526.w_398_0 c = fun _ _ ↦ reducePoly modulus_0 8 (μ pos) := by
    have h := hash_family_at F.c16.h398_0 pos hpos
    exact h.trans (hclear pos)
  have hP1 : parallel_sequential_generatedRoot_79_526.w_404_0 c = fun _ _ ↦ reducePoly modulus_0 8 (Xe ((parallel_sequential_generatedRoot_79_526.w_403_0 c) % 16).toNat : ErrorPoly 8) := by
    funext i j
    fin_cases i; fin_cases j
    simp only [parallel_sequential_generatedRoot_79_526.w_404_0, parallel_sequential_generatedRoot_79_526.w_399_0, multiplyMonomial,
      Matrix.one_apply_eq, one_mul, reducePoly_Xe]
    all_goals rfl
  have hP2 : parallel_sequential_generatedRoot_79_526.w_405_0 c = fun _ _ ↦ reducePoly modulus_0 8 (1 : ErrorPoly 8) := by
    funext i j
    fin_cases i; fin_cases j
    simp only [map_one]; rfl
  obtain ⟨b, hr, hp⟩ := hash_rel_select
    (![μ pos, (Xe ((parallel_sequential_generatedRoot_79_526.w_403_0 c) % 16).toNat : ErrorPoly 8), 1]) (![ ![![parallel_sequential_generatedRoot_79_526.w_199_0 c, parallel_sequential_generatedRoot_79_526.w_210_0 c], ![parallel_sequential_generatedRoot_79_526.w_220_0 c, parallel_sequential_generatedRoot_79_526.w_224_0 c]], ![![parallel_sequential_generatedRoot_79_526.w_205_0 c, parallel_sequential_generatedRoot_79_526.w_212_0 c], ![parallel_sequential_generatedRoot_79_526.w_222_0 c, parallel_sequential_generatedRoot_79_526.w_226_0 c]], ![![parallel_sequential_generatedRoot_79_526.w_200_0 c, parallel_sequential_generatedRoot_79_526.w_211_0 c], ![parallel_sequential_generatedRoot_79_526.w_221_0 c, parallel_sequential_generatedRoot_79_526.w_225_0 c]] ]) (![ ![parallel_sequential_generatedRoot_79_526.w_241_0 c, parallel_sequential_generatedRoot_79_526.w_248_0 c], ![parallel_sequential_generatedRoot_79_526.w_246_0 c, parallel_sequential_generatedRoot_79_526.w_249_0 c], ![parallel_sequential_generatedRoot_79_526.w_89_0 c, parallel_sequential_generatedRoot_79_526.w_98_0 c] ])
    (by intro b; fin_cases b <;> assumption)
    (A := ![![parallel_sequential_generatedRoot_79_526.w_206_0 c, parallel_sequential_generatedRoot_79_526.w_213_0 c], ![parallel_sequential_generatedRoot_79_526.w_223_0 c, parallel_sequential_generatedRoot_79_526.w_227_0 c]]) (c := ![parallel_sequential_generatedRoot_79_526.w_247_0 c, parallel_sequential_generatedRoot_79_526.w_250_0 c]) (payload := parallel_sequential_generatedRoot_79_526.w_406_0 c)
    (by intro a j; fin_cases a <;> fin_cases j
        · exact F.c8.h206_0
        · exact F.c8.h213_0
        · exact F.c9.h223_0
        · exact F.c10.h227_0
    )
    (by intro j; fin_cases j
        · exact F.c10.h247_0
        · exact F.c10.h250_0
    )
    (by simpa only [List.ofFn_succ, List.ofFn_zero, Matrix.cons_val_zero,
      Matrix.cons_val_one, hP0, hP1, hP2] using F.c17.h406_0)
  refine ⟨![μ pos, (Xe ((parallel_sequential_generatedRoot_79_526.w_403_0 c) % 16).toNat : ErrorPoly 8), 1] b, ?_, hr, hp⟩
  fin_cases b
  · exact hμ pos
  · simpa only [parallel_sequential_generatedRoot_79_526.w_403_0, parallel_sequential_generatedRoot_79_526.w_402_0, mul_comm] using
      hash_error_sign_monomial (parallel_sequential_generatedRoot_79_526.w_401_0 c)
  · exact Or.inl rfl

end Stage_evaluate
