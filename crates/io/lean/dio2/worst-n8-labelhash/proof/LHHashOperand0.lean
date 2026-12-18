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
/-- Actual input operand 0: a selected initial bit or known public sign. -/
theorem hash_operand_0 {backend : BackendContext} {model : HashModel} {params : Params}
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
      Rel sm ![![parallel_sequential_generatedRoot_79_526.w_43_0 c, parallel_sequential_generatedRoot_79_526.w_53_0 c], ![parallel_sequential_generatedRoot_79_526.w_69_0 c, parallel_sequential_generatedRoot_79_526.w_73_0 c]] (fun j ↦ reducePoly modulus_0 8 (α * unitPair sm j) • G)
        ![parallel_sequential_generatedRoot_79_526.w_95_0 c, parallel_sequential_generatedRoot_79_526.w_100_0 c] 1 ∧ parallel_sequential_generatedRoot_79_526.w_349_0 c = fun _ _ ↦ reducePoly modulus_0 8 α := by
  have F := parallel_sequential_generatedRoot_79_526.facts c hb
  obtain ⟨pos, hpos, hread⟩ := F.c3.h88_0
  have hkey_chain : ![![parallel_sequential_generatedRoot_79_526.w_36_0 c, parallel_sequential_generatedRoot_79_526.w_50_0 c], ![parallel_sequential_generatedRoot_79_526.w_66_0 c, parallel_sequential_generatedRoot_79_526.w_70_0 c]] = rootKey model (parallel_sequential_generatedRoot_79_526.w_12_0 c) tagChain
      [.bytes wMember, .integer (Int.fmod (parallel_sequential_generatedRoot_79_526.w_25_0 c) 8)] (Int.ofNat step) := by
    rw [LHProof.hashSample_eq F.c0.h36_0, LHProof.hashSample_eq F.c1.h50_0, LHProof.hashSample_eq F.c3.h66_0, LHProof.hashSample_eq F.c3.h70_0]
    rfl
  have hkey_pub : ![![parallel_sequential_generatedRoot_79_526.w_37_0 c, parallel_sequential_generatedRoot_79_526.w_51_0 c], ![parallel_sequential_generatedRoot_79_526.w_67_0 c, parallel_sequential_generatedRoot_79_526.w_71_0 c]] = rootKey model (parallel_sequential_generatedRoot_79_526.w_12_0 c) tagLabel
      [.bytes wMember, .integer (1)] (Int.ofNat step) := by
    rw [LHProof.hashSample_eq F.c0.h37_0, LHProof.hashSample_eq F.c1.h51_0, LHProof.hashSample_eq F.c3.h67_0, LHProof.hashSample_eq F.c3.h71_0]
    rfl
  have hpos' : Int.ofNat pos = Int.fmod (parallel_sequential_generatedRoot_79_526.w_25_0 c) 8 := by
    simpa only [parallel_sequential_generatedRoot_79_526.w_86_0, parallel_sequential_generatedRoot_79_526.w_87_0, Int.fmod_eq_emod_of_nonneg _ (by decide : (0 : Int) ≤ 8)] using hpos
  rw [← hpos'] at hkey_chain
  have hR0 : ![parallel_sequential_generatedRoot_79_526.w_88_0 c, parallel_sequential_generatedRoot_79_526.w_97_0 c] = ![parallel_sequential_generatedRoot_79_526.w_85_0 c pos, parallel_sequential_generatedRoot_79_526.w_96_0 c pos] := by
    funext j
    fin_cases j
    · exact hash_family_at F.c3.h88_0 pos hpos
    · exact hash_family_at F.c3.h97_0 pos hpos
  have h0 : Rel sm ![![parallel_sequential_generatedRoot_79_526.w_36_0 c, parallel_sequential_generatedRoot_79_526.w_50_0 c], ![parallel_sequential_generatedRoot_79_526.w_66_0 c, parallel_sequential_generatedRoot_79_526.w_70_0 c]]
      (fun j ↦ reducePoly modulus_0 8 (μ pos * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_526.w_88_0 c, parallel_sequential_generatedRoot_79_526.w_97_0 c] 1 := by
    rw [hkey_chain, hR0]
    exact hchain pos
  have h2 : Rel sm ![![parallel_sequential_generatedRoot_79_526.w_37_0 c, parallel_sequential_generatedRoot_79_526.w_51_0 c], ![parallel_sequential_generatedRoot_79_526.w_67_0 c, parallel_sequential_generatedRoot_79_526.w_71_0 c]]
      (fun j ↦ reducePoly modulus_0 8 ((1 : ErrorPoly 8) * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_526.w_89_0 c, parallel_sequential_generatedRoot_79_526.w_98_0 c] 1 := by
    rw [hkey_pub]
    simpa only [one_mul] using hpub
  have hphase : ((parallel_sequential_generatedRoot_79_526.w_346_0 c) % 16).toNat < 16 := by
    have h0 := Int.emod_nonneg (parallel_sequential_generatedRoot_79_526.w_346_0 c) (by decide : (16 : Int) ≠ 0)
    have h1 := Int.emod_lt_of_pos (parallel_sequential_generatedRoot_79_526.w_346_0 c) (by decide : (0 : Int) < 16)
    omega
  have h1 : Rel sm ![![parallel_sequential_generatedRoot_79_526.w_42_0 c, parallel_sequential_generatedRoot_79_526.w_52_0 c], ![parallel_sequential_generatedRoot_79_526.w_68_0 c, parallel_sequential_generatedRoot_79_526.w_72_0 c]]
      (fun j ↦ reducePoly modulus_0 8 ((Xe ((parallel_sequential_generatedRoot_79_526.w_346_0 c) % 16).toNat : ErrorPoly 8) * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_526.w_94_0 c, parallel_sequential_generatedRoot_79_526.w_99_0 c] 1 := by
    have h := hash_rel_scale_message (smulGain_root_pow (n := 8) (by decide) ((parallel_sequential_generatedRoot_79_526.w_346_0 c) % 16).toNat) h2
    simp only [mul_one, one_mul] at h
    convert h using 1
    · funext a j r column
      fin_cases a <;> fin_cases j <;>
        norm_num [parallel_sequential_generatedRoot_79_526.w_40_0, parallel_sequential_generatedRoot_79_526.w_41_0, parallel_sequential_generatedRoot_79_526.w_42_0, parallel_sequential_generatedRoot_79_526.w_52_0, parallel_sequential_generatedRoot_79_526.w_68_0, parallel_sequential_generatedRoot_79_526.w_72_0, parallel_sequential_generatedRoot_79_526.w_92_0, parallel_sequential_generatedRoot_79_526.w_93_0, parallel_sequential_generatedRoot_79_526.w_94_0, parallel_sequential_generatedRoot_79_526.w_99_0, parallel_sequential_generatedRoot_79_526.w_346_0, parallel_sequential_generatedRoot_79_526.w_345_0,
          multiplyMonomial, reducePoly_Xe, Matrix.cons_val_zero, Matrix.cons_val_one,
          Matrix.smul_apply, smul_eq_mul]
      all_goals ring
      all_goals rfl
    · funext j r column
      fin_cases j <;>
        norm_num [parallel_sequential_generatedRoot_79_526.w_40_0, parallel_sequential_generatedRoot_79_526.w_41_0, parallel_sequential_generatedRoot_79_526.w_42_0, parallel_sequential_generatedRoot_79_526.w_52_0, parallel_sequential_generatedRoot_79_526.w_68_0, parallel_sequential_generatedRoot_79_526.w_72_0, parallel_sequential_generatedRoot_79_526.w_92_0, parallel_sequential_generatedRoot_79_526.w_93_0, parallel_sequential_generatedRoot_79_526.w_94_0, parallel_sequential_generatedRoot_79_526.w_99_0, parallel_sequential_generatedRoot_79_526.w_346_0, parallel_sequential_generatedRoot_79_526.w_345_0,
          multiplyMonomial, reducePoly_Xe, Matrix.cons_val_zero, Matrix.cons_val_one,
          Matrix.smul_apply, smul_eq_mul]
      all_goals ring
      all_goals rfl
  have hP0 : parallel_sequential_generatedRoot_79_526.w_341_0 c = fun _ _ ↦ reducePoly modulus_0 8 (μ pos) := by
    have h := hash_family_at F.c15.h341_0 pos hpos
    exact h.trans (hclear pos)
  have hP1 : parallel_sequential_generatedRoot_79_526.w_347_0 c = fun _ _ ↦ reducePoly modulus_0 8 (Xe ((parallel_sequential_generatedRoot_79_526.w_346_0 c) % 16).toNat : ErrorPoly 8) := by
    funext i j
    fin_cases i; fin_cases j
    simp only [parallel_sequential_generatedRoot_79_526.w_347_0, parallel_sequential_generatedRoot_79_526.w_342_0, multiplyMonomial,
      Matrix.one_apply_eq, one_mul, reducePoly_Xe]
    all_goals rfl
  have hP2 : parallel_sequential_generatedRoot_79_526.w_348_0 c = fun _ _ ↦ reducePoly modulus_0 8 (1 : ErrorPoly 8) := by
    funext i j
    fin_cases i; fin_cases j
    simp only [map_one]; rfl
  obtain ⟨b, hr, hp⟩ := hash_rel_select
    (![μ pos, (Xe ((parallel_sequential_generatedRoot_79_526.w_346_0 c) % 16).toNat : ErrorPoly 8), 1]) (![ ![![parallel_sequential_generatedRoot_79_526.w_36_0 c, parallel_sequential_generatedRoot_79_526.w_50_0 c], ![parallel_sequential_generatedRoot_79_526.w_66_0 c, parallel_sequential_generatedRoot_79_526.w_70_0 c]], ![![parallel_sequential_generatedRoot_79_526.w_42_0 c, parallel_sequential_generatedRoot_79_526.w_52_0 c], ![parallel_sequential_generatedRoot_79_526.w_68_0 c, parallel_sequential_generatedRoot_79_526.w_72_0 c]], ![![parallel_sequential_generatedRoot_79_526.w_37_0 c, parallel_sequential_generatedRoot_79_526.w_51_0 c], ![parallel_sequential_generatedRoot_79_526.w_67_0 c, parallel_sequential_generatedRoot_79_526.w_71_0 c]] ]) (![ ![parallel_sequential_generatedRoot_79_526.w_88_0 c, parallel_sequential_generatedRoot_79_526.w_97_0 c], ![parallel_sequential_generatedRoot_79_526.w_94_0 c, parallel_sequential_generatedRoot_79_526.w_99_0 c], ![parallel_sequential_generatedRoot_79_526.w_89_0 c, parallel_sequential_generatedRoot_79_526.w_98_0 c] ])
    (by intro b; fin_cases b <;> assumption)
    (A := ![![parallel_sequential_generatedRoot_79_526.w_43_0 c, parallel_sequential_generatedRoot_79_526.w_53_0 c], ![parallel_sequential_generatedRoot_79_526.w_69_0 c, parallel_sequential_generatedRoot_79_526.w_73_0 c]]) (c := ![parallel_sequential_generatedRoot_79_526.w_95_0 c, parallel_sequential_generatedRoot_79_526.w_100_0 c]) (payload := parallel_sequential_generatedRoot_79_526.w_349_0 c)
    (by intro a j; fin_cases a <;> fin_cases j
        · exact F.c1.h43_0
        · exact F.c1.h53_0
        · exact F.c3.h69_0
        · exact F.c3.h73_0
    )
    (by intro j; fin_cases j
        · exact F.c3.h95_0
        · exact F.c4.h100_0
    )
    (by simpa only [List.ofFn_succ, List.ofFn_zero, Matrix.cons_val_zero,
      Matrix.cons_val_one, hP0, hP1, hP2] using F.c15.h349_0)
  refine ⟨![μ pos, (Xe ((parallel_sequential_generatedRoot_79_526.w_346_0 c) % 16).toNat : ErrorPoly 8), 1] b, ?_, hr, hp⟩
  fin_cases b
  · exact hμ pos
  · simpa only [parallel_sequential_generatedRoot_79_526.w_346_0, parallel_sequential_generatedRoot_79_526.w_345_0, mul_comm] using
      hash_error_sign_monomial (parallel_sequential_generatedRoot_79_526.w_344_0 c)
  · exact Or.inl rfl

end Stage_evaluate
