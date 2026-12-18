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
/-- Actual input operand 3: a selected initial bit or known public sign. -/
theorem hash_operand_3 {backend : BackendContext} {model : HashModel} {params : Params}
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
      Rel sm ![![parallel_sequential_generatedRoot_79_526.w_21_0 c, parallel_sequential_generatedRoot_79_526.w_47_0 c], ![parallel_sequential_generatedRoot_79_526.w_57_0 c, parallel_sequential_generatedRoot_79_526.w_63_0 c]] (fun j ↦ reducePoly modulus_0 8 (α * unitPair sm j) • G)
        ![parallel_sequential_generatedRoot_79_526.w_323_0 c, parallel_sequential_generatedRoot_79_526.w_416_0 c] 1 ∧ parallel_sequential_generatedRoot_79_526.w_461_0 c = fun _ _ ↦ reducePoly modulus_0 8 α := by
  have F := parallel_sequential_generatedRoot_79_526.facts c hb
  obtain ⟨pos, hpos, hread⟩ := F.c14.h317_0
  have hkey_chain : ![![parallel_sequential_generatedRoot_79_526.w_13_0 c, parallel_sequential_generatedRoot_79_526.w_44_0 c], ![parallel_sequential_generatedRoot_79_526.w_54_0 c, parallel_sequential_generatedRoot_79_526.w_60_0 c]] = rootKey model (parallel_sequential_generatedRoot_79_526.w_12_0 c) tagChain
      [.bytes wMember, .integer (Int.fmod (parallel_sequential_generatedRoot_79_526.w_1_0 c) 8)] (Int.ofNat step) := by
    rw [LHProof.hashSample_eq F.c0.h13_0, LHProof.hashSample_eq F.c1.h44_0, LHProof.hashSample_eq F.c2.h54_0, LHProof.hashSample_eq F.c2.h60_0]
    rfl
  have hkey_pub : ![![parallel_sequential_generatedRoot_79_526.w_14_0 c, parallel_sequential_generatedRoot_79_526.w_45_0 c], ![parallel_sequential_generatedRoot_79_526.w_55_0 c, parallel_sequential_generatedRoot_79_526.w_61_0 c]] = rootKey model (parallel_sequential_generatedRoot_79_526.w_12_0 c) tagLabel
      [.bytes wMember, .integer (1)] (Int.ofNat step) := by
    rw [LHProof.hashSample_eq F.c0.h14_0, LHProof.hashSample_eq F.c1.h45_0, LHProof.hashSample_eq F.c2.h55_0, LHProof.hashSample_eq F.c2.h61_0]
    rfl
  have hpos' : Int.ofNat pos = Int.fmod (parallel_sequential_generatedRoot_79_526.w_1_0 c) 8 := by
    simpa only [parallel_sequential_generatedRoot_79_526.w_315_0, parallel_sequential_generatedRoot_79_526.w_316_0, Int.fmod_eq_emod_of_nonneg _ (by decide : (0 : Int) ≤ 8)] using hpos
  rw [← hpos'] at hkey_chain
  have hR0 : ![parallel_sequential_generatedRoot_79_526.w_317_0 c, parallel_sequential_generatedRoot_79_526.w_414_0 c] = ![parallel_sequential_generatedRoot_79_526.w_85_0 c pos, parallel_sequential_generatedRoot_79_526.w_96_0 c pos] := by
    funext j
    fin_cases j
    · exact hash_family_at F.c14.h317_0 pos hpos
    · exact hash_family_at F.c17.h414_0 pos hpos
  have h0 : Rel sm ![![parallel_sequential_generatedRoot_79_526.w_13_0 c, parallel_sequential_generatedRoot_79_526.w_44_0 c], ![parallel_sequential_generatedRoot_79_526.w_54_0 c, parallel_sequential_generatedRoot_79_526.w_60_0 c]]
      (fun j ↦ reducePoly modulus_0 8 (μ pos * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_526.w_317_0 c, parallel_sequential_generatedRoot_79_526.w_414_0 c] 1 := by
    rw [hkey_chain, hR0]
    exact hchain pos
  have h2 : Rel sm ![![parallel_sequential_generatedRoot_79_526.w_14_0 c, parallel_sequential_generatedRoot_79_526.w_45_0 c], ![parallel_sequential_generatedRoot_79_526.w_55_0 c, parallel_sequential_generatedRoot_79_526.w_61_0 c]]
      (fun j ↦ reducePoly modulus_0 8 ((1 : ErrorPoly 8) * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_526.w_89_0 c, parallel_sequential_generatedRoot_79_526.w_98_0 c] 1 := by
    rw [hkey_pub]
    simpa only [one_mul] using hpub
  have hphase : ((parallel_sequential_generatedRoot_79_526.w_458_0 c) % 16).toNat < 16 := by
    have h0 := Int.emod_nonneg (parallel_sequential_generatedRoot_79_526.w_458_0 c) (by decide : (16 : Int) ≠ 0)
    have h1 := Int.emod_lt_of_pos (parallel_sequential_generatedRoot_79_526.w_458_0 c) (by decide : (0 : Int) < 16)
    omega
  have h1 : Rel sm ![![parallel_sequential_generatedRoot_79_526.w_20_0 c, parallel_sequential_generatedRoot_79_526.w_46_0 c], ![parallel_sequential_generatedRoot_79_526.w_56_0 c, parallel_sequential_generatedRoot_79_526.w_62_0 c]]
      (fun j ↦ reducePoly modulus_0 8 ((Xe ((parallel_sequential_generatedRoot_79_526.w_458_0 c) % 16).toNat : ErrorPoly 8) * unitPair sm j) • G) ![parallel_sequential_generatedRoot_79_526.w_322_0 c, parallel_sequential_generatedRoot_79_526.w_415_0 c] 1 := by
    have h := hash_rel_scale_message (smulGain_root_pow (n := 8) (by decide) ((parallel_sequential_generatedRoot_79_526.w_458_0 c) % 16).toNat) h2
    simp only [mul_one, one_mul] at h
    convert h using 1
    · funext a j r column
      fin_cases a <;> fin_cases j <;>
        norm_num [parallel_sequential_generatedRoot_79_526.w_18_0, parallel_sequential_generatedRoot_79_526.w_19_0, parallel_sequential_generatedRoot_79_526.w_20_0, parallel_sequential_generatedRoot_79_526.w_46_0, parallel_sequential_generatedRoot_79_526.w_56_0, parallel_sequential_generatedRoot_79_526.w_62_0, parallel_sequential_generatedRoot_79_526.w_320_0, parallel_sequential_generatedRoot_79_526.w_321_0, parallel_sequential_generatedRoot_79_526.w_322_0, parallel_sequential_generatedRoot_79_526.w_415_0, parallel_sequential_generatedRoot_79_526.w_458_0, parallel_sequential_generatedRoot_79_526.w_457_0,
          multiplyMonomial, reducePoly_Xe, Matrix.cons_val_zero, Matrix.cons_val_one,
          Matrix.smul_apply, smul_eq_mul]
      all_goals ring
      all_goals rfl
    · funext j r column
      fin_cases j <;>
        norm_num [parallel_sequential_generatedRoot_79_526.w_18_0, parallel_sequential_generatedRoot_79_526.w_19_0, parallel_sequential_generatedRoot_79_526.w_20_0, parallel_sequential_generatedRoot_79_526.w_46_0, parallel_sequential_generatedRoot_79_526.w_56_0, parallel_sequential_generatedRoot_79_526.w_62_0, parallel_sequential_generatedRoot_79_526.w_320_0, parallel_sequential_generatedRoot_79_526.w_321_0, parallel_sequential_generatedRoot_79_526.w_322_0, parallel_sequential_generatedRoot_79_526.w_415_0, parallel_sequential_generatedRoot_79_526.w_458_0, parallel_sequential_generatedRoot_79_526.w_457_0,
          multiplyMonomial, reducePoly_Xe, Matrix.cons_val_zero, Matrix.cons_val_one,
          Matrix.smul_apply, smul_eq_mul]
      all_goals ring
      all_goals rfl
  have hP0 : parallel_sequential_generatedRoot_79_526.w_453_0 c = fun _ _ ↦ reducePoly modulus_0 8 (μ pos) := by
    have h := hash_family_at F.c19.h453_0 pos hpos
    exact h.trans (hclear pos)
  have hP1 : parallel_sequential_generatedRoot_79_526.w_459_0 c = fun _ _ ↦ reducePoly modulus_0 8 (Xe ((parallel_sequential_generatedRoot_79_526.w_458_0 c) % 16).toNat : ErrorPoly 8) := by
    funext i j
    fin_cases i; fin_cases j
    simp only [parallel_sequential_generatedRoot_79_526.w_459_0, parallel_sequential_generatedRoot_79_526.w_454_0, multiplyMonomial,
      Matrix.one_apply_eq, one_mul, reducePoly_Xe]
    all_goals rfl
  have hP2 : parallel_sequential_generatedRoot_79_526.w_460_0 c = fun _ _ ↦ reducePoly modulus_0 8 (1 : ErrorPoly 8) := by
    funext i j
    fin_cases i; fin_cases j
    simp only [map_one]; rfl
  obtain ⟨b, hr, hp⟩ := hash_rel_select
    (![μ pos, (Xe ((parallel_sequential_generatedRoot_79_526.w_458_0 c) % 16).toNat : ErrorPoly 8), 1]) (![ ![![parallel_sequential_generatedRoot_79_526.w_13_0 c, parallel_sequential_generatedRoot_79_526.w_44_0 c], ![parallel_sequential_generatedRoot_79_526.w_54_0 c, parallel_sequential_generatedRoot_79_526.w_60_0 c]], ![![parallel_sequential_generatedRoot_79_526.w_20_0 c, parallel_sequential_generatedRoot_79_526.w_46_0 c], ![parallel_sequential_generatedRoot_79_526.w_56_0 c, parallel_sequential_generatedRoot_79_526.w_62_0 c]], ![![parallel_sequential_generatedRoot_79_526.w_14_0 c, parallel_sequential_generatedRoot_79_526.w_45_0 c], ![parallel_sequential_generatedRoot_79_526.w_55_0 c, parallel_sequential_generatedRoot_79_526.w_61_0 c]] ]) (![ ![parallel_sequential_generatedRoot_79_526.w_317_0 c, parallel_sequential_generatedRoot_79_526.w_414_0 c], ![parallel_sequential_generatedRoot_79_526.w_322_0 c, parallel_sequential_generatedRoot_79_526.w_415_0 c], ![parallel_sequential_generatedRoot_79_526.w_89_0 c, parallel_sequential_generatedRoot_79_526.w_98_0 c] ])
    (by intro b; fin_cases b <;> assumption)
    (A := ![![parallel_sequential_generatedRoot_79_526.w_21_0 c, parallel_sequential_generatedRoot_79_526.w_47_0 c], ![parallel_sequential_generatedRoot_79_526.w_57_0 c, parallel_sequential_generatedRoot_79_526.w_63_0 c]]) (c := ![parallel_sequential_generatedRoot_79_526.w_323_0 c, parallel_sequential_generatedRoot_79_526.w_416_0 c]) (payload := parallel_sequential_generatedRoot_79_526.w_461_0 c)
    (by intro a j; fin_cases a <;> fin_cases j
        · exact F.c0.h21_0
        · exact F.c1.h47_0
        · exact F.c2.h57_0
        · exact F.c2.h63_0
    )
    (by intro j; fin_cases j
        · exact F.c14.h323_0
        · exact F.c17.h416_0
    )
    (by simpa only [List.ofFn_succ, List.ofFn_zero, Matrix.cons_val_zero,
      Matrix.cons_val_one, hP0, hP1, hP2] using F.c19.h461_0)
  refine ⟨![μ pos, (Xe ((parallel_sequential_generatedRoot_79_526.w_458_0 c) % 16).toNat : ErrorPoly 8), 1] b, ?_, hr, hp⟩
  fin_cases b
  · exact hμ pos
  · simpa only [parallel_sequential_generatedRoot_79_526.w_458_0, parallel_sequential_generatedRoot_79_526.w_457_0, mul_comm] using
      hash_error_sign_monomial (parallel_sequential_generatedRoot_79_526.w_456_0 c)
  · exact Or.inl rfl

end Stage_evaluate
