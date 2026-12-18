import LHLast
import LHObfLut1
import LHSumExists
import LHLastRun

/-!
# The decoder smudge of the last step

The decoder smudge (`crates/exponent-lut/src/decoder/decoding.rs`) of the toy has one member per
coefficient `m < 8`: the readout LUT's odd digit `δ_m`, placed at `X^m`. The member loop
(`generatedRoot:451`) sums them to an encoding of `σ = Σ_m δ_m X^m`; the decoder weighs it by
`2⁻¹` (`w_456 = G⁻¹(2⁻¹)`) and subtracts the public constant `2⁻¹ Σ_m X^m` (`w_460`):
`σ 2⁻¹ - 2⁻¹ Σ_m X^m = Σ_m ((δ_m - 1) / 2) X^m`, whose coefficients are below `|δ|`.
-/

set_option maxHeartbeats 4000000
set_option autoImplicit false

namespace Stage_evaluate

open Mxx.Primitives MxxRuntime MxxExponentLut LHProof Mxx.ExponentLut.Refresh
open scoped BigOperators

/-- The smudge plaintext of the digits `δ`. -/
noncomputable def smudgePoly (δ : Fin 8 → Int) : ErrorPoly 8 := ∑ m : Fin 8, ((δ m : Int) : ErrorPoly 8) * Xe m

/-- The decoder's half `2⁻¹` modulo the evaluation modulus. -/
abbrev half : Nat := 904625697163682872125158399399175198226681342373069820760217620276403972497

theorem two_half : (2 : ExactPoly modulus_0 8) * ((half : Nat) : ExactPoly modulus_0 8) = 1 := by
  have h : 2 * half = 1 + modulus_0 := by norm_num [half, modulus_0]
  have hq : ((modulus_0 : Nat) : ExactPoly modulus_0 8) = 0 := by
    rw [← map_natCast (algebraMap (ZMod modulus_0) (ExactPoly modulus_0 8)), ZMod.natCast_self,
      map_zero]
  calc (2 : ExactPoly modulus_0 8) * ((half : Nat) : ExactPoly modulus_0 8)
      = ((2 * half : Nat) : ExactPoly modulus_0 8) := by push_cast; ring
    _ = 1 := by rw [h, Nat.cast_add, hq, add_zero, Nat.cast_one]

/-- **The decoder smudge's output.** An encoding of the smudge `σ = Σ_m δ_m X^m` in the member
loop's outputs gives the decoder's smudge term and its distance to the public constant. -/
theorem smudge_out {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} (ctx : generatedRoot.Ctx backend hashModel params) {outputs : Int}
    (hbody : generatedRoot.body backend hashModel params ctx.inputs outputs ctx.witness)
    {L : MxxRuntime.RegularLayout modulus_0} (hL : backend.regularLayout modulus_0 8 = some L)
    (hexact : L.droppedModuli = 0) (hm : 1 * L.digitCount = 25)
    {G : ExactMatrix modulus_0 8 1 25} (hG : gadgetMatrixRuns backend 4096 25 G)
    {sm tp : ErrorPoly 8} (δ : Fin 8 → Int) (hodd : ∀ m, Odd (δ m)) (hδ : ∀ m, |δ m| ≤ 7) {Bs : Nat}
    (hrel : Rel sm ![![generatedRoot.w_451_0 ctx, generatedRoot.w_451_1 ctx],
        ![generatedRoot.w_451_2 ctx, generatedRoot.w_451_3 ctx]]
      (fun j ↦ reducePoly modulus_0 8 (smudgePoly δ * unitPair tp j) • G)
      ![generatedRoot.w_451_4 ctx, generatedRoot.w_451_5 ctx] Bs) :
    ∃ (T : ExactMatrix modulus_0 8 1 1) (es : ErrorMatrix 8 1 1) (M : ErrorMatrix 8 1 1),
      generatedRoot.w_457_0 ctx = maskPart (reducePoly modulus_0 8 sm)
        (fun a ↦ ![![generatedRoot.w_451_0 ctx, generatedRoot.w_451_1 ctx],
          ![generatedRoot.w_451_2 ctx, generatedRoot.w_451_3 ctx]] a 1 * generatedRoot.w_456_0 ctx) -
        T + reduceMatrix modulus_0 8 1 1 es ∧ CoeffBound es (25 * 8 * Bs * (L.base / 2)) ∧
      T - generatedRoot.w_460_0 ctx = reduceMatrix modulus_0 8 1 1 M ∧ CoeffBound M 4 := by
  have F := generatedRoot.facts ctx hbody
  obtain ⟨e, he, hx⟩ := output_action (by norm_num) (by norm_num [modulus_0]) L hL hexact hm hG hrel
    F.c21.h454_0 F.c21.h455_0 F.c21.h456_0
  refine ⟨reducePoly modulus_0 8 (smudgePoly δ) • generatedRoot.w_453_0 ctx, e,
    fun _ _ ↦ ∑ m : Fin 8, (((δ m - 1) / 2 : Int) : ErrorPoly 8) * Xe m, ?_, he, ?_, ?_⟩
  · rw [generatedRoot.w_457_0]
    exact hx
  · funext r c
    simp only [Matrix.sub_apply, Matrix.smul_apply, generatedRoot.w_453_0, generatedRoot.w_452_0,
      generatedRoot.w_460_0, matrixScale, liftInteger, allCoefficients, polynomialOfCoefficients,
      reduceMatrix, smudgePoly, map_sum, map_mul, reducePoly_Xe, map_intCast, smul_eq_mul]
    simp only [show Int.toNat 0 = 0 from rfl, pow_zero, Int.cast_one, Nat.cast_one, mul_one]
    rw [Finset.sum_mul, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl (fun m _ ↦ ?_)
    obtain ⟨k, hk⟩ := hodd m
    rw [hk, show (2 * k + 1 - 1) / 2 = k by omega]
    have h2 := two_half
    simp only [X] at h2 ⊢
    push_cast
    linear_combination ((k : ExactPoly modulus_0 8) *
      AdjoinRoot.root (negacyclicModulus 8 (ZMod modulus_0)) ^ (m : Nat)) * h2
  · intro r c i
    rw [Negacyclic.coeff_sum]
    have hterm : ∀ m : Fin 8, Negacyclic.coeff ((((δ m - 1) / 2 : Int) : ErrorPoly 8) * Xe m) i =
        if i.val = m.val then (δ m - 1) / 2 else 0 := by
      intro m
      rw [show ((((δ m - 1) / 2 : Int) : ErrorPoly 8)) =
        algebraMap ℤ (ErrorPoly 8) ((δ m - 1) / 2) from (eq_intCast _ _).symm,
        Negacyclic.coeff_smul, Xe, coeff_root_pow_lt (by norm_num) m.isLt]
      split_ifs <;> simp
    rw [Finset.sum_congr rfl (fun m _ ↦ hterm m)]
    simp only [Fin.val_inj, Finset.sum_ite_eq, Finset.mem_univ, if_true]
    have h2 := abs_le.mp (hδ i)
    omega

/-- The readout LUT's output digit on `X^z`. -/
def readoutDigit (z : Nat) : Int :=
  (-1) ^ (z / 2 ^ 3) * Stage_obfuscate.readoutTable ⟨z % 2 ^ 3, Nat.mod_lt _ (by positivity)⟩

theorem readoutDigit_odd (z : Nat) : Odd (readoutDigit z) ∧ |readoutDigit z| ≤ 7 := by
  unfold readoutDigit
  have hk : z % 2 ^ 3 < 8 := Nat.mod_lt _ (by positivity)
  generalize hw : (⟨z % 2 ^ 3, Nat.mod_lt _ (by positivity)⟩ : Fin 8) = w
  rcases neg_one_pow_eq_or ℤ (z / 2 ^ 3) with h | h <;> rw [h] <;>
    fin_cases w <;> simp [Stage_obfuscate.readoutTable] <;> decide

/-- **The readout LUT of member `0`** at the root: on an encoding of `X^z` under `(t, 1)`, the
summed branches with the obfuscation's switching ciphertexts encode the odd digit
`readoutDigit z`, placed at `X^0`. -/
theorem lut1_member0 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} (ctx : generatedRoot.Ctx backend hashModel params) {outputs : Int}
    (hbody : generatedRoot.body backend hashModel params ctx.inputs outputs ctx.witness)
    {L : MxxRuntime.RegularLayout modulus_0} (hL : backend.regularLayout modulus_0 8 = some L)
    (hexact : L.droppedModuli = 0) (hm : 1 * L.digitCount = 25)
    {G : ExactMatrix modulus_0 8 1 25} (hG : gadgetMatrixRuns backend 4096 25 G)
    {sm tp : ErrorPoly 8} {z B Bh : Nat}
    (henc : Rel sm (luttotal_generatedRoot_442.A ctx)
      (fun j ↦ reducePoly modulus_0 8 (Xe z * unitPair tp j) • G) (luttotal_generatedRoot_442.x ctx) B)
    (hhelp : ∀ i : Nat, (hi : i < 8) → ∀ pos : Fin 8,
      ((pos : Nat) : Int) = luttotal_generatedRoot_442.sel ctx i →
      Rel sm (luttotal_generatedRoot_442.P ctx i)
        (fun j ↦ reducePoly modulus_0 8 (unitPair (substT (luttotal_generatedRoot_442.index ctx i).toNat sm) j) • G)
        ![luttotal_generatedRoot_442.fam0 ctx pos, luttotal_generatedRoot_442.fam1 ctx pos] Bh)
    (hswitch : ∀ (i : Fin 8) j, reducePoly modulus_0 8
        (substT (luttotal_generatedRoot_442.index ctx i).toNat tp) •
          luttotal_generatedRoot_442.bAt ctx i 0 j + luttotal_generatedRoot_442.bAt ctx i 1 j =
        (((Stage_obfuscate.inv8 : Nat) : ExactPoly modulus_0 8) *
          ∑ k : Fin 8, ((Stage_obfuscate.readoutTable k : Int) : ExactPoly modulus_0 8) *
            X modulus_0 ^ ((MxxIR.selectInt (Int.ofNat i) [1, 3, 5, 7, 9, 11, 13, 15]).toNat * (2 * 8 - k))) •
          (reducePoly modulus_0 8 (unitPair tp j) • G)) :
    Rel sm ![![generatedRoot.w_426_0 ctx, generatedRoot.w_430_0 ctx],
        ![generatedRoot.w_434_0 ctx, generatedRoot.w_438_0 ctx]]
      (fun j ↦ reducePoly modulus_0 8 (((readoutDigit z : Int) : ErrorPoly 8) * Xe 0 * unitPair tp j) • G)
      ![generatedRoot.w_444_0 ctx, generatedRoot.w_450_0 ctx]
      (8 * ((25 + 25) * 8 * Bh * (L.base / 2) + (25 + 25) * 8 * B * (L.base / 2)) + 8 * (8 * 1 * 0)) := by
  have F := generatedRoot.facts ctx hbody
  have hodd : ∀ i : Nat, i < 8 → Odd (luttotal_generatedRoot_442.index ctx i).toNat := by
    intro i hi
    simp only [luttotal_generatedRoot_442.index]
    interval_cases i <;> decide
  have hodd' : ∀ i : Fin 8, Odd (MxxIR.selectInt (Int.ofNat i) [1, 3, 5, 7, 9, 11, 13, 15]).toNat :=
    fun i ↦ hodd i i.isLt
  have hT := luttotal_generatedRoot_442 ctx hbody hL hexact hm hG hodd henc
    (fun i hi pos hp ↦ by
      have := hhelp i hi pos hp
      rwa [substT_eq (hodd i hi)] at this)
  have hwalsh : ∑ i : Fin 8, reducePoly modulus_0 8
      (substT (luttotal_generatedRoot_442.index ctx i).toNat (Xe (n := 8) z)) *
        (((Stage_obfuscate.inv8 : Nat) : ExactPoly modulus_0 8) *
          ∑ k : Fin 8, ((Stage_obfuscate.readoutTable k : Int) : ExactPoly modulus_0 8) *
            X modulus_0 ^ ((MxxIR.selectInt (Int.ofNat i) [1, 3, 5, 7, 9, 11, 13, 15]).toNat * (2 * 8 - k))) =
      reducePoly modulus_0 8 ((readoutDigit z : Int) : ErrorPoly 8) := by
    have h := Stage_obfuscate.walsh1 (fun _ ↦ rfl) hodd' z
    refine (Finset.sum_congr rfl (fun i _ ↦ ?_)).trans (h.trans ?_)
    · rw [substT_eq (hodd i i.isLt)]
    · rw [readoutDigit]
      push_cast
      rfl
  have hF := lut_finish_branches (q := modulus_0) (n := 8) (W := 8) (by norm_num)
    (luttotal_generatedRoot_442.index ctx) (sp := tp) (μ := Xe z)
    (ν := ((readoutDigit z : Int) : ErrorPoly 8)) (Δ := 1)
    (fun i ↦ polyNorm_substT_Xe _ _) (luttotal_generatedRoot_442.bAt ctx) hT
    (eB := fun _ _ ↦ 0) (BB := 0)
    (fun i j ↦ by rw [hswitch i j, reduceMatrix_zero', add_zero, one_mul, smul_smul])
    (fun _ _ ↦ coeffBound_zero') hwalsh
  have hK : luttotal_generatedRoot_442.key ctx L hm = ![![generatedRoot.w_424_0 ctx, generatedRoot.w_428_0 ctx],
      ![generatedRoot.w_432_0 ctx, generatedRoot.w_436_0 ctx]] := by
    rw [luttotal_generatedRoot_442_keywires ctx hbody hL hm]
    funext k j
    fin_cases k <;> fin_cases j <;> rfl
  have hR : luttotal_generatedRoot_442.row ctx L hm = ![generatedRoot.w_442_0 ctx, generatedRoot.w_448_0 ctx] := by
    funext j
    fin_cases j <;> rfl
  rw [hK, hR] at hF
  have hS := RefreshTopProof.Gen.rel_monomial_gen (by norm_num) hF (k := 0) (by norm_num)
  have e0 : ∀ y : ExactMatrix modulus_0 8 1 25, multiplyMonomial y ((0 : Nat) : Int) =
      multiplyMonomial y (Int.fmod (0 * Int.fdiv 8 1) 8) := fun y ↦ rfl
  have eK : (fun a j ↦ multiplyMonomial (![![generatedRoot.w_424_0 ctx, generatedRoot.w_428_0 ctx],
      ![generatedRoot.w_432_0 ctx, generatedRoot.w_436_0 ctx]] a j) ((0 : Nat) : Int)) =
      ![![generatedRoot.w_426_0 ctx, generatedRoot.w_430_0 ctx],
        ![generatedRoot.w_434_0 ctx, generatedRoot.w_438_0 ctx]] := by
    funext a j
    fin_cases a <;> fin_cases j <;> rfl
  have eR : (fun j ↦ multiplyMonomial (![generatedRoot.w_442_0 ctx, generatedRoot.w_448_0 ctx] j)
      ((0 : Nat) : Int)) = ![generatedRoot.w_444_0 ctx, generatedRoot.w_450_0 ctx] := by
    funext j
    fin_cases j <;> rfl
  rw [eK, eR] at hS
  refine Rel.target_eq hS (funext fun j ↦ ?_)
  rw [smul_smul, ← map_mul]
  congr 2
  ring

end Stage_evaluate
