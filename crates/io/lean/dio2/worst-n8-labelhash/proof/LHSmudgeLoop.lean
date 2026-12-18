import LHSmudgeLast
import LHPrfLoop

/-!
# The readout LUT of the decoder smudge's members `1..7`
-/

set_option maxHeartbeats 4000000
set_option autoImplicit false

namespace Stage_evaluate

open Mxx.Primitives MxxRuntime MxxExponentLut LHProof
open scoped BigOperators

theorem member_shift {n : Nat} (hn : n < 7) :
    ((n + 1 : Nat) : Int) = Int.fmod ((1 + Int.ofNat n) + 0 * Int.fdiv 8 1) 8 := by
  interval_cases n <;> decide

/-- **The readout LUT of member `n + 1`** in the member loop: the odd digit `readoutDigit z`,
placed at `X^(n + 1)`. -/
theorem lut1L_member {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {n : Nat} (hn : n < 7) (ctx : sequential_generatedRoot_451.Ctx backend hashModel params n)
    {outputs : (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × (Mxx.Primitives.ExactMatrix modulus_0 8 1 25) × Unit}
    (hbody : sequential_generatedRoot_451.body backend hashModel params n ctx.inputs outputs ctx.witness)
    {L : MxxRuntime.RegularLayout modulus_0} (hL : backend.regularLayout modulus_0 8 = some L)
    (hexact : L.droppedModuli = 0) (hm : 1 * L.digitCount = 25)
    {G : ExactMatrix modulus_0 8 1 25} (hG : gadgetMatrixRuns backend 4096 25 G)
    {sm tp : ErrorPoly 8} {z B Bh : Nat}
    (henc : Rel sm (luttotal_sequential_generatedRoot_451_226.A ctx)
      (fun j ↦ reducePoly modulus_0 8 (Xe z * unitPair tp j) • G) (luttotal_sequential_generatedRoot_451_226.x ctx) B)
    (hhelp : ∀ i : Nat, (hi : i < 8) → ∀ pos : Fin 8,
      ((pos : Nat) : Int) = luttotal_sequential_generatedRoot_451_226.sel ctx i →
      Rel sm (luttotal_sequential_generatedRoot_451_226.P ctx i)
        (fun j ↦ reducePoly modulus_0 8 (unitPair (substT (luttotal_sequential_generatedRoot_451_226.index ctx i).toNat sm) j) • G)
        ![luttotal_sequential_generatedRoot_451_226.fam0 ctx pos, luttotal_sequential_generatedRoot_451_226.fam1 ctx pos] Bh)
    (hswitch : ∀ (i : Fin 8) j, reducePoly modulus_0 8
        (substT (luttotal_sequential_generatedRoot_451_226.index ctx i).toNat tp) •
          luttotal_sequential_generatedRoot_451_226.bAt ctx i 0 j + luttotal_sequential_generatedRoot_451_226.bAt ctx i 1 j =
        (((Stage_obfuscate.inv8 : Nat) : ExactPoly modulus_0 8) *
          ∑ k : Fin 8, ((Stage_obfuscate.readoutTable k : Int) : ExactPoly modulus_0 8) *
            X modulus_0 ^ ((MxxIR.selectInt (Int.ofNat i) [1, 3, 5, 7, 9, 11, 13, 15]).toNat * (2 * 8 - k))) •
          (reducePoly modulus_0 8 (unitPair tp j) • G)) :
    Rel sm ![![sequential_generatedRoot_451.w_202_0 ctx, sequential_generatedRoot_451.w_208_0 ctx],
        ![sequential_generatedRoot_451.w_214_0 ctx, sequential_generatedRoot_451.w_220_0 ctx]]
      (fun j ↦ reducePoly modulus_0 8 (((readoutDigit z : Int) : ErrorPoly 8) * Xe (n + 1) * unitPair tp j) • G)
      ![sequential_generatedRoot_451.w_228_0 ctx, sequential_generatedRoot_451.w_236_0 ctx]
      (8 * ((25 + 25) * 8 * Bh * (L.base / 2) + (25 + 25) * 8 * B * (L.base / 2)) + 8 * (8 * 1 * 0)) := by
  have hodd : ∀ i : Nat, i < 8 → Odd (luttotal_sequential_generatedRoot_451_226.index ctx i).toNat := by
    intro i hi
    simp only [luttotal_sequential_generatedRoot_451_226.index]
    interval_cases i <;> decide
  have hodd' : ∀ i : Fin 8, Odd (MxxIR.selectInt (Int.ofNat i) [1, 3, 5, 7, 9, 11, 13, 15]).toNat :=
    fun i ↦ hodd i i.isLt
  have hT := luttotal_sequential_generatedRoot_451_226 ctx hbody hL hexact hm hG hodd henc
    (fun i hi pos hp ↦ by
      have := hhelp i hi pos hp
      rwa [substT_eq (hodd i hi)] at this)
  have hwalsh : ∑ i : Fin 8, reducePoly modulus_0 8
      (substT (luttotal_sequential_generatedRoot_451_226.index ctx i).toNat (Xe (n := 8) z)) *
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
    (luttotal_sequential_generatedRoot_451_226.index ctx) (sp := tp) (μ := Xe z)
    (ν := ((readoutDigit z : Int) : ErrorPoly 8)) (Δ := 1)
    (fun i ↦ polyNorm_substT_Xe _ _) (luttotal_sequential_generatedRoot_451_226.bAt ctx) hT
    (eB := fun _ _ ↦ 0) (BB := 0)
    (fun i j ↦ by rw [hswitch i j, reduceMatrix_zero', add_zero, one_mul, smul_smul])
    (fun _ _ ↦ coeffBound_zero') hwalsh
  have hK : luttotal_sequential_generatedRoot_451_226.key ctx L hm = ![![sequential_generatedRoot_451.w_200_0 ctx, sequential_generatedRoot_451.w_206_0 ctx],
      ![sequential_generatedRoot_451.w_212_0 ctx, sequential_generatedRoot_451.w_218_0 ctx]] := by
    rw [luttotal_sequential_generatedRoot_451_226_keywires ctx hbody hL hm]
    funext k j
    fin_cases k <;> fin_cases j <;> rfl
  have hR : luttotal_sequential_generatedRoot_451_226.row ctx L hm = ![sequential_generatedRoot_451.w_226_0 ctx, sequential_generatedRoot_451.w_234_0 ctx] := by
    funext j
    fin_cases j <;> rfl
  rw [hK, hR] at hF
  have hS := RefreshTopProof.Gen.rel_monomial_gen (by norm_num) hF (k := n + 1) (by omega)
  have eK : (fun a j ↦ multiplyMonomial (![![sequential_generatedRoot_451.w_200_0 ctx, sequential_generatedRoot_451.w_206_0 ctx],
      ![sequential_generatedRoot_451.w_212_0 ctx, sequential_generatedRoot_451.w_218_0 ctx]] a j) ((n + 1 : Nat) : Int)) =
      ![![sequential_generatedRoot_451.w_202_0 ctx, sequential_generatedRoot_451.w_208_0 ctx],
        ![sequential_generatedRoot_451.w_214_0 ctx, sequential_generatedRoot_451.w_220_0 ctx]] := by
    funext a j
    fin_cases a <;> fin_cases j <;> exact congrArg _ (member_shift hn)
  have eR : (fun j ↦ multiplyMonomial (![sequential_generatedRoot_451.w_226_0 ctx, sequential_generatedRoot_451.w_234_0 ctx] j)
      ((n + 1 : Nat) : Int)) = ![sequential_generatedRoot_451.w_228_0 ctx, sequential_generatedRoot_451.w_236_0 ctx] := by
    funext j
    fin_cases j <;> exact congrArg _ (member_shift hn)
  rw [eK, eR] at hS
  refine Rel.target_eq hS (funext fun j ↦ ?_)
  rw [smul_smul, ← map_mul]
  congr 2
  ring

end Stage_evaluate
