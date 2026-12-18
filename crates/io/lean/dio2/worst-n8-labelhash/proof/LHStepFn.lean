import LHSitesStep
import LHLast
import LHLastInput
import LHRefInput

/-!
# The function program of the refreshing step

Like the last step (`LHLast.last_fn`), the refreshing step's Program multiplies the evaluator bit
`XB[0]` (the public `ONEPUB` row moved by `X^k`, `k = 2 x₀`) publicly into the state, multiplies
the product privately by the RHS ciphertext of `y`, and applies the transition LUT (`LutId(0)`),
whose output row the state decoder refreshes. This module chains the generated sites of the step
body (`LHSitesStep`) up to the finished LUT.
-/

set_option maxHeartbeats 4000000
set_option autoImplicit false

namespace Stage_evaluate

open Mxx.Primitives MxxRuntime MxxExponentLut LHProof Mxx.ExponentLut.Refresh

/-- The exponent of the step's evaluator bit `x₀`: `2 bit`, in the bit's three uses. -/
theorem step_xbit {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 : Nat} (ctx : sequential_generatedRoot_79.Ctx backend hashModel params i_0)
    {outputs : sequential_generatedRoot_79.OutputType}
    (hbody : sequential_generatedRoot_79.body backend hashModel params i_0 ctx.inputs outputs ctx.witness) :
    sequential_generatedRoot_79.w_391_0 ctx = 2 * sequential_generatedRoot_79.w_384_0 ctx ∧
      sequential_generatedRoot_79.w_407_0 ctx = 2 * sequential_generatedRoot_79.w_384_0 ctx ∧
      sequential_generatedRoot_79.w_444_0 ctx = 2 * sequential_generatedRoot_79.w_384_0 ctx := by
  have F := sequential_generatedRoot_79.facts ctx hbody
  have h388 := iterRuns_one F.c18.h388_1
  have h404 := iterRuns_one F.c18.h404_1
  have h441 := iterRuns_one F.c20.h441_1
  simp only [scope_1375, scope_1375.constraints_0, scope_1376, scope_1376.constraints_0,
    scope_1378, scope_1378.constraints_0] at h388 h404 h441
  simp only [Prod.mk.injEq] at h388 h404 h441
  simp only [sequential_generatedRoot_79.w_391_0, sequential_generatedRoot_79.w_389_0,
    sequential_generatedRoot_79.w_390_0, sequential_generatedRoot_79.w_407_0,
    sequential_generatedRoot_79.w_405_0, sequential_generatedRoot_79.w_406_0,
    sequential_generatedRoot_79.w_444_0, sequential_generatedRoot_79.w_442_0,
    sequential_generatedRoot_79.w_443_0, sequential_generatedRoot_79.w_401_0,
    sequential_generatedRoot_79.w_438_0, sequential_generatedRoot_79.w_384_0,
    sequential_generatedRoot_79.w_383_0, sequential_generatedRoot_79.w_400_0,
    sequential_generatedRoot_79.w_437_0]
  rw [h388.2.1, h404.2.1, h441.2.1]
  simp [sequential_generatedRoot_79.w_385_0, sequential_generatedRoot_79.w_386_0,
    sequential_generatedRoot_79.w_387_0, sequential_generatedRoot_79.w_402_0,
    sequential_generatedRoot_79.w_403_0, sequential_generatedRoot_79.w_439_0,
    sequential_generatedRoot_79.w_440_0]

/-- **The state after the step's transition LUT** (like `last_fn`, before any output action). The
step input's `ONEPUB` and `STATE` encodings (targets `(s, 1) G` and `z (t, 1) G`), the evaluator
bit exponent `k`, the RHS relation `t top + bot = y (t, 1) G + e`, the helpers, the switching
ciphertexts and the Walsh identity give the LUT's row as an encoding of `Δ ν (t, 1) G`. -/
theorem step_fn {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 : Nat} (ctx : sequential_generatedRoot_79.Ctx backend hashModel params i_0)
    {outputs : sequential_generatedRoot_79.OutputType}
    (hbody : sequential_generatedRoot_79.body backend hashModel params i_0 ctx.inputs outputs ctx.witness)
    {L : MxxRuntime.RegularLayout modulus_0} (hL : backend.regularLayout modulus_0 8 = some L)
    (hexact : L.droppedModuli = 0) (hm : 1 * L.digitCount = 25)
    {G : ExactMatrix modulus_0 8 1 25} (hG : gadgetMatrixRuns backend 4096 25 G)
    {sm tp z y : ErrorPoly 8} {B0 : Nat} {k : Nat} (hk : k < 16)
    (hk₁ : sequential_generatedRoot_79.w_391_0 ctx = (k : Int))
    (hk₂ : sequential_generatedRoot_79.w_407_0 ctx = (k : Int))
    (hk₃ : sequential_generatedRoot_79.w_444_0 ctx = (k : Int))
    (hpub : Rel sm ![![sequential_generatedRoot_79.w_382_0 ctx, sequential_generatedRoot_79.w_394_0 ctx],
        ![sequential_generatedRoot_79.w_396_0 ctx, sequential_generatedRoot_79.w_398_0 ctx]]
      (fun j ↦ reducePoly modulus_0 8 (unitPair sm j) • G)
      ![sequential_generatedRoot_79.w_63_0 ctx, sequential_generatedRoot_79.w_68_0 ctx] B0)
    (hstate : Rel sm (site_sequential_generatedRoot_79_447.As ctx)
      (fun j ↦ reducePoly modulus_0 8 (z * unitPair tp j) • G) (site_sequential_generatedRoot_79_447.cs ctx) B0)
    {eB : Fin 2 → ErrorMatrix 8 1 25} {BB : Nat}
    (hrhs : ∀ j, reducePoly modulus_0 8 tp • site_sequential_generatedRoot_79_468.top ctx j +
      site_sequential_generatedRoot_79_468.bot ctx j =
        reducePoly modulus_0 8 (y * unitPair tp j) • G + reduceMatrix modulus_0 8 1 25 (eB j))
    (heB : ∀ j, CoeffBound (eB j) BB) (hz : polyNorm (Xe k * z) ≤ 1)
    (hodd : ∀ i : Nat, i < 4 → Odd (luttotal_sequential_generatedRoot_79_509.index ctx i).toNat) {Bh : Nat}
    (hhelp : ∀ i : Nat, (hi : i < 4) → ∀ pos : Fin 8,
      ((pos : Nat) : Int) = luttotal_sequential_generatedRoot_79_509.sel ctx i →
      Rel sm (luttotal_sequential_generatedRoot_79_509.P ctx i)
        (fun j ↦ reducePoly modulus_0 8 (unitPair (substitution
          (luttotal_sequential_generatedRoot_79_509.index ctx i).toNat (hodd i hi) sm) j) • G)
        ![luttotal_sequential_generatedRoot_79_509.fam0 ctx pos,
          luttotal_sequential_generatedRoot_79_509.fam1 ctx pos] Bh)
    {Δ ν : ErrorPoly 8} {C : Fin 4 → ExactPoly modulus_0 8} {eS : Fin 4 → Fin 2 → ErrorMatrix 8 1 25}
    {BS : Nat}
    (hσμ : ∀ i : Fin 4, polyNorm (substT (luttotal_sequential_generatedRoot_79_509.index ctx i).toNat
      (Xe k * z * y)) ≤ 1)
    (hswitch : ∀ (i : Fin 4) j, reducePoly modulus_0 8
        (substT (luttotal_sequential_generatedRoot_79_509.index ctx i).toNat tp) •
          luttotal_sequential_generatedRoot_79_509.bAt ctx i 0 j +
          luttotal_sequential_generatedRoot_79_509.bAt ctx i 1 j =
      (C i * reducePoly modulus_0 8 (Δ * unitPair tp j)) • G + reduceMatrix modulus_0 8 1 25 (eS i j))
    (heS : ∀ i j, CoeffBound (eS i j) BS)
    (hwalsh : ∑ i : Fin 4, reducePoly modulus_0 8
        (substT (luttotal_sequential_generatedRoot_79_509.index ctx i).toNat (Xe k * z * y)) * C i =
      reducePoly modulus_0 8 ν) :
    Rel sm (luttotal_sequential_generatedRoot_79_509.key ctx L hm)
      (fun j ↦ reducePoly modulus_0 8 (Δ * ν * unitPair tp j) • G)
      (luttotal_sequential_generatedRoot_79_509.row ctx L hm)
      (4 * ((25 + 25) * 8 * Bh * (L.base / 2) + (25 + 25) * 8 *
          ((25 + 25) * 8 * ((25 + 25) * 8 * B0 * (L.base / 2) + 1 * B0) * (L.base / 2) + 8 * 1 * BB) *
            (L.base / 2)) + 4 * (8 * 1 * BS)) := by
  -- The evaluator bit.
  have ha : Rel sm (site_sequential_generatedRoot_79_447.Aa ctx)
      (fun j ↦ reducePoly modulus_0 8 (Xe k * unitPair sm j) • G)
      (site_sequential_generatedRoot_79_447.ca ctx) B0 := by
    have h := rel_xbit hpub hk
    have ek : (fun a j ↦ multiplyMonomial (![![sequential_generatedRoot_79.w_382_0 ctx,
        sequential_generatedRoot_79.w_394_0 ctx], ![sequential_generatedRoot_79.w_396_0 ctx,
        sequential_generatedRoot_79.w_398_0 ctx]] a j) (k : Int)) =
        site_sequential_generatedRoot_79_447.Aa ctx := by
      funext a j
      fin_cases a <;> fin_cases j <;>
        simp [site_sequential_generatedRoot_79_447.Aa, sequential_generatedRoot_79.w_392_0,
          sequential_generatedRoot_79.w_395_0, sequential_generatedRoot_79.w_397_0,
          sequential_generatedRoot_79.w_399_0, hk₁]
    have er : (fun j ↦ multiplyMonomial (![sequential_generatedRoot_79.w_63_0 ctx,
        sequential_generatedRoot_79.w_68_0 ctx] j) (k : Int)) =
        site_sequential_generatedRoot_79_447.ca ctx := by
      funext j
      fin_cases j <;>
        simp [site_sequential_generatedRoot_79_447.ca, sequential_generatedRoot_79.w_408_0,
          sequential_generatedRoot_79.w_409_0, hk₂]
    rw [ek, er] at h
    exact h
  have hpay : site_sequential_generatedRoot_79_447.payload ctx =
      fun _ _ ↦ reducePoly modulus_0 8 (Xe k) := by
    funext r c
    simp [site_sequential_generatedRoot_79_447.payload, sequential_generatedRoot_79.w_445_0,
      sequential_generatedRoot_79.w_436_0, hk₃,
      RefreshTopProof.Gen.multiplyMonomial_eq_gen _ (show k < 2 * 8 by omega), reducePoly_Xe]
    rw [Subsingleton.elim r c, Matrix.one_apply_eq, mul_one]
  have h2 := site_sequential_generatedRoot_79_447 ctx hbody hL hexact hm hG
    (smulGain_root_pow (by norm_num) k) ha hstate hpay
  -- The private product with the RHS ciphertext of `y`.
  have h2' : Rel sm (site_sequential_generatedRoot_79_468.A ctx)
      (fun j ↦ reducePoly modulus_0 8 ((Xe k * z) * unitPair tp j) • G)
      (site_sequential_generatedRoot_79_468.x ctx) ((25 + 25) * 8 * B0 * (L.base / 2) + 1 * B0) := by
    refine Rel.target_eq h2 (funext fun j ↦ ?_)
    simp only [map_mul, smul_smul, mul_assoc]
  have h3 := site_sequential_generatedRoot_79_468 ctx hbody hL hexact hm hG h2' hrhs heB hz
  have h3' : Rel sm (luttotal_sequential_generatedRoot_79_509.A ctx)
      (fun j ↦ reducePoly modulus_0 8 ((Xe k * z * y) * unitPair tp j) • G)
      (luttotal_sequential_generatedRoot_79_509.x ctx)
      ((25 + 25) * 8 * ((25 + 25) * 8 * B0 * (L.base / 2) + 1 * B0) * (L.base / 2) + 8 * 1 * BB) := by
    refine Rel.target_eq h3 (funext fun j ↦ ?_)
    simp only [map_mul, smul_smul, mul_assoc]
  have h4 := luttotal_sequential_generatedRoot_79_509 ctx hbody hL hexact hm hG hodd h3' hhelp
  exact lut_finish_branches (W := 4) (by norm_num) (luttotal_sequential_generatedRoot_79_509.index ctx) hσμ
    (luttotal_sequential_generatedRoot_79_509.bAt ctx) h4 hswitch heS hwalsh

/-- **`step_fn`'s `ONEPUB` and `STATE` hypotheses from the step input** (`last_fn_inputs` for the
step body). The step body reads the root keys from its key inputs `w_381` and `w_393`, the step
input's key. -/
theorem step_fn_inputs {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 : Nat} (ctx : sequential_generatedRoot_79.Ctx backend hashModel params i_0)
    {outputs : sequential_generatedRoot_79.OutputType}
    (hbody : sequential_generatedRoot_79.body backend hashModel params i_0 ctx.inputs outputs ctx.witness)
    {G : ExactMatrix modulus_0 8 1 25} {sm tp : ErrorPoly 8} {z B : Nat}
    {labelPayload : Fin 1 → ErrorPoly 8} {anchor : Fin 2 → ExactMatrix modulus_0 8 1 54}
    (S : refreshInput ctx G sm tp z B labelPayload anchor)
    (h381 : sequential_generatedRoot_79.w_381_0 ctx = sequential_generatedRoot_79.w_345_0 ctx)
    (h393 : sequential_generatedRoot_79.w_393_0 ctx = sequential_generatedRoot_79.w_345_0 ctx) :
    Rel sm ![![sequential_generatedRoot_79.w_382_0 ctx, sequential_generatedRoot_79.w_394_0 ctx],
        ![sequential_generatedRoot_79.w_396_0 ctx, sequential_generatedRoot_79.w_398_0 ctx]]
      (fun j ↦ reducePoly modulus_0 8 (unitPair sm j) • G)
      ![sequential_generatedRoot_79.w_63_0 ctx, sequential_generatedRoot_79.w_68_0 ctx] B ∧
    Rel sm (site_sequential_generatedRoot_79_447.As ctx)
      (fun j ↦ reducePoly modulus_0 8 (Xe (2 * z) * unitPair tp j) • G)
      (site_sequential_generatedRoot_79_447.cs ctx) B := by
  have F := sequential_generatedRoot_79.facts ctx hbody
  have F1 := F.c1
  have F18 := F.c18
  have F20 := F.c20
  constructor
  · have hk : ![![sequential_generatedRoot_79.w_382_0 ctx, sequential_generatedRoot_79.w_394_0 ctx],
        ![sequential_generatedRoot_79.w_396_0 ctx, sequential_generatedRoot_79.w_398_0 ctx]] =
        rootKey hashModel (sequential_generatedRoot_79.w_345_0 ctx) tagLabel [.bytes wMember, .integer 1]
          (Int.ofNat i_0) := by
      rw [LHProof.hashSample_eq F18.h382_0, LHProof.hashSample_eq F18.h394_0,
        LHProof.hashSample_eq F18.h396_0, LHProof.hashSample_eq F18.h398_0, h381]
      rfl
    have hr : ![sequential_generatedRoot_79.w_63_0 ctx, sequential_generatedRoot_79.w_68_0 ctx] =
        ![sequential_generatedRoot_79.w_62_0 ctx 0, sequential_generatedRoot_79.w_67_0 ctx 0] := by
      rw [familyGetStatic_eq (k := 0) (by norm_num) F1.h63_0,
        familyGetStatic_eq (k := 0) (by norm_num) F1.h68_0]
      rfl
    rw [hk, hr]
    exact S.pub
  · have hk : site_sequential_generatedRoot_79_447.As ctx =
        rootKey hashModel (sequential_generatedRoot_79.w_345_0 ctx) tagState [] (Int.ofNat i_0) := by
      simp only [site_sequential_generatedRoot_79_447.As]
      rw [h393]
      rfl
    have hr : site_sequential_generatedRoot_79_447.cs ctx =
        ![sequential_generatedRoot_79.w_434_0 ctx 0, sequential_generatedRoot_79.w_449_0 ctx 0] := by
      simp only [site_sequential_generatedRoot_79_447.cs]
      rw [familyGetStatic_eq (k := 0) (by norm_num) F20.h435_0,
        familyGetStatic_eq (k := 0) (by norm_num) F20.h450_0]
      rfl
    rw [hk, hr]
    exact S.state

/-- **The step's transition from its step input** (like `last_final` up to the transition LUT): the
step input `S_0`, the RHS `y` relation, the transition LUT's switching ciphertexts and Walsh
identity with `Δ ν = X^(2 value)` give the LUT's row as an encoding of `X^(2 value) (t, 1) G`. -/
theorem step_trans {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 : Nat} (ctx : sequential_generatedRoot_79.Ctx backend hashModel params i_0)
    {outputs : sequential_generatedRoot_79.OutputType}
    (hbody : sequential_generatedRoot_79.body backend hashModel params i_0 ctx.inputs outputs ctx.witness)
    {L : MxxRuntime.RegularLayout modulus_0} (hL : backend.regularLayout modulus_0 8 = some L)
    (hexact : L.droppedModuli = 0) (hm : 1 * L.digitCount = 25)
    {G : ExactMatrix modulus_0 8 1 25} (hG : gadgetMatrixRuns backend 4096 25 G)
    {sm tp : ErrorPoly 8} {z B : Nat} {labelPayload : Fin 1 → ErrorPoly 8}
    {anchor : Fin 2 → ExactMatrix modulus_0 8 1 54}
    (S : refreshInput ctx G sm tp z B labelPayload anchor)
    (h381 : sequential_generatedRoot_79.w_381_0 ctx = sequential_generatedRoot_79.w_345_0 ctx)
    (h393 : sequential_generatedRoot_79.w_393_0 ctx = sequential_generatedRoot_79.w_345_0 ctx)
    (h27 : sequential_generatedRoot_79.w_27_0 ctx = sequential_generatedRoot_79.w_345_0 ctx)
    (value : Nat)
    -- The RHS of `y`.
    {y : ErrorPoly 8} {eB : Fin 2 → ErrorMatrix 8 1 25} {BB : Nat} (heB : ∀ j, CoeffBound (eB j) BB)
    (hrhs : ∀ j, reducePoly modulus_0 8 tp • site_sequential_generatedRoot_79_468.top ctx j +
        site_sequential_generatedRoot_79_468.bot ctx j =
          reducePoly modulus_0 8 (y * unitPair tp j) • G + reduceMatrix modulus_0 8 1 25 (eB j))
    -- The transition LUT.
    {Δ ν : ErrorPoly 8} {C : Fin 4 → ExactPoly modulus_0 8} {eS : Fin 4 → Fin 2 → ErrorMatrix 8 1 25}
    {BS : Nat}
    (hswitch : ∀ (i : Fin 4) j, reducePoly modulus_0 8
        (substT (luttotal_sequential_generatedRoot_79_509.index ctx i).toNat tp) •
          luttotal_sequential_generatedRoot_79_509.bAt ctx i 0 j +
          luttotal_sequential_generatedRoot_79_509.bAt ctx i 1 j =
        (C i * reducePoly modulus_0 8 (Δ * unitPair tp j)) • G +
          reduceMatrix modulus_0 8 1 25 (eS i j))
    (heS : ∀ i j, CoeffBound (eS i j) BS)
    (hσμ : ∀ bit : Nat, bit < 2 → ∀ i : Fin 4, polyNorm
      (substT (luttotal_sequential_generatedRoot_79_509.index ctx i).toNat
        (Xe (2 * bit) * Xe (2 * z) * y)) ≤ 1)
    (hwalsh : ∀ bit : Nat, sequential_generatedRoot_79.w_384_0 ctx = bit → ∑ i : Fin 4,
        reducePoly modulus_0 8 (substT (luttotal_sequential_generatedRoot_79_509.index ctx i).toNat
          (Xe (2 * bit) * Xe (2 * z) * y)) * C i = reducePoly modulus_0 8 ν)
    (hY : Δ * ν = Xe (2 * value)) :
    Rel sm (luttotal_sequential_generatedRoot_79_509.key ctx L hm)
      (fun j ↦ reducePoly modulus_0 8 (Xe (2 * value) * unitPair tp j) • G)
      (luttotal_sequential_generatedRoot_79_509.row ctx L hm)
      (4 * ((25 + 25) * 8 * B * (L.base / 2) + (25 + 25) * 8 *
          ((25 + 25) * 8 * ((25 + 25) * 8 * B * (L.base / 2) + 1 * B) * (L.base / 2) + 8 * 1 * BB) *
            (L.base / 2)) + 4 * (8 * 1 * BS)) := by
  obtain ⟨hpub, hstate⟩ := step_fn_inputs ctx hbody S h381 h393
  obtain ⟨hk₁, hk₂, hk₃⟩ := step_xbit ctx hbody
  -- The helpers of the transition LUT.
  have hidx : ∀ i, i < 4 → luttotal_sequential_generatedRoot_79_509.index ctx i =
      2 * luttotal_sequential_generatedRoot_79_509.sel ctx i + 1 := by
    intro i hi
    interval_cases i <;> rfl
  have hodd : ∀ i, i < 4 → Odd (luttotal_sequential_generatedRoot_79_509.index ctx i).toNat := by
    intro i hi
    simp only [luttotal_sequential_generatedRoot_79_509.index]
    interval_cases i <;> decide
  have hhelp := S.helper_at (luttotal_sequential_generatedRoot_79_509.index ctx)
    (luttotal_sequential_generatedRoot_79_509.sel ctx) hidx hodd
  have hhelp' : ∀ i : Nat, (hi : i < 4) → ∀ pos : Fin 8,
      ((pos : Nat) : Int) = luttotal_sequential_generatedRoot_79_509.sel ctx i →
      Rel sm (luttotal_sequential_generatedRoot_79_509.P ctx i)
        (fun j ↦ reducePoly modulus_0 8 (unitPair (substitution
          (luttotal_sequential_generatedRoot_79_509.index ctx i).toNat (hodd i hi) sm) j) • G)
        ![luttotal_sequential_generatedRoot_79_509.fam0 ctx pos,
          luttotal_sequential_generatedRoot_79_509.fam1 ctx pos] B := by
    intro i hi pos hpos
    have h := hhelp i hi pos hpos
    show Rel sm (rootKey hashModel (sequential_generatedRoot_79.w_27_0 ctx) tagHelper
      [.integer (luttotal_sequential_generatedRoot_79_509.index ctx i)] (Int.ofNat i_0)) _ _ B
    rw [h27]
    exact h
  -- The evaluator bit.
  obtain ⟨bit, hbit, hbit2⟩ : ∃ bit : Nat, sequential_generatedRoot_79.w_384_0 ctx = bit ∧ bit < 2 := by
    by_cases h : sequential_generatedRoot_79.w_383_0 ctx
    · exact ⟨1, by simp [sequential_generatedRoot_79.w_384_0, h], by norm_num⟩
    · exact ⟨0, by simp [sequential_generatedRoot_79.w_384_0, h], by norm_num⟩
  have hk : 2 * bit < 16 := by omega
  have ek : ∀ w : Int, w = 2 * sequential_generatedRoot_79.w_384_0 ctx → w = ((2 * bit : Nat) : Int) := by
    intro w hw
    rw [hw, hbit]
    push_cast
    ring
  have hz : polyNorm (Xe (n := 8) (2 * bit) * Xe (2 * z)) ≤ 1 := by
    rw [Xe, Xe, ← pow_add]
    exact polyNorm_Xe (by norm_num) _
  have h := step_fn ctx hbody hL hexact hm hG hk (ek _ hk₁) (ek _ hk₂) (ek _ hk₃)
    hpub hstate hrhs heB hz hodd hhelp' (hσμ bit hbit2) hswitch heS (hwalsh bit hbit)
  rw [hY] at h
  exact h

end Stage_evaluate
