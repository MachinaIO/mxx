import LHObfLast

/-!
# The switching ciphertexts of the refreshing step's transition LUT

The refreshing loop (`parallel_generatedRoot_100`, one lane per refreshing instance `x`) samples
the transition LUT's branches like the last step (`switch_branch`): its branch scope
`parallel_parallel_generatedRoot_100_7` differs only in the hash domain `(x / 2, x mod 2)`, and its
coefficient loop `scope_1189` is `scope_1186`. The table is `input_5[4 (x / 2) + j]`. The
obfuscation publishes branch `i` of instance `x` as member `4 x + i` of four packed families.
-/

set_option maxHeartbeats 4000000
set_option autoImplicit false

namespace Stage_obfuscate

open Mxx.Primitives MxxRuntime MxxExponentLut LHProof

/-- The refreshing step's coefficient loop is the last step's. -/
theorem scope_1189_eq : scope_1189 = scope_1186 := by
  funext backend hashModel params i_0 i_1 i_2 inputs outputs
  rfl

/-- **One switching ciphertext branch of the refreshing step's transition LUT** (`switch_branch`
for `parallel_parallel_generatedRoot_100_7`). -/
theorem switch_branch_ref {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 : Nat}
    {inputs : ByteArray × ExactMatrix modulus_0 8 1 1 × (Fin 4 → Int) × Unit}
    {outputs : ExactMatrix modulus_0 8 1 25 × ExactMatrix modulus_0 8 1 25 ×
      ExactMatrix modulus_0 8 1 25 × ExactMatrix modulus_0 8 1 25 × Unit}
    (h : parallel_parallel_generatedRoot_100_7 backend hashModel params i_0 i_1 inputs outputs) :
    ∃ (σt C : ExactPoly modulus_0 8) (G : ExactMatrix modulus_0 8 1 25),
      ringAutomorphismRuns (MxxIR.selectInt (Int.ofNat i_1) [1, 3, 5, 15]) inputs.2.1
        (fun _ _ ↦ σt) ∧ gadgetMatrixRuns backend 4096 25 G ∧
      (∀ j : Fin 2, σt • ![outputs.1, outputs.2.1] j + ![outputs.2.2.1, outputs.2.2.2.1] j =
        (C * unitPair (inputs.2.1 0 0) j) • G) ∧
      ∃ w9 : ExactMatrix modulus_0 8 1 1, MxxIR.IterRuns (fun (i : Nat) (current next : ExactMatrix modulus_0 8 1 1) ↦
        scope_1186 backend hashModel params i_0 i_1 i (current, (inputs.2.2.1, ())) next) (Int.toNat 4) 0 w9 ∧
        C = (1356938545745524308187737599098762797340022013559604731140326430414605958745 :
          ExactPoly modulus_0 8) * w9 0 0 := by
  obtain ⟨w, hb⟩ := h
  obtain ⟨-, -, -, -, -, -, -, -, -, -, -, -, haut, -, hloop, hG, hreb, hout⟩ := hb
  rw [scope_1189_eq] at hloop
  have hG' : w.w_13_0 = w.w_12_0 := by
    rw [centeredRebaseRuns_reduce hreb]
    funext r c
    exact reducePoly_centeredIntLift (by norm_num [modulus_0]) (by norm_num) _
  refine ⟨w.w_4_0 0 0, (1356938545745524308187737599098762797340022013559604731140326430414605958745 :
    ExactPoly modulus_0 8) * w.w_9_0 0 0, w.w_12_0, ?_, hG, fun j ↦ ?_, w.w_9_0, hloop, rfl⟩
  · have e : (fun _ _ ↦ w.w_4_0 0 0 : ExactMatrix modulus_0 8 1 1) = w.w_4_0 := by
      funext r c
      rw [Subsingleton.elim r 0, Subsingleton.elim c 0]
    rw [e]
    exact haut
  · rw [hout, hG']
    fin_cases j
    · funext r c
      show w.w_4_0 0 0 * w.w_1_0 r c + ((matrixMulScalarLeft (matrixNeg w.w_4_0) w.w_1_0 +
          matrixMulScalarLeft (matrixMulScalarLeft (matrixScale
            1356938545745524308187737599098762797340022013559604731140326430414605958745 w.w_9_0)
            inputs.2.1) w.w_12_0) r c + 0) = _
      simp only [matrixMulScalarLeft, matrixNeg, matrixScale, unitPair, Matrix.add_apply,
        Matrix.smul_apply, Matrix.neg_apply, smul_eq_mul, Fin.zero_eta, Matrix.cons_val_zero]
      ring
    · funext r c
      show w.w_4_0 0 0 * w.w_2_0 r c + ((matrixMulScalarLeft (matrixNeg w.w_4_0) w.w_2_0 +
          matrixMulScalarLeft (matrixScale
            1356938545745524308187737599098762797340022013559604731140326430414605958745 w.w_9_0)
            w.w_12_0) r c + 0) = _
      simp only [matrixMulScalarLeft, matrixNeg, matrixScale, unitPair, Matrix.add_apply,
        Matrix.smul_apply, Matrix.neg_apply, smul_eq_mul, Fin.mk_one, Matrix.cons_val_one,
        Matrix.cons_val_fin_one]
      ring

/-- **The published switching ciphertexts of the refreshing step's transition LUT** (`r7`): branch
`i` of instance `x` is member `4 x + i` of the packed families `w_102`, `w_104`, `w_106`, `w_108`,
with the table `input_5[4 (x / 2) + j]` (the obfuscation's `w_52`). -/
theorem refresh_switching_r7 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} (ctx : generatedRoot.Ctx backend hashModel params)
    {outputs : (generatedRoot.OutputType)}
    (hbody : generatedRoot.body backend hashModel params ctx.inputs outputs ctx.witness)
    (x : Fin 2) : ∃ tab : Fin 4 → Int,
    (∀ j : Fin 4, tab j = generatedRoot.w_52_0 ctx ⟨4 * (x / 2) + j, by omega⟩) ∧ ∀ i : Fin 4,
    ∃ (σt C : ExactPoly modulus_0 8) (G : ExactMatrix modulus_0 8 1 25),
      ringAutomorphismRuns (MxxIR.selectInt (Int.ofNat i) [1, 3, 5, 15]) (generatedRoot.w_38_0 ctx)
        (fun _ _ ↦ σt) ∧ gadgetMatrixRuns backend 4096 25 G ∧
      (∀ j : Fin 2, σt • ![generatedRoot.w_102_0 ctx ⟨4 * x + i, by omega⟩,
          generatedRoot.w_104_0 ctx ⟨4 * x + i, by omega⟩] j +
        ![generatedRoot.w_106_0 ctx ⟨4 * x + i, by omega⟩,
          generatedRoot.w_108_0 ctx ⟨4 * x + i, by omega⟩] j =
        (C * unitPair (generatedRoot.w_38_0 ctx 0 0) j) • G) ∧
      ∃ w9 : ExactMatrix modulus_0 8 1 1,
        MxxIR.IterRuns (fun (k : Nat) (current next : ExactMatrix modulus_0 8 1 1) ↦
          scope_1186 backend hashModel params x i k (current, (tab, ())) next) (Int.toNat 4) 0 w9 ∧
        C = (1356938545745524308187737599098762797340022013559604731140326430414605958745 :
          ExactPoly modulus_0 8) * w9 0 0 := by
  have F2 := (generatedRoot.facts ctx hbody).c2
  obtain ⟨w, hb⟩ := F2.h100_48 x
  set c : parallel_generatedRoot_100.Ctx backend hashModel params x := ⟨_, w⟩ with hc
  have F0 := (parallel_generatedRoot_100.facts c hb).c0
  have hout := (parallel_generatedRoot_100.facts c hb).c9.hout
  simp only [parallel_generatedRoot_100.outs, Prod.mk.injEq] at hout
  refine ⟨parallel_generatedRoot_100.w_6_0 c, fun j ↦ ?_, fun i ↦ ?_⟩
  · obtain ⟨w6, -, -, hget, hout6⟩ := F0.h6_0 j
    obtain ⟨p, hp, rfl⟩ := hget
    rw [hout6]
    show generatedRoot.w_52_0 ctx p = _
    congr 1
    apply Fin.ext
    have h5 : parallel_generatedRoot_100.w_5_0 c = ((x : Nat) : Int) / 2 := rfl
    simp only [h5, Int.ofNat_eq_natCast] at hp
    show (p : Nat) = 4 * ((x : Nat) / 2) + (j : Nat)
    omega
  have hbr := switch_branch_ref (F0.h7_3 i)
  obtain ⟨σt, C, G, haut, hG, hrel, w9, hloop, hC⟩ := hbr
  refine ⟨σt, C, G, haut, hG, fun j ↦ ?_, w9, hloop, hC⟩
  have hpack : ∀ {f : Fin 2 → Fin 4 → ExactMatrix modulus_0 8 1 25} {four : Int}
      {o : ExactMatrix modulus_0 8 1 25} {P : Nat → (Fin 2 → Fin 4 → ExactMatrix modulus_0 8 1 25) × Int × Unit →
        ExactMatrix modulus_0 8 1 25 → Prop},
      (∀ n a o, P n a o → ∃ (w4 : Fin 4 → ExactMatrix modulus_0 8 1 25) (w6 : ExactMatrix modulus_0 8 1 25),
        familyGetDynamic a.1 ((n : Int) / a.2.1) w4 ∧ familyGetDynamic w4 ((n : Int) % a.2.1) w6 ∧ o = w6) →
      four = 4 → P (4 * x + i) (f, (four, ())) o → o = f x i := by
    intro f four o P hP hfour h
    obtain ⟨w4, w6, h1, h2, rfl⟩ := hP _ _ _ h
    subst hfour
    exact pack_eq h1 h2
  have unpack : ∀ n a o, (∃ (w4 : Fin 4 → ExactMatrix modulus_0 8 1 25) (w6 : ExactMatrix modulus_0 8 1 25),
      (a.2.1 ≠ 0 ∧ 0 ≤ (n : Int) / a.2.1 ∧ (n : Int) / a.2.1 < 2 ∧ familyGetDynamic a.1 ((n : Int) / a.2.1) w4 ∧
        a.2.1 ≠ 0 ∧ 0 ≤ (n : Int) % a.2.1 ∧ (n : Int) % a.2.1 < 4 ∧
        familyGetDynamic w4 ((n : Int) % a.2.1) w6 ∧ o = w6)) →
      ∃ (w4 : Fin 4 → ExactMatrix modulus_0 8 1 25) (w6 : ExactMatrix modulus_0 8 1 25),
        familyGetDynamic (a : (Fin 2 → Fin 4 → ExactMatrix modulus_0 8 1 25) × Int × Unit).1
          ((n : Int) / a.2.1) w4 ∧ familyGetDynamic w4 ((n : Int) % a.2.1) w6 ∧ o = w6 := by
    intro n a o h
    obtain ⟨w4, w6, -, -, -, h1, -, -, -, h2, h3⟩ := h
    exact ⟨w4, w6, h1, h2, h3⟩
  rw [hpack (fun n a o h ↦ unpack n a o h) rfl (F2.h102_0 ⟨4 * x + i, by omega⟩),
    hpack (fun n a o h ↦ unpack n a o h) rfl (F2.h104_0 ⟨4 * x + i, by omega⟩),
    hpack (fun n a o h ↦ unpack n a o h) rfl (F2.h106_0 ⟨4 * x + i, by omega⟩),
    hpack (fun n a o h ↦ unpack n a o h) rfl (F2.h108_0 ⟨4 * x + i, by omega⟩),
    hout.1, hout.2.1, hout.2.2.1, hout.2.2.2.1]
  exact hrel j

end Stage_obfuscate
