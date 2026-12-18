import Stage_obfuscate_Facts
import LHStepInput
import GenLut

/-!
# The obfuscation's artifacts of the last step

`lut_switching_ciphertext` (`crates/exponent-lut/src/rns_bgg/public_key/sampling.rs`) samples the
top row of branch `σ` from the hash key and sets the bottom row to
`-σ(t) top + C_σ (t, 1) G` (the worst-case toy's fresh error is the zero constant). The exported
branch scope (`Stage_obfuscate.parallel_parallel_generatedRoot_58_5`) computes exactly that.
-/

set_option maxHeartbeats 4000000
set_option autoImplicit false

namespace Stage_obfuscate

open Mxx.Primitives MxxRuntime MxxExponentLut LHProof

/-- **One switching ciphertext branch of the transition LUT** (`σ(t) b₀ + b₁ = C (t, 1) G`, with
`C` the branch coefficient `4⁻¹ c` of the exported coefficient loop). -/
theorem switch_branch {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 : Nat}
    {inputs : ByteArray × ExactMatrix modulus_0 8 1 1 × (Fin 4 → Int) × Unit}
    {outputs : ExactMatrix modulus_0 8 1 25 × ExactMatrix modulus_0 8 1 25 ×
      ExactMatrix modulus_0 8 1 25 × ExactMatrix modulus_0 8 1 25 × Unit}
    (h : parallel_parallel_generatedRoot_58_5 backend hashModel params i_0 i_1 inputs outputs) :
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
  obtain ⟨-, -, -, -, -, -, -, -, haut, -, hloop, hG, hreb, hout⟩ := hb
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

/-- One iteration of the coefficient loop of the transition LUT (`scope_1186`): term `j` adds
`X^(2 T_j) σ(X^(2 (16 - j)))`. -/
theorem coef_step {backend : MxxRuntime.BackendContext} {params : Params} {hashModel : MxxRuntime.HashModel}
    {i_0 i_1 j : Nat} {tab : Fin 4 → Int} {cur next : ExactMatrix modulus_0 8 1 1}
    (h : scope_1186 backend hashModel params i_0 i_1 j (cur, (tab, ())) next) :
    ∃ (hj : j < 4) (σm : ExactMatrix modulus_0 8 1 1),
      ringAutomorphismRuns (MxxIR.selectInt (Int.ofNat i_1) [1, 3, 5, 15])
        (multiplyMonomial (1 : ExactMatrix modulus_0 8 1 1) ((16 - (j : Int)) * 2)) σm ∧
      next = cur + matrixMulScalarLeft
        (multiplyMonomial (1 : ExactMatrix modulus_0 8 1 1) (tab ⟨j, hj⟩ * 2)) σm := by
  obtain ⟨t, σm, hc⟩ := h
  obtain ⟨-, hlt, hget, -, -, haut, rfl⟩ := hc
  have hj : j < 4 := by simp at hlt; omega
  refine ⟨hj, σm, ?_, ?_⟩
  · simpa using haut
  · obtain ⟨p, hp, rfl⟩ := hget
    have e : p = ⟨j, hj⟩ := Fin.ext (by simp at hp; omega)
    subst e
    rfl

/-- `X^16 = 1` in the toy ring. -/
theorem X_pow_sixteen : (X modulus_0 : ExactPoly modulus_0 8) ^ 16 = 1 := by
  have h : (X modulus_0 : ExactPoly modulus_0 8) ^ 8 = -1 := Negacyclic.root_pow_n
  calc (X modulus_0 : ExactPoly modulus_0 8) ^ 16 = (X modulus_0 ^ 8) ^ 2 := by rw [← pow_mul]
    _ = 1 := by rw [h]; ring

/-- Powers of `X` only depend on the exponent modulo `16`. -/
theorem X_pow_mod (a : Nat) : (X modulus_0 : ExactPoly modulus_0 8) ^ a =
    (X modulus_0 : ExactPoly modulus_0 8) ^ (a % 16) := by
  conv_lhs => rw [← Nat.div_add_mod a 16, pow_add, pow_mul, X_pow_sixteen, one_pow, one_mul]

/-- The coefficient sum of the transition LUT's branch `k`: the loop adds
`X^(2 T_j) σ_k(X^(2 (16 - j)))`, which is `X^(2 T_j) (X^2)^(k (8 - j))`. -/
theorem coef_value {backend : MxxRuntime.BackendContext} {params : Params}
    {hashModel : MxxRuntime.HashModel} {i_0 i_1 : Nat} (hi : i_1 < 4) {tab : Fin 4 → Int}
    (htab : ∀ j, 0 ≤ tab j ∧ tab j < 8) {w9 : ExactMatrix modulus_0 8 1 1}
    (hloop : MxxIR.IterRuns (fun (i : Nat) (current next : ExactMatrix modulus_0 8 1 1) ↦
      scope_1186 backend hashModel params i_0 i_1 i (current, (tab, ())) next) (Int.toNat 4) 0 w9) :
    w9 0 0 = ∑ j : Fin 4, X modulus_0 ^ (2 * (tab j).toNat) *
      (X modulus_0 ^ 2) ^ ((MxxIR.selectInt (Int.ofNat i_1) [1, 3, 5, 15]).toNat * (2 * 4 - j)) := by
  set k := (MxxIR.selectInt (Int.ofNat i_1) [1, 3, 5, 15]).toNat with hk
  let f : Nat → ExactMatrix modulus_0 8 1 1 := fun j ↦
    if hj : j < 4 then matrixMulScalarLeft
      (multiplyMonomial (1 : ExactMatrix modulus_0 8 1 1) (tab ⟨j, hj⟩ * 2))
      (ringAutomorphism k (multiplyMonomial (1 : ExactMatrix modulus_0 8 1 1) ((16 - (j : Int)) * 2)))
    else 0
  have hsum := RefreshTopProof.Gen.iter_sum_gen f (fun j cur next h ↦ by
    obtain ⟨hj, σm, haut, hnext⟩ := coef_step h
    obtain ⟨-, -, -, hσ⟩ := haut
    rw [hnext, hσ]
    simp only [f, dif_pos hj, hk]) hloop
  rw [hsum]
  rw [show Int.toNat 4 = 4 from rfl, zero_add, Finset.sum_range, Matrix.sum_apply]
  apply Finset.sum_congr rfl
  intro j _
  simp only [f, dif_pos j.isLt]
  have hodd : Odd k := by
    rw [hk]
    interval_cases i_1 <;> decide
  rw [matrixMulScalarLeft, ringAutomorphism_eq (by norm_num [modulus_0]) (by norm_num) k hodd]
  simp only [multiplyMonomial, Matrix.one_apply_eq, one_mul, map_pow, substitution_root]
  rw [← pow_mul, ← pow_mul]
  show (X modulus_0 : ExactPoly modulus_0 8) ^ ((tab ⟨j, j.isLt⟩ * 2 % (2 * ((8 : Nat) : Int)))).toNat *
      (X modulus_0 : ExactPoly modulus_0 8) ^ (k * (((16 - ((j : Nat) : Int)) * 2 % (2 * ((8 : Nat) : Int)))).toNat) = _
  rw [X_pow_mod (k * _), X_pow_mod (2 * (k * (2 * 4 - (j : Nat))))]
  obtain ⟨h0, h1⟩ := htab j
  have e1 : ((tab ⟨j, j.isLt⟩ * 2 % (2 * ((8 : Nat) : Int)))).toNat = 2 * (tab j).toNat := by
    have : (⟨j, j.isLt⟩ : Fin 4) = j := rfl
    rw [this]
    omega
  rw [e1]
  congr 2
  fin_cases j <;> simp <;> omega

/-- The inverse of the table width `4` modulo the evaluation modulus. -/
theorem inverse_four : ((1356938545745524308187737599098762797340022013559604731140326430414605958745 : Nat) :
    ExactPoly modulus_0 8) * ((2 ^ 2 : Nat) : ExactPoly modulus_0 8) = 1 := by
  have h : (1356938545745524308187737599098762797340022013559604731140326430414605958745 : Nat) *
      2 ^ 2 = 1 + 3 * modulus_0 := by norm_num [modulus_0]
  rw [← Nat.cast_mul, h, Nat.cast_add, Nat.cast_mul]
  have hq : ((modulus_0 : Nat) : ExactPoly modulus_0 8) = 0 := by
    rw [← map_natCast (algebraMap (ZMod modulus_0) (ExactPoly modulus_0 8)), ZMod.natCast_self,
      map_zero]
  rw [hq]
  simp

/-- **The transition LUT's Walsh identity** at the obfuscation's coefficients: for the input
`X^(2 e)` the branches sum to `(-1)^(e / 4) X^(2 T(e mod 4))`. -/
theorem walsh_last {backend : MxxRuntime.BackendContext} {params : Params}
    {hashModel : MxxRuntime.HashModel} {i_0 : Nat} {tab : Fin 4 → Int}
    (htab : ∀ j, 0 ≤ tab j ∧ tab j < 8) {C : Fin 4 → ExactPoly modulus_0 8}
    {w9 : Fin 4 → ExactMatrix modulus_0 8 1 1}
    (hloop : ∀ i : Fin 4, MxxIR.IterRuns (fun (k : Nat) (current next : ExactMatrix modulus_0 8 1 1) ↦
      scope_1186 backend hashModel params i_0 i k (current, (tab, ())) next) (Int.toNat 4) 0 (w9 i))
    (hC : ∀ i, C i = (1356938545745524308187737599098762797340022013559604731140326430414605958745 :
      ExactPoly modulus_0 8) * w9 i 0 0)
    (hodd : ∀ i : Fin 4, Odd (MxxIR.selectInt (Int.ofNat i) [1, 3, 5, 15]).toNat) (e : Nat) :
    ∑ i : Fin 4, reducePoly modulus_0 8 (substitution (MxxIR.selectInt (Int.ofNat i) [1, 3, 5, 15]).toNat
        (hodd i) (Xe (n := 8) (2 * e))) * C i =
      reducePoly modulus_0 8 ((((-1 : Int) ^ (e / 2 ^ 2) : Int) : ErrorPoly 8) *
        Xe (n := 8) (2 * (tab ⟨e % 2 ^ 2, Nat.mod_lt _ (by positivity)⟩).toNat)) := by
  have h := RefreshTopProof.Gen.lut_gen_value (q := modulus_0) (s := 2) (log := 2) (by norm_num)
    (by norm_num) (fun k ↦ Xe (n := 8) (2 * (tab k).toNat)) inverse_four
    (fun i ↦ (MxxIR.selectInt (Int.ofNat i) [1, 3, 5, 15]).toNat) hodd (Equiv.refl _)
    (by intro i; fin_cases i <;> decide) e
  rw [← h]
  apply Finset.sum_congr rfl
  intro i _
  congr 1
  rw [hC i, coef_value i.isLt htab (hloop i), lutFourierCoefficient, Nat.cast_ofNat]
  congr 1
  apply Finset.sum_congr rfl
  intro j _
  rw [reducePoly_Xe]
  ring

/-- **One RHS ciphertext of the last step** (`parallel_parallel_generatedRoot_58_11`): the top row
sampled from the hash key, the bottom row `m (t, 1) G - t top`, so `t top + bot = m (t, 1) G`. -/
theorem rhs_member {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 : Nat}
    {inputs : ByteArray × ExactMatrix modulus_0 8 1 1 × ExactMatrix modulus_0 8 1 1 × Unit}
    {outputs : ExactMatrix modulus_0 8 1 25 × ExactMatrix modulus_0 8 1 25 ×
      ExactMatrix modulus_0 8 1 25 × ExactMatrix modulus_0 8 1 25 × Unit}
    (h : parallel_parallel_generatedRoot_58_11 backend hashModel params i_0 i_1 inputs outputs) :
    ∃ G : ExactMatrix modulus_0 8 1 25, gadgetMatrixRuns backend 4096 25 G ∧
      ∀ j : Fin 2, inputs.2.1 0 0 • ![outputs.1, outputs.2.1] j + ![outputs.2.2.1, outputs.2.2.2.1] j =
        (inputs.2.2.1 0 0 * unitPair (inputs.2.1 0 0) j) • G := by
  obtain ⟨w1, w2, w4, w5, -, -, hG, hreb, hout⟩ := h
  have hG' : w5 = w4 := by
    rw [centeredRebaseRuns_reduce hreb]
    funext r c
    exact reducePoly_centeredIntLift (by norm_num [modulus_0]) (by norm_num) _
  refine ⟨w4, hG, fun j ↦ ?_⟩
  rw [hout, hG']
  fin_cases j
  · funext r c
    show inputs.2.1 0 0 * w1 r c + ((matrixMulScalarRight (matrixMulScalarLeft inputs.2.1 w4)
        inputs.2.2.1 - matrixMulScalarLeft inputs.2.1 w1) r c + 0) = _
    simp only [matrixMulScalarLeft, matrixMulScalarRight, unitPair, Matrix.sub_apply,
      Matrix.smul_apply, smul_eq_mul, Fin.zero_eta, Matrix.cons_val_zero]
    ring
  · funext r c
    show inputs.2.1 0 0 * w2 r c + ((matrixMulScalarRight w4 inputs.2.2.1 -
        matrixMulScalarLeft inputs.2.1 w2) r c + 0) = _
    simp only [matrixMulScalarLeft, matrixMulScalarRight, unitPair, Matrix.sub_apply,
      Matrix.smul_apply, smul_eq_mul, Fin.mk_one, Matrix.cons_val_one, Matrix.cons_val_fin_one]
    ring

/-- A packed family member: member `4 x + i` of the packed output is member `i` of chunk `x`
(the packing loops `parallel_generatedRoot_60` to `31`). -/
theorem pack_eq {α : Type} {f : Fin 2 → Fin 4 → α} {x : Fin 2} {i : Fin 4} {w : Fin 4 → α} {o : α}
    (hdiv : familyGetDynamic f (((4 * x.val + i.val : Nat) : Int) / 4) w)
    (hmod : familyGetDynamic w (((4 * x.val + i.val : Nat) : Int) % 4) o) : o = f x i := by
  obtain ⟨p, hp, rfl⟩ := hdiv
  obtain ⟨r, hr, rfl⟩ := hmod
  have hx := x.isLt
  have hi := i.isLt
  have e1 : p = x := Fin.ext (by omega)
  have e2 : r = i := Fin.ext (by omega)
  rw [e1, e2]

/-- **The switching ciphertexts of the transition LUT** of the last step, as the obfuscation
publishes them: branch `i` of chunk `x` is member `4 x + i` of the four packed families. -/
theorem last_switching {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} (ctx : generatedRoot.Ctx backend hashModel params)
    {outputs : (generatedRoot.OutputType)}
    (hbody : generatedRoot.body backend hashModel params ctx.inputs outputs ctx.witness)
    (x : Fin 2) : ∃ tab : Fin 4 → Int,
    (∀ j : Fin 4, tab j = generatedRoot.w_52_0 ctx ⟨4 + j, by omega⟩) ∧ ∀ i : Fin 4,
    ∃ (σt C : ExactPoly modulus_0 8) (G : ExactMatrix modulus_0 8 1 25),
      ringAutomorphismRuns (MxxIR.selectInt (Int.ofNat i) [1, 3, 5, 15]) (generatedRoot.w_38_0 ctx)
        (fun _ _ ↦ σt) ∧ gadgetMatrixRuns backend 4096 25 G ∧
      (∀ j : Fin 2, σt • ![generatedRoot.w_60_0 ctx ⟨4 * x + i, by omega⟩,
          generatedRoot.w_62_0 ctx ⟨4 * x + i, by omega⟩] j +
        ![generatedRoot.w_64_0 ctx ⟨4 * x + i, by omega⟩,
          generatedRoot.w_66_0 ctx ⟨4 * x + i, by omega⟩] j =
        (C * unitPair (generatedRoot.w_38_0 ctx 0 0) j) • G) ∧
      ∃ w9 : ExactMatrix modulus_0 8 1 1,
        MxxIR.IterRuns (fun (k : Nat) (current next : ExactMatrix modulus_0 8 1 1) ↦
          scope_1186 backend hashModel params x i k (current, (tab, ())) next) (Int.toNat 4) 0 w9 ∧
        C = (1356938545745524308187737599098762797340022013559604731140326430414605958745 :
          ExactPoly modulus_0 8) * w9 0 0 := by
  have F := (generatedRoot.facts ctx hbody).c1
  have F2 := (generatedRoot.facts ctx hbody).c2
  obtain ⟨w23, hb23⟩ := F.h58_14 x
  obtain ⟨c, hbc, hcin⟩ : ∃ c : parallel_generatedRoot_58.Ctx backend hashModel params x,
      parallel_generatedRoot_58.body backend hashModel params x c.inputs _ c.witness ∧
        c.inputs.2.1 = generatedRoot.w_38_0 ctx ∧ c.inputs.2.2.1 = generatedRoot.w_52_0 ctx :=
    ⟨⟨_, w23⟩, hb23, rfl, rfl⟩
  have F23 := parallel_generatedRoot_58.facts c hbc
  refine ⟨parallel_generatedRoot_58.w_4_0 c, fun j ↦ ?_, fun i ↦ ?_⟩
  · obtain ⟨w6, -, -, hget, hout⟩ := F23.c0.h4_0 j
    obtain ⟨p, hp, rfl⟩ := hget
    rw [hout]
    have e2 : parallel_generatedRoot_58.w_2_0 c = generatedRoot.w_52_0 ctx := hcin.2
    rw [e2]
    dsimp only
    congr 1
    apply Fin.ext
    have h3 : parallel_generatedRoot_58.w_3_0 c = 1 := rfl
    simp only [h3, Int.ofNat_eq_natCast] at hp
    show (p : Nat) = 4 + (j : Nat)
    omega
  have hbr := switch_branch (F23.c0.h5_3 i)
  have hout := F23.c9.hout
  simp only [parallel_generatedRoot_58.outs, Prod.mk.injEq] at hout
  obtain ⟨σt, C, G, haut, hG, hrel, w9, hloop, hC⟩ := hbr
  have hcin' : parallel_generatedRoot_58.w_1_0 c = generatedRoot.w_38_0 ctx := hcin.1
  simp only [hcin'] at haut hrel
  refine ⟨σt, C, G, haut, hG, fun j ↦ ?_, w9, hloop, hC⟩
  have hpack25 : ∀ {f : Fin 2 → Fin 4 → ExactMatrix modulus_0 8 1 25} {four : Int} {o : ExactMatrix modulus_0 8 1 25},
      four = 4 → parallel_generatedRoot_60 backend hashModel params (4 * x + i) (f, (four, ())) o →
        o = f x i := by
    intro f four o hfour h
    obtain ⟨w4, w6, hc⟩ := h
    obtain ⟨-, -, -, h1, -, -, -, h2, rfl⟩ := hc
    subst hfour
    exact pack_eq h1 h2
  have hpack27 : ∀ {f : Fin 2 → Fin 4 → ExactMatrix modulus_0 8 1 25} {four : Int} {o : ExactMatrix modulus_0 8 1 25},
      four = 4 → parallel_generatedRoot_62 backend hashModel params (4 * x + i) (f, (four, ())) o →
        o = f x i := by
    intro f four o hfour h
    obtain ⟨w4, w6, hc⟩ := h
    obtain ⟨-, -, -, h1, -, -, -, h2, rfl⟩ := hc
    subst hfour
    exact pack_eq h1 h2
  have hpack29 : ∀ {f : Fin 2 → Fin 4 → ExactMatrix modulus_0 8 1 25} {four : Int} {o : ExactMatrix modulus_0 8 1 25},
      four = 4 → parallel_generatedRoot_64 backend hashModel params (4 * x + i) (f, (four, ())) o →
        o = f x i := by
    intro f four o hfour h
    obtain ⟨w4, w6, hc⟩ := h
    obtain ⟨-, -, -, h1, -, -, -, h2, rfl⟩ := hc
    subst hfour
    exact pack_eq h1 h2
  have hpack31 : ∀ {f : Fin 2 → Fin 4 → ExactMatrix modulus_0 8 1 25} {four : Int} {o : ExactMatrix modulus_0 8 1 25},
      four = 4 → parallel_generatedRoot_66 backend hashModel params (4 * x + i) (f, (four, ())) o →
        o = f x i := by
    intro f four o hfour h
    obtain ⟨w4, w6, hc⟩ := h
    obtain ⟨-, -, -, h1, -, -, -, h2, rfl⟩ := hc
    subst hfour
    exact pack_eq h1 h2
  rw [hpack25 rfl (F.h60_0 ⟨4 * x + i, by omega⟩), hpack27 rfl (F.h62_0 ⟨4 * x + i, by omega⟩),
    hpack29 rfl (F.h64_0 ⟨4 * x + i, by omega⟩), hpack31 rfl (F2.h66_0 ⟨4 * x + i, by omega⟩),
    hout.1, hout.2.1, hout.2.2.1, hout.2.2.2.1]
  exact hrel j

end Stage_obfuscate
