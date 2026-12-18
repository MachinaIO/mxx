import LHLastInput
import LHCorrect

/-!
# The last step: from its step input to the decoded state

`last_final` assembles `LHLast` and `LHLastInput`: the step input `S_1`, the obfuscation's
artifacts of the last step, and the evaluation's facts give the final switched matrix
`X^(2 z')` (`LHCorrect.FinalMonomial`). The obligations still open are stated as hypotheses.
-/

set_option maxHeartbeats 4000000
set_option autoImplicit false

namespace Stage_evaluate

open Mxx.Primitives MxxRuntime MxxExponentLut LHProof

/-- The residues of a monomial `X^e` with `e < 8` are its indicator. -/
theorem monomial_residues {e : Nat} (he : e < 8) (i : Fin 8) :
    (((((reducePoly modulus_0 8 (Xe e)).coeff i).val : Nat) : ZMod modulus_1).val : Int) =
      if i.val = e then 1 else 0 := by
  rw [reducePoly_coeff_eq (by norm_num [modulus_0]) (by norm_num), Xe,
    coeff_root_pow_lt (by norm_num) he]
  have h0 : 1 < modulus_0 := by norm_num [modulus_0]
  have h1 : 1 < modulus_1 := by norm_num [modulus_1]
  haveI : Fact (1 < modulus_0) := ⟨h0⟩
  haveI : Fact (1 < modulus_1) := ⟨h1⟩
  split_ifs <;> simp [ZMod.val_one]

/-- **The last step decodes the transition's output**, given the obfuscation's artifacts of the last
step: the RHS `y` relation (`hrhs`), the transition LUT's switching ciphertexts and Walsh identity
(`hswitch`, `hwalsh`) with value `Δ ν = X^(2 value)`, the decoder smudge (`hs`, `hTH`), the
preimage (`hpre`) and the noise budget (`hnoise`). -/
theorem last_final {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} (ctx : generatedRoot.Ctx backend hashModel params) {outputs : Int}
    (hbody : generatedRoot.body backend hashModel params ctx.inputs outputs ctx.witness)
    {L : MxxRuntime.RegularLayout modulus_0} (hL : backend.regularLayout modulus_0 8 = some L)
    (hexact : L.droppedModuli = 0) (hm : 1 * L.digitCount = 25)
    {G : ExactMatrix modulus_0 8 1 25} (hG : gadgetMatrixRuns backend 4096 25 G)
    {sm tp : ErrorPoly 8} {z B : Nat} {labelPayload : Fin 1 → ErrorPoly 8}
    {anchor : Fin 2 → ExactMatrix modulus_0 8 1 54}
    (S : lastInput ctx G sm tp z B labelPayload anchor) (value : Nat) (hvalue : 2 * value < 8)
    -- The RHS of `y`.
    {y : ErrorPoly 8} {eB : Fin 2 → ErrorMatrix 8 1 25} {BB : Nat} (heB : ∀ j, CoeffBound (eB j) BB)
    (hrhs : ∀ j, reducePoly modulus_0 8 tp • site_generatedRoot_185.top ctx j +
        site_generatedRoot_185.bot ctx j =
          reducePoly modulus_0 8 (y * unitPair tp j) • G + reduceMatrix modulus_0 8 1 25 (eB j))
    -- The transition LUT.
    {Δ ν : ErrorPoly 8} {C : Fin 4 → ExactPoly modulus_0 8} {eS : Fin 4 → Fin 2 → ErrorMatrix 8 1 25}
    {BS : Nat}
    (hswitch : ∀ (i : Fin 4) j, reducePoly modulus_0 8
        (substT (luttotal_generatedRoot_226.index ctx i).toNat tp) •
          luttotal_generatedRoot_226.bAt ctx i 0 j + luttotal_generatedRoot_226.bAt ctx i 1 j =
        (C i * reducePoly modulus_0 8 (Δ * unitPair tp j)) • G +
          reduceMatrix modulus_0 8 1 25 (eS i j))
    (heS : ∀ i j, CoeffBound (eS i j) BS)
    (hσμ : ∀ bit : Nat, bit < 2 → ∀ i : Fin 4, polyNorm
      (substT (luttotal_generatedRoot_226.index ctx i).toNat (Xe (2 * bit) * Xe (2 * z) * y)) ≤ 1)
    (hwalsh : ∀ bit : Nat, generatedRoot.w_101_0 ctx = bit → ∑ i : Fin 4, reducePoly modulus_0 8
        (substT (luttotal_generatedRoot_226.index ctx i).toNat (Xe (2 * bit) * Xe (2 * z) * y)) *
          C i = reducePoly modulus_0 8 ν)
    (hY : Δ * ν = Xe (2 * value))
    -- The decoder smudge.
    {T : ExactMatrix modulus_0 8 1 1} {es : ErrorMatrix 8 1 1} {Bs : Nat}
    {M : ErrorMatrix 8 1 1} {BM : Nat}
    (hs : generatedRoot.w_457_0 ctx = Mxx.ExponentLut.Refresh.maskPart (reducePoly modulus_0 8 sm)
        (fun a ↦ ![![generatedRoot.w_451_0 ctx, generatedRoot.w_451_1 ctx],
          ![generatedRoot.w_451_2 ctx, generatedRoot.w_451_3 ctx]] a 1 * generatedRoot.w_456_0 ctx) -
        T + reduceMatrix modulus_0 8 1 1 es) (hes : CoeffBound es Bs)
    (hTH : T - generatedRoot.w_460_0 ctx = reduceMatrix modulus_0 8 1 1 M) (hM : CoeffBound M BM)
    -- The preimage.
    {Pd : ErrorMatrix 8 54 1} {BP : Nat}
    (hP : generatedRoot.w_83_0 ctx = reduceMatrix modulus_0 8 54 1 Pd) (hPd : CoeffBound Pd BP)
    (hpre : ∀ a, anchor a * generatedRoot.w_83_0 ctx =
        luttotal_generatedRoot_226.key ctx L hm a 1 * generatedRoot.w_230_0 ctx +
          ![![generatedRoot.w_451_0 ctx, generatedRoot.w_451_1 ctx],
            ![generatedRoot.w_451_2 ctx, generatedRoot.w_451_3 ctx]] a 1 * generatedRoot.w_456_0 ctx)
    -- The noise budget.
    (hnoise :
      2 * (54 * 8 * B * BP + 25 * 8 *
        (4 * ((25 + 25) * 8 * B * (L.base / 2) + (25 + 25) * 8 *
          ((25 + 25) * 8 * ((25 + 25) * 8 * B * (L.base / 2) + 1 * B) * (L.base / 2) + 8 * 1 * BB) *
            (L.base / 2)) + 4 * (8 * 1 * BS)) * (L.base / 2) + Bs + BM) < decodeQuotient) :
    FinalMonomial (generatedRoot.w_462_0 ctx) value := by
  have F := generatedRoot.facts ctx hbody
  obtain ⟨hpub, hstate⟩ := last_fn_inputs ctx hbody S
  obtain ⟨hk₁, hk₂, hk₃⟩ := xbit_exponent ctx hbody
  -- The helpers of the transition LUT.
  have hidx : ∀ i, i < 4 → luttotal_generatedRoot_226.index ctx i =
      2 * luttotal_generatedRoot_226.sel ctx i + 1 := by
    intro i hi
    interval_cases i <;> rfl
  have hodd : ∀ i, i < 4 → Odd (luttotal_generatedRoot_226.index ctx i).toNat := by
    intro i hi
    simp only [luttotal_generatedRoot_226.index]
    interval_cases i <;> decide
  have hhelp := S.helper_at (luttotal_generatedRoot_226.index ctx)
    (luttotal_generatedRoot_226.sel ctx) hidx hodd
  -- The hint.
  obtain ⟨eb, heb, hhint⟩ := S.hint
  have hb : generatedRoot.w_80_0 ctx = Mxx.ExponentLut.Refresh.maskPart (reducePoly modulus_0 8 sm)
      anchor + reduceMatrix modulus_0 8 1 54 eb := by
    rw [familyGetStatic_eq (k := 0) (by norm_num) F.c0.h80_0]
    exact hhint
  -- The evaluator bit.
  obtain ⟨bit, hbit, hbit2⟩ : ∃ bit : Nat, generatedRoot.w_101_0 ctx = bit ∧ bit < 2 := by
    by_cases h : generatedRoot.w_100_0 ctx
    · exact ⟨1, by simp [generatedRoot.w_101_0, h], by norm_num⟩
    · exact ⟨0, by simp [generatedRoot.w_101_0, h], by norm_num⟩
  have hk : 2 * bit < 16 := by omega
  have ek : ∀ w : Int, w = 2 * generatedRoot.w_101_0 ctx → w = ((2 * bit : Nat) : Int) := by
    intro w hw
    rw [hw, hbit]
    push_cast
    ring
  have hz : polyNorm (Xe (n := 8) (2 * bit) * Xe (2 * z)) ≤ 1 := by
    rw [Xe, Xe, ← pow_add]
    exact polyNorm_Xe (by norm_num) _
  obtain ⟨ex, hex, hx⟩ := last_fn ctx hbody hL hexact hm hG hk (ek _ hk₁) (ek _ hk₂) (ek _ hk₃)
    hpub hstate hrhs heB hz hodd hhelp (hσμ bit hbit2) hswitch heS (hwalsh bit hbit)
  intro index
  have hdec := last_decode ctx hbody hb heb hP hPd hpre hx hex hs hes hTH hM ?_ 0 index
  · rw [hdec]
    simp only [cmat, hY]
    exact monomial_residues (by omega) index
  · exact hnoise

end Stage_evaluate
