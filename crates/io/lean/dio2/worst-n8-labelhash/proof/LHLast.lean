import LHSitesLast
import GenRel
import LHFinal

/-!
# The function program of the last step

The last step's Program first multiplies the evaluator bit `XB[0]` (the public `ONEPUB` row
moved by `X^k`, `k = 2 x₀`) publicly into the state, multiplies the product privately by the RHS
ciphertext of `y`, and applies the transition LUT. This module chains the generated sites of the
root (`LHSitesLast`) under the step input's encodings and the obfuscation's RHS relation.
-/

set_option maxHeartbeats 4000000
set_option autoImplicit false

namespace LHProof

open Mxx.Primitives MxxRuntime MxxExponentLut RefreshTopProof.Gen RefreshTopProof.GenFinal
  Mxx.ExponentLut.Refresh

variable {q m : Nat}

/-- The evaluator bit: an encoding of `(sm, 1) G` moved by `X^k` encodes `X^k (sm, 1) G`. -/
theorem rel_xbit {sm : ErrorPoly 8} {A : Fin 2 → Fin 2 → ExactMatrix q 8 1 m}
    {c : Fin 2 → ExactMatrix q 8 1 m} {G : ExactMatrix q 8 1 m} {B : Nat}
    (h : Rel sm A (fun j ↦ reducePoly q 8 (unitPair sm j) • G) c B) {k : Nat} (hk : k < 16) :
    Rel sm (fun a j ↦ multiplyMonomial (A a j) (k : Int))
      (fun j ↦ reducePoly q 8 (Xe k * unitPair sm j) • G)
      (fun j ↦ multiplyMonomial (c j) (k : Int)) B := by
  have h' := rel_monomial_gen (by norm_num) h hk
  refine Rel.target_eq h' (funext fun j ↦ ?_)
  simp only [map_mul, smul_smul]

/-- The constant `1 x 1` matrix of a polynomial. -/
def cmat {q n : Nat} (p : ExactPoly q n) : ExactMatrix q n 1 1 := fun _ _ ↦ p

/-- A reduction to the same modulus is the identity. -/
theorem modulusReduce_self {n r c : Nat} (hq : 1 < q) (hn : 0 < n) {x y : ExactMatrix q n r c}
    (h : modulusReduceRuns x y) : y = x := by
  have hx : x = reduceMatrix q n r c (fun i j ↦ canonicalLift (x i j)) := by
    funext i j
    simp [reduceMatrix, reducePoly_canonicalLift hq hn]
  rw [modulusReduceRuns_reduce hq hq hn h _ hx, ← hx]

/-- A rebase to the same modulus is the identity. -/
theorem centeredRebase_self {n r c : Nat} (hq : 1 < q) (hn : 0 < n) {x y : ExactMatrix q n r c}
    (h : centeredRebaseRuns x y) : y = x := by
  rw [centeredRebaseRuns_reduce h]
  funext i j
  exact reducePoly_centeredIntLift hq hn (x i j)

/-- **The output action.** Component `1` of an encoding of `μ (sp, 1) G`, times the digits `D` of
a `1 x 1` weight `W`, is `s K_D - μ W + e D` for the acted key `K_D k = K k 1 D`. -/
theorem output_action {n : Nat} (hn : 0 < n) (hq : 1 < q) {backend : BackendContext}
    {base digits : Int} (L : RegularLayout q) (hL : backend.regularLayout q n = some L)
    (hexact : L.droppedModuli = 0) (hm : 1 * L.digitCount = m)
    {G : ExactMatrix q n 1 m} (hG : gadgetMatrixRuns backend base digits G)
    {sm sp μ : ErrorPoly n} {K : Fin 2 → Fin 2 → ExactMatrix q n 1 m}
    {x : Fin 2 → ExactMatrix q n 1 m} {B : Nat}
    (h : Rel sm K (fun j ↦ reducePoly q n (μ * unitPair sp j) • G) x B)
    {W₀ W : ExactMatrix q n 1 1} {D' D : ExactMatrix q n m 1} {bound : Nat}
    (hW : centeredRebaseRuns W₀ W) (hD' : gadgetDecomposeRuns backend base digits W D')
    (hD : compactCenteredRebaseRuns bound D' D) :
    ∃ e : ErrorMatrix n 1 1, CoeffBound e (m * n * B * (L.base / 2)) ∧
      matrixMul (x 1) D = maskPart (reducePoly q n sm) (fun k ↦ K k 1 * D) -
        reducePoly q n μ • W₀ + reduceMatrix q n 1 1 e := by
  obtain ⟨e, he, hx⟩ := h
  rw [compactRebase_self_gen hn hq hD, decompose_eq hL hm hD', centeredRebase_self hq hn hW]
  obtain ⟨d, hd, hdb⟩ := decOf_within (n := n) hq hn L hm W₀
  have hGD : G * decOf L hm W₀ = W₀ := by
    have := gadget_colDigits hq hn L hL hexact hm hG W₀
    have hcol : colDigits (decOf L hm) W₀ = decOf L hm W₀ := by
      funext i k
      rw [Subsingleton.elim k 0]
      simp only [colDigits]
      congr 1
      funext r c
      rw [Subsingleton.elim c 0]
      rfl
    rwa [hcol] at this
  refine ⟨e 1 * d, ?_, ?_⟩
  · simpa using coeffBound_mul hn (he 1) hdb
  · rw [matrixMul, hx 1, reduceMatrix_mul, ← hd]
    simp only [unitPair, Matrix.cons_val_one, maskPart, Matrix.add_mul,
      Matrix.sub_mul, Matrix.smul_mul, hGD]
    simp

end LHProof

namespace Stage_evaluate

open Mxx.Primitives MxxRuntime MxxExponentLut LHProof Mxx.ExponentLut.Refresh

/-- The quotient of the evaluation modulus by the decoding prime. -/
abbrev decodeQuotient : Nat := 1606938044254428791916078459060479968194539524630727034176641

theorem modulus_split : modulus_0 = decodeQuotient * modulus_1 := by
  norm_num [modulus_0, modulus_1, decodeQuotient]

/-- **The state after the transition LUT, before its finish.** The step input's `ONEPUB` and
`STATE` encodings (targets `(s, 1) G` and `z (t, 1) G`), the evaluator bit exponent `k`, and the
RHS relation `t top + bot = y (t, 1) G + e` give the summed LUT branches of the input
`X^k z y`. -/
theorem last_fn {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} (ctx : generatedRoot.Ctx backend hashModel params) {outputs : Int}
    (hbody : generatedRoot.body backend hashModel params ctx.inputs outputs ctx.witness)
    {L : MxxRuntime.RegularLayout modulus_0} (hL : backend.regularLayout modulus_0 8 = some L)
    (hexact : L.droppedModuli = 0) (hm : 1 * L.digitCount = 25)
    {G : ExactMatrix modulus_0 8 1 25} (hG : gadgetMatrixRuns backend 4096 25 G)
    {sm tp z y : ErrorPoly 8} {B0 : Nat} {k : Nat} (hk : k < 16)
    (hk₁ : generatedRoot.w_108_0 ctx = (k : Int)) (hk₂ : generatedRoot.w_124_0 ctx = (k : Int))
    (hk₃ : generatedRoot.w_162_0 ctx = (k : Int))
    (hpub : Rel sm ![![generatedRoot.w_99_0 ctx, generatedRoot.w_110_0 ctx],
        ![generatedRoot.w_112_0 ctx, generatedRoot.w_114_0 ctx]]
      (fun j ↦ reducePoly modulus_0 8 (unitPair sm j) • G)
      ![generatedRoot.w_116_0 ctx, generatedRoot.w_126_0 ctx] B0)
    (hstate : Rel sm (site_generatedRoot_165.As ctx)
      (fun j ↦ reducePoly modulus_0 8 (z * unitPair tp j) • G) (site_generatedRoot_165.cs ctx) B0)
    {eB : Fin 2 → ErrorMatrix 8 1 25} {BB : Nat}
    (hrhs : ∀ j, reducePoly modulus_0 8 tp • site_generatedRoot_185.top ctx j +
      site_generatedRoot_185.bot ctx j =
        reducePoly modulus_0 8 (y * unitPair tp j) • G + reduceMatrix modulus_0 8 1 25 (eB j))
    (heB : ∀ j, CoeffBound (eB j) BB) (hz : polyNorm (Xe k * z) ≤ 1)
    (hodd : ∀ i : Nat, i < 4 → Odd (luttotal_generatedRoot_226.index ctx i).toNat) {Bh : Nat}
    (hhelp : ∀ i : Nat, (hi : i < 4) → ∀ pos : Fin 8,
      ((pos : Nat) : Int) = luttotal_generatedRoot_226.sel ctx i →
      Rel sm (luttotal_generatedRoot_226.P ctx i)
        (fun j ↦ reducePoly modulus_0 8 (unitPair (substitution
          (luttotal_generatedRoot_226.index ctx i).toNat (hodd i hi) sm) j) • G)
        ![luttotal_generatedRoot_226.fam0 ctx pos, luttotal_generatedRoot_226.fam1 ctx pos] Bh)
    -- The LUT's switching ciphertexts and table.
    {Δ ν : ErrorPoly 8} {C : Fin 4 → ExactPoly modulus_0 8} {eS : Fin 4 → Fin 2 → ErrorMatrix 8 1 25}
    {BS : Nat}
    (hσμ : ∀ i : Fin 4, polyNorm (substT (luttotal_generatedRoot_226.index ctx i).toNat
      (Xe k * z * y)) ≤ 1)
    (hswitch : ∀ (i : Fin 4) j, reducePoly modulus_0 8
        (substT (luttotal_generatedRoot_226.index ctx i).toNat tp) •
          luttotal_generatedRoot_226.bAt ctx i 0 j + luttotal_generatedRoot_226.bAt ctx i 1 j =
      (C i * reducePoly modulus_0 8 (Δ * unitPair tp j)) • G + reduceMatrix modulus_0 8 1 25 (eS i j))
    (heS : ∀ i j, CoeffBound (eS i j) BS)
    (hwalsh : ∑ i : Fin 4, reducePoly modulus_0 8
        (substT (luttotal_generatedRoot_226.index ctx i).toNat (Xe k * z * y)) * C i =
      reducePoly modulus_0 8 ν) :
    ∃ ex : ErrorMatrix 8 1 1, CoeffBound ex (25 * 8 *
        (4 * ((25 + 25) * 8 * Bh * (L.base / 2) + (25 + 25) * 8 *
          ((25 + 25) * 8 * ((25 + 25) * 8 * B0 * (L.base / 2) + 1 * B0) * (L.base / 2) + 8 * 1 * BB) *
            (L.base / 2)) + 4 * (8 * 1 * BS)) * (L.base / 2)) ∧
      generatedRoot.w_231_0 ctx = Mxx.ExponentLut.Refresh.maskPart (reducePoly modulus_0 8 sm)
          (fun a ↦ luttotal_generatedRoot_226.key ctx L hm a 1 * generatedRoot.w_230_0 ctx) -
        ((decodeQuotient : Int) : ExactPoly modulus_0 8) •
          cmat (reducePoly modulus_0 8 (Δ * ν)) +
        reduceMatrix modulus_0 8 1 1 ex := by
  -- The evaluator bit.
  have ha : Rel sm (site_generatedRoot_165.Aa ctx)
      (fun j ↦ reducePoly modulus_0 8 (Xe k * unitPair sm j) • G) (site_generatedRoot_165.ca ctx)
      B0 := by
    have h := rel_xbit hpub hk
    have ek : (fun a j ↦ multiplyMonomial (![![generatedRoot.w_99_0 ctx, generatedRoot.w_110_0 ctx],
        ![generatedRoot.w_112_0 ctx, generatedRoot.w_114_0 ctx]] a j) (k : Int)) =
        site_generatedRoot_165.Aa ctx := by
      funext a j
      fin_cases a <;> fin_cases j <;>
        simp [site_generatedRoot_165.Aa, generatedRoot.w_109_0, generatedRoot.w_111_0,
          generatedRoot.w_113_0, generatedRoot.w_115_0, hk₁]
    have er : (fun j ↦ multiplyMonomial (![generatedRoot.w_116_0 ctx, generatedRoot.w_126_0 ctx] j)
        (k : Int)) = site_generatedRoot_165.ca ctx := by
      funext j
      fin_cases j <;>
        simp [site_generatedRoot_165.ca, generatedRoot.w_125_0, generatedRoot.w_127_0, hk₂]
    rw [ek, er] at h
    exact h
  have hpay : site_generatedRoot_165.payload ctx = fun _ _ ↦ reducePoly modulus_0 8 (Xe k) := by
    funext r c
    simp [site_generatedRoot_165.payload, generatedRoot.w_163_0, generatedRoot.w_154_0, hk₃,
      RefreshTopProof.Gen.multiplyMonomial_eq_gen _ (show k < 2 * 8 by omega), reducePoly_Xe]
    rw [Subsingleton.elim r c, Matrix.one_apply_eq, mul_one]
  have h2 := site_generatedRoot_165 ctx hbody hL hexact hm hG (smulGain_root_pow (by norm_num) k)
    ha hstate hpay
  -- The private product with the RHS ciphertext of `y`.
  have h2' : Rel sm (site_generatedRoot_185.A ctx)
      (fun j ↦ reducePoly modulus_0 8 ((Xe k * z) * unitPair tp j) • G) (site_generatedRoot_185.x ctx)
      ((25 + 25) * 8 * B0 * (L.base / 2) + 1 * B0) := by
    refine Rel.target_eq h2 (funext fun j ↦ ?_)
    simp only [map_mul, smul_smul, mul_assoc]
  have h3 := site_generatedRoot_185 ctx hbody hL hexact hm hG h2' hrhs heB hz
  have h3' : Rel sm (luttotal_generatedRoot_226.A ctx)
      (fun j ↦ reducePoly modulus_0 8 ((Xe k * z * y) * unitPair tp j) • G)
      (luttotal_generatedRoot_226.x ctx)
      ((25 + 25) * 8 * ((25 + 25) * 8 * B0 * (L.base / 2) + 1 * B0) * (L.base / 2) + 8 * 1 * BB) := by
    refine Rel.target_eq h3 (funext fun j ↦ ?_)
    simp only [map_mul, smul_smul, mul_assoc]
  have h4 := luttotal_generatedRoot_226 ctx hbody hL hexact hm hG hodd h3' hhelp
  -- The LUT finish and the output action.
  have h5 := lut_finish_branches (W := 4) (by norm_num) (luttotal_generatedRoot_226.index ctx) hσμ
    (luttotal_generatedRoot_226.bAt ctx) h4 hswitch heS hwalsh
  have F := generatedRoot.facts ctx hbody
  obtain ⟨ex, hex, hx⟩ := output_action (by norm_num) (by norm_num [modulus_0]) L hL hexact hm hG h5
    F.c7.h228_0 F.c7.h229_0 F.c7.h230_0
  refine ⟨ex, hex, ?_⟩
  rw [show generatedRoot.w_231_0 ctx =
    matrixMul (luttotal_generatedRoot_226.row ctx L hm 1) (generatedRoot.w_230_0 ctx) from rfl, hx]
  congr 2
  funext r c
  simp [generatedRoot.w_227_0, matrixPolynomial, Matrix.smul_apply, mul_comm, cmat]

/-- **The output decoder of the last step.** With the hint `b = s B + e_b`, the preimage `P`
(`B_k P = K_x k + K_s k`), the re-targeted output `x = s K_x - Q_q Y + e_x`, the smudge
`s K_s - T + e_s` with `T - H` small, and a noise below `Q_q / 2`, the switched matrix holds the
residues of `Y`. -/
theorem last_decode {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} (ctx : generatedRoot.Ctx backend hashModel params) {outputs : Int}
    (hbody : generatedRoot.body backend hashModel params ctx.inputs outputs ctx.witness)
    {s : ExactPoly modulus_0 8}
    {Bk : Fin 2 → ExactMatrix modulus_0 8 1 54} {eb : ErrorMatrix 8 1 54} {Beb : Nat}
    (hb : generatedRoot.w_80_0 ctx = maskPart s Bk + reduceMatrix modulus_0 8 1 54 eb)
    (heb : CoeffBound eb Beb)
    {Pd : ErrorMatrix 8 54 1} {BP : Nat}
    (hP : generatedRoot.w_83_0 ctx = reduceMatrix modulus_0 8 54 1 Pd) (hPd : CoeffBound Pd BP)
    {Kx Ks : Fin 2 → ExactMatrix modulus_0 8 1 1}
    (hpre : ∀ k, Bk k * generatedRoot.w_83_0 ctx = Kx k + Ks k)
    {Y : ExactMatrix modulus_0 8 1 1} {ex : ErrorMatrix 8 1 1} {Bx : Nat}
    (hx : generatedRoot.w_231_0 ctx = maskPart s Kx -
      ((decodeQuotient : Int) : ExactPoly modulus_0 8) • Y + reduceMatrix modulus_0 8 1 1 ex)
    (hex : CoeffBound ex Bx)
    {T : ExactMatrix modulus_0 8 1 1} {es : ErrorMatrix 8 1 1} {Bs : Nat}
    (hs : generatedRoot.w_457_0 ctx = maskPart s Ks - T + reduceMatrix modulus_0 8 1 1 es)
    (hes : CoeffBound es Bs)
    {M : ErrorMatrix 8 1 1} {BM : Nat}
    (hTH : T - generatedRoot.w_460_0 ctx = reduceMatrix modulus_0 8 1 1 M) (hM : CoeffBound M BM)
    (hnoise : 2 * (54 * 8 * Beb * BP + Bx + Bs + BM) < decodeQuotient) (c : Fin 1) (i : Fin 8) :
    ((generatedRoot.w_462_0 ctx) 0 c).coeff i = ((((Y 0 c).coeff i).val : Nat) : ZMod modulus_1) := by
  have F := generatedRoot.facts ctx hbody
  have F0 := F.c0
  have hreduce := modulusReduce_self (by norm_num [modulus_0]) (by norm_num) F0.h85_0
  have hζ : generatedRoot.w_461_0 ctx = matrixSub (matrixSub (matrixMul (generatedRoot.w_80_0 ctx)
      (generatedRoot.w_83_0 ctx)) (matrixAdd (generatedRoot.w_231_0 ctx) (generatedRoot.w_457_0 ctx)))
      (generatedRoot.w_460_0 ctx) := by
    simp only [generatedRoot.w_461_0, generatedRoot.w_459_0, generatedRoot.w_458_0, hreduce,
      generatedRoot.w_84_0]
  exact out_switch (by norm_num) modulus_split (by norm_num [decodeQuotient])
    (by norm_num [modulus_1]) hb heb hP hPd hpre hx hex hs hes hTH hM hnoise hζ
    (F.c21.h462_0) c i

end Stage_evaluate


