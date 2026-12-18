import LHDecoder
import Stage_evaluate_Facts

/-!
# The refresh decoders of the step (`scope_97` and its siblings)

`prime_term_round` instantiated with the decoder scope's facts: for column `i_3` and CRT prime
`i_4`, the decoder's output `w_556` is the CRT term of the intended value of the column.
-/

set_option autoImplicit false
set_option maxHeartbeats 4000000

namespace Stage_evaluate

open Mxx.Primitives MxxRuntime MxxExponentLut RefreshTopProof RefreshTopProof.GenFinal GenDecode
  Mxx.ExponentLut.Refresh RefreshTopProof.Gen LHProof

/-- The CRT primes of the refresh, in decoder order. -/
def stepPrime (i : Nat) : Nat :=
  [1125899906842273, 1125899906842177, 1125899906842033, 1125899906841713, 1125899906841377].getD i 0

/-- `Q_q = Q_0 / q`. -/
def stepQq (i : Nat) : Nat :=
  (MxxIR.selectInt (Int.ofNat i) [(1606938044254428791916078459060479968194539524630727034176641), (1606938044254565807694577896670997561277593686540426466090209), (1606938044254771331362327096896778694705812889646799470123121), (1606938044255228050623992174508164557277769211170177223088561), (1606938044255707605848740785410594412685698358681526360823809)]).toNat

/-- The CRT basis element `K_q`. -/
def stepK (i : Nat) : Int :=
  MxxIR.selectInt (Int.ofNat i) [(1224430409422355437355602951403039070751149016291967033667224370016023747552), (1577331461107503857687361648278377550964861539914994428956938744873164216254), (231620637999516441280060882203998849893024391639068770271694775176939662912), (286408645742909803465705372805876867840931182364166978575391001671831167302), (298711634382445948711902742905408453456759239282082071569621589367657095967)]

/-- The decoder's scalar `s₉`. -/
def stepS9 (i : Nat) : Int :=
  MxxIR.selectInt (Int.ofNat i) [(11560550400), (1125894775373377), (7254835200), (1125871968844913), (157994188800)]

/-- `k` with `K_q s₉ = Q_q k`. -/
def stepk (i : Nat) : Int := stepK i * stepS9 i / (stepQq i : Int)

theorem step_consts {i : Nat} (hi : i < 5) :
    modulus_0 = stepQq i * stepPrime i ∧ 0 < stepQq i ∧ 1 < stepPrime i ∧ stepPrime i % 2 = 1 ∧
      stepK i * stepS9 i = (stepQq i : Int) * stepk i ∧
      stepk i % (stepPrime i : Int) = 1 ∧
      ((stepQq i : Nat) : Int) = MxxIR.selectInt (Int.ofNat i) [(1606938044254428791916078459060479968194539524630727034176641), (1606938044254565807694577896670997561277593686540426466090209), (1606938044254771331362327096896778694705812889646799470123121), (1606938044255228050623992174508164557277769211170177223088561), (1606938044255707605848740785410594412685698358681526360823809)] := by
  interval_cases i <;> decide

/-- **The decoder `scope_97` for column `i_3` and prime `i_4`**: its output is the CRT term of
`β A'₀ + A'₁ - (k x) G'_col + E` for the forms of its summands. -/
theorem decoder97 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 i_2 i_3 i_4 : Nat}
    (ctx : scope_97.Ctx backend hashModel params i_0 i_1 i_2 i_3 i_4) {outputs : ExactMatrix modulus_0 8 1 1}
    (hbody : scope_97.body backend hashModel params i_0 i_1 i_2 i_3 i_4 ctx.inputs outputs ctx.witness)
    (hi3 : i_3 < 25) (hi4 : i_4 < 5)
    {L : MxxRuntime.RegularLayout modulus_0} (hL : backend.regularLayout modulus_0 8 = some L)
    (hLx : L.droppedModuli = 0)
    {s β : ExactPoly modulus_0 8} {x : ErrorPoly 8}
    {Kg K₁ Kx : Fin 2 → ExactMatrix modulus_0 8 1 25}
    {eg e₁ ex : ErrorMatrix 8 1 25} {Beg Be1 Bex : Nat}
    (heg : CoeffBound eg Beg) (he1 : CoeffBound e₁ Be1) (hex : CoeffBound ex Bex)
    (hg : scope_97.w_8_0 ctx = maskPart s Kg - β • scope_97.w_17_0 ctx + reduceMatrix modulus_0 8 1 25 eg)
    (hc₁ : scope_97.w_9_0 ctx = maskPart s K₁ - scope_97.w_17_0 ctx + reduceMatrix modulus_0 8 1 25 e₁)
    (hcx : scope_97.w_16_0 ctx = maskPart s Kx - reducePoly modulus_0 8 x • scope_97.w_18_0 ctx +
      reduceMatrix modulus_0 8 1 25 ex)
    {Bk : Fin 2 → ExactMatrix modulus_0 8 1 54} {eb : ErrorMatrix 8 1 54} {Beb : Nat}
    (hb : scope_97.w_0_0 ctx = maskPart s Bk + reduceMatrix modulus_0 8 1 54 eb) (heb : CoeffBound eb Beb)
    {Pd : ErrorMatrix 8 54 1} {BP : Nat}
    (hP : scope_97.w_5_0 ctx = reduceMatrix modulus_0 8 54 1 Pd) (hPd : CoeffBound Pd BP)
    {Kf Ks : Fin 2 → ExactMatrix modulus_0 8 1 1}
    (hpre : ∀ k', Bk k' * scope_97.w_5_0 ctx =
      (Kg k' * topRows (scope_97.w_14_0 ctx) + K₁ k' * bottomRows (scope_97.w_14_0 ctx) -
        Kx k' * scope_97.w_24_0 ctx) + Kf k' + Ks k')
    {E ef : ErrorMatrix 8 1 1} {Bf : Nat}
    (hf : scope_97.w_326_0 ctx = maskPart s Kf -
      (((stepQq i_4 : Nat) : Int) : ExactPoly modulus_0 8) • reduceMatrix modulus_0 8 1 1 E +
      reduceMatrix modulus_0 8 1 1 ef) (hef : CoeffBound ef Bf)
    {Tsm : ExactMatrix modulus_0 8 1 1} {es : ErrorMatrix 8 1 1} {Bs : Nat}
    (hs : scope_97.w_550_0 ctx = maskPart s Ks - Tsm + reduceMatrix modulus_0 8 1 1 es)
    (hes : CoeffBound es Bs)
    {M : ErrorMatrix 8 1 1} {BM : Nat} (hTH : Tsm - scope_97.w_553_0 ctx = reduceMatrix modulus_0 8 1 1 M)
    (hM : CoeffBound M BM)
    (hnoise : 2 * (54 * 8 * Beb * BP + (25 * 8 * Beg * 2048 + 25 * 8 * Be1 * 2048 + 25 * 8 * Bex * 2048) +
      Bf + Bs + BM) < stepQq i_4) :
    TermOf (stepPrime i_4) (stepK i_4) (scope_97.w_556_0 ctx)
      (β • rowOf (scope_97.w_11_0 ctx) 0 + rowOf (scope_97.w_11_0 ctx) 1 -
        reducePoly modulus_0 8 (((stepk i_4 : Int) : ErrorPoly 8) * x) • colOf (scope_97.w_18_0 ctx) ⟨i_3, hi3⟩ +
        reduceMatrix modulus_0 8 1 1 E) := by
  have F := scope_97.facts ctx hbody
  obtain ⟨hR, hQq, hq, hodd, hk, -, hQqI⟩ := step_consts hi4
  obtain ⟨DI, hDI, hDb⟩ := F.c0.h14_0.2.2.2
  obtain ⟨YI, hYI, hYb⟩ := F.c0.h24_0.2.2.2
  have h555 := F.c36.h555_0
  rw [← hQqI] at h555
  have h12 : scope_97.w_12_0 ctx = matrixScale ((stepQq i_4 : Nat) : Int) (scope_97.w_11_0 ctx) := by
    rw [hQqI]; rfl
  have h21 : scope_97.w_21_0 ctx = matrixScale (stepK i_4) (matrixScale (stepS9 i_4) (scope_97.w_19_0 ctx)) := rfl
  have hnoise' : 2 * (54 * 8 * Beb * BP + (25 * 8 * Beg * 2048 + 25 * 8 * Be1 * 2048 + 25 * 8 * Bex * 2048) +
      Bf + Bs + BM) < stepQq i_4 := hnoise
  exact prime_term_round (by norm_num) hR hQq hq hodd (by rw [hR]; nlinarith) L hL hLx F.c0.h17_0 F.c0.h18_0
    F.c0.h19_0 hk h21 hi3 F.c0.h22_0 F.c0.h23_0 F.c0.h24_0 hYI hYb h12 F.c0.h13_0 F.c0.h14_0 hDI hDb
    F.c0.h10_0 heg he1 hex hg hc₁ hcx hb heb hP hPd F.c0.h7_0 hpre hf hef hs hes hTH hM hnoise' h555
    (stepK i_4)

/-- A CRT term only depends on the residues of its value. -/
theorem termOf_congr {q Q m : Nat} {K : Int} {term v v' : ExactMatrix Q 8 1 m}
    (h : TermOf q K term v) (hv : ResidueEq q v v') : TermOf q K term v' := by
  obtain ⟨l, ⟨r, hr, hl⟩, ht⟩ := h
  exact ⟨l, ⟨r, fun c i ↦ (hr c i).trans (hv c i), hl⟩, ht⟩

/-- The residues modulo `q` of `a - (k x) g + e` and `a - x g + e` agree when `k ≡ 1 (mod q)`. -/
theorem residue_k_one {q R m : Nat} (hq : 1 < q) (hR : 1 < R) (hqR : q ∣ R) {k : Int}
    (hk : k % (q : Int) = 1) (a : ExactMatrix R 8 1 m) (x : ErrorPoly 8) (g : ExactMatrix R 8 1 m)
    (e : ExactMatrix R 8 1 m) :
    ResidueEq q (a - reducePoly R 8 (((k : Int) : ErrorPoly 8) * x) • g + e)
      (a - reducePoly R 8 x • g + e) := by
  apply residueEq_of_rho (by norm_num) hq
  intro c
  simp only [Matrix.add_apply, Matrix.sub_apply, Matrix.smul_apply, smul_eq_mul]
  rw [rho_add (by norm_num) hq hR hqR, rho_add (by norm_num) hq hR hqR, rho_sub (by norm_num) hq hR hqR,
    rho_sub (by norm_num) hq hR hqR, rho_mul (by norm_num) hq hR hqR, rho_mul (by norm_num) hq hR hqR,
    rho_reduce (by norm_num) hq hR hqR, rho_reduce (by norm_num) hq hR hqR, map_mul, map_intCast]
  have hk1 : ((k : Int) : ExactPoly q 8) = 1 := by
    have : ((k : Int) : ZMod q) = 1 := by
      rw [← ZMod.intCast_mod, hk]
      simp
    rw [show ((k : Int) : ExactPoly q 8) = algebraMap (ZMod q) (ExactPoly q 8) (k : ZMod q) by simp, this,
      map_one]
  rw [hk1, one_mul]

/-- **The decoder `scope_97` and the common target**: the output is the CRT term for prime `i_4`
of `β A'₀ + A'₁ - x G'_col + E`. -/
theorem decoder97_v {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 i_2 i_3 i_4 : Nat}
    (ctx : scope_97.Ctx backend hashModel params i_0 i_1 i_2 i_3 i_4) {outputs : ExactMatrix modulus_0 8 1 1}
    (hbody : scope_97.body backend hashModel params i_0 i_1 i_2 i_3 i_4 ctx.inputs outputs ctx.witness)
    (hi3 : i_3 < 25) (hi4 : i_4 < 5) {β : ExactPoly modulus_0 8} {x : ErrorPoly 8} {E : ErrorMatrix 8 1 1}
    (h : TermOf (stepPrime i_4) (stepK i_4) (scope_97.w_556_0 ctx)
      (β • rowOf (scope_97.w_11_0 ctx) 0 + rowOf (scope_97.w_11_0 ctx) 1 -
        reducePoly modulus_0 8 (((stepk i_4 : Int) : ErrorPoly 8) * x) • colOf (scope_97.w_18_0 ctx) ⟨i_3, hi3⟩ +
        reduceMatrix modulus_0 8 1 1 E)) :
    TermOf (stepPrime i_4) (stepK i_4) (scope_97.w_556_0 ctx)
      (β • rowOf (scope_97.w_11_0 ctx) 0 + rowOf (scope_97.w_11_0 ctx) 1 -
        reducePoly modulus_0 8 x • colOf (scope_97.w_18_0 ctx) ⟨i_3, hi3⟩ +
        reduceMatrix modulus_0 8 1 1 E) := by
  obtain ⟨hR, hQq, hq, hodd, -, hk1, -⟩ := step_consts hi4
  have hqR : stepPrime i_4 ∣ modulus_0 := ⟨stepQq i_4, by rw [hR, Nat.mul_comm]⟩
  exact termOf_congr h (residue_k_one hq (by norm_num [modulus_0]) hqR hk1 _ _ _ _)

/-- **The decoder `scope_98` for column `i_3` and prime `i_4`**: its output is the CRT term of
`β A'₀ + A'₁ - (k x) G'_col + E` for the forms of its summands. -/
theorem decoder98 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 i_2 i_3 i_4 : Nat}
    (ctx : scope_98.Ctx backend hashModel params i_0 i_1 i_2 i_3 i_4) {outputs : ExactMatrix modulus_0 8 1 1}
    (hbody : scope_98.body backend hashModel params i_0 i_1 i_2 i_3 i_4 ctx.inputs outputs ctx.witness)
    (hi3 : i_3 < 25) (hi4 : i_4 < 5)
    {L : MxxRuntime.RegularLayout modulus_0} (hL : backend.regularLayout modulus_0 8 = some L)
    (hLx : L.droppedModuli = 0)
    {s β : ExactPoly modulus_0 8} {x : ErrorPoly 8}
    {Kg K₁ Kx : Fin 2 → ExactMatrix modulus_0 8 1 25}
    {eg e₁ ex : ErrorMatrix 8 1 25} {Beg Be1 Bex : Nat}
    (heg : CoeffBound eg Beg) (he1 : CoeffBound e₁ Be1) (hex : CoeffBound ex Bex)
    (hg : scope_98.w_8_0 ctx = maskPart s Kg - β • scope_98.w_17_0 ctx + reduceMatrix modulus_0 8 1 25 eg)
    (hc₁ : scope_98.w_9_0 ctx = maskPart s K₁ - scope_98.w_17_0 ctx + reduceMatrix modulus_0 8 1 25 e₁)
    (hcx : scope_98.w_16_0 ctx = maskPart s Kx - reducePoly modulus_0 8 x • scope_98.w_18_0 ctx +
      reduceMatrix modulus_0 8 1 25 ex)
    {Bk : Fin 2 → ExactMatrix modulus_0 8 1 54} {eb : ErrorMatrix 8 1 54} {Beb : Nat}
    (hb : scope_98.w_0_0 ctx = maskPart s Bk + reduceMatrix modulus_0 8 1 54 eb) (heb : CoeffBound eb Beb)
    {Pd : ErrorMatrix 8 54 1} {BP : Nat}
    (hP : scope_98.w_5_0 ctx = reduceMatrix modulus_0 8 54 1 Pd) (hPd : CoeffBound Pd BP)
    {Kf Ks : Fin 2 → ExactMatrix modulus_0 8 1 1}
    (hpre : ∀ k', Bk k' * scope_98.w_5_0 ctx =
      (Kg k' * topRows (scope_98.w_14_0 ctx) + K₁ k' * bottomRows (scope_98.w_14_0 ctx) -
        Kx k' * scope_98.w_24_0 ctx) + Kf k' + Ks k')
    {E ef : ErrorMatrix 8 1 1} {Bf : Nat}
    (hf : scope_98.w_326_0 ctx = maskPart s Kf -
      (((stepQq i_4 : Nat) : Int) : ExactPoly modulus_0 8) • reduceMatrix modulus_0 8 1 1 E +
      reduceMatrix modulus_0 8 1 1 ef) (hef : CoeffBound ef Bf)
    {Tsm : ExactMatrix modulus_0 8 1 1} {es : ErrorMatrix 8 1 1} {Bs : Nat}
    (hs : scope_98.w_550_0 ctx = maskPart s Ks - Tsm + reduceMatrix modulus_0 8 1 1 es)
    (hes : CoeffBound es Bs)
    {M : ErrorMatrix 8 1 1} {BM : Nat} (hTH : Tsm - scope_98.w_553_0 ctx = reduceMatrix modulus_0 8 1 1 M)
    (hM : CoeffBound M BM)
    (hnoise : 2 * (54 * 8 * Beb * BP + (25 * 8 * Beg * 2048 + 25 * 8 * Be1 * 2048 + 25 * 8 * Bex * 2048) +
      Bf + Bs + BM) < stepQq i_4) :
    TermOf (stepPrime i_4) (stepK i_4) (scope_98.w_556_0 ctx)
      (β • rowOf (scope_98.w_11_0 ctx) 0 + rowOf (scope_98.w_11_0 ctx) 1 -
        reducePoly modulus_0 8 (((stepk i_4 : Int) : ErrorPoly 8) * x) • colOf (scope_98.w_18_0 ctx) ⟨i_3, hi3⟩ +
        reduceMatrix modulus_0 8 1 1 E) := by
  have F := scope_98.facts ctx hbody
  obtain ⟨hR, hQq, hq, hodd, hk, -, hQqI⟩ := step_consts hi4
  obtain ⟨DI, hDI, hDb⟩ := F.c0.h14_0.2.2.2
  obtain ⟨YI, hYI, hYb⟩ := F.c0.h24_0.2.2.2
  have h555 := F.c37.h555_0
  rw [← hQqI] at h555
  have h12 : scope_98.w_12_0 ctx = matrixScale ((stepQq i_4 : Nat) : Int) (scope_98.w_11_0 ctx) := by
    rw [hQqI]; rfl
  have h21 : scope_98.w_21_0 ctx = matrixScale (stepK i_4) (matrixScale (stepS9 i_4) (scope_98.w_19_0 ctx)) := rfl
  have hnoise' : 2 * (54 * 8 * Beb * BP + (25 * 8 * Beg * 2048 + 25 * 8 * Be1 * 2048 + 25 * 8 * Bex * 2048) +
      Bf + Bs + BM) < stepQq i_4 := hnoise
  exact prime_term_round (by norm_num) hR hQq hq hodd (by rw [hR]; nlinarith) L hL hLx F.c0.h17_0 F.c0.h18_0
    F.c0.h19_0 hk h21 hi3 F.c0.h22_0 F.c0.h23_0 F.c0.h24_0 hYI hYb h12 F.c0.h13_0 F.c0.h14_0 hDI hDb
    F.c0.h10_0 heg he1 hex hg hc₁ hcx hb heb hP hPd F.c0.h7_0 hpre hf hef hs hes hTH hM hnoise' h555
    (stepK i_4)

/-- **The decoder `scope_98` and the common target**: the output is the CRT term for prime `i_4`
of `β A'₀ + A'₁ - x G'_col + E`. -/
theorem decoder98_v {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 i_2 i_3 i_4 : Nat}
    (ctx : scope_98.Ctx backend hashModel params i_0 i_1 i_2 i_3 i_4) {outputs : ExactMatrix modulus_0 8 1 1}
    (hbody : scope_98.body backend hashModel params i_0 i_1 i_2 i_3 i_4 ctx.inputs outputs ctx.witness)
    (hi3 : i_3 < 25) (hi4 : i_4 < 5) {β : ExactPoly modulus_0 8} {x : ErrorPoly 8} {E : ErrorMatrix 8 1 1}
    (h : TermOf (stepPrime i_4) (stepK i_4) (scope_98.w_556_0 ctx)
      (β • rowOf (scope_98.w_11_0 ctx) 0 + rowOf (scope_98.w_11_0 ctx) 1 -
        reducePoly modulus_0 8 (((stepk i_4 : Int) : ErrorPoly 8) * x) • colOf (scope_98.w_18_0 ctx) ⟨i_3, hi3⟩ +
        reduceMatrix modulus_0 8 1 1 E)) :
    TermOf (stepPrime i_4) (stepK i_4) (scope_98.w_556_0 ctx)
      (β • rowOf (scope_98.w_11_0 ctx) 0 + rowOf (scope_98.w_11_0 ctx) 1 -
        reducePoly modulus_0 8 x • colOf (scope_98.w_18_0 ctx) ⟨i_3, hi3⟩ +
        reduceMatrix modulus_0 8 1 1 E) := by
  obtain ⟨hR, hQq, hq, hodd, -, hk1, -⟩ := step_consts hi4
  have hqR : stepPrime i_4 ∣ modulus_0 := ⟨stepQq i_4, by rw [hR, Nat.mul_comm]⟩
  exact termOf_congr h (residue_k_one hq (by norm_num [modulus_0]) hqR hk1 _ _ _ _)
/-- **The decoder `scope_99` for column `i_3` and prime `i_4`**: its output is the CRT term of
`β A'₀ + A'₁ - (k x) G'_col + E` for the forms of its summands. -/
theorem decoder99 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 i_2 i_3 i_4 : Nat}
    (ctx : scope_99.Ctx backend hashModel params i_0 i_1 i_2 i_3 i_4) {outputs : ExactMatrix modulus_0 8 1 1}
    (hbody : scope_99.body backend hashModel params i_0 i_1 i_2 i_3 i_4 ctx.inputs outputs ctx.witness)
    (hi3 : i_3 < 25) (hi4 : i_4 < 5)
    {L : MxxRuntime.RegularLayout modulus_0} (hL : backend.regularLayout modulus_0 8 = some L)
    (hLx : L.droppedModuli = 0)
    {s β : ExactPoly modulus_0 8} {x : ErrorPoly 8}
    {Kg K₁ Kx : Fin 2 → ExactMatrix modulus_0 8 1 25}
    {eg e₁ ex : ErrorMatrix 8 1 25} {Beg Be1 Bex : Nat}
    (heg : CoeffBound eg Beg) (he1 : CoeffBound e₁ Be1) (hex : CoeffBound ex Bex)
    (hg : scope_99.w_8_0 ctx = maskPart s Kg - β • scope_99.w_17_0 ctx + reduceMatrix modulus_0 8 1 25 eg)
    (hc₁ : scope_99.w_9_0 ctx = maskPart s K₁ - scope_99.w_17_0 ctx + reduceMatrix modulus_0 8 1 25 e₁)
    (hcx : scope_99.w_16_0 ctx = maskPart s Kx - reducePoly modulus_0 8 x • scope_99.w_18_0 ctx +
      reduceMatrix modulus_0 8 1 25 ex)
    {Bk : Fin 2 → ExactMatrix modulus_0 8 1 54} {eb : ErrorMatrix 8 1 54} {Beb : Nat}
    (hb : scope_99.w_0_0 ctx = maskPart s Bk + reduceMatrix modulus_0 8 1 54 eb) (heb : CoeffBound eb Beb)
    {Pd : ErrorMatrix 8 54 1} {BP : Nat}
    (hP : scope_99.w_5_0 ctx = reduceMatrix modulus_0 8 54 1 Pd) (hPd : CoeffBound Pd BP)
    {Kf Ks : Fin 2 → ExactMatrix modulus_0 8 1 1}
    (hpre : ∀ k', Bk k' * scope_99.w_5_0 ctx =
      (Kg k' * topRows (scope_99.w_14_0 ctx) + K₁ k' * bottomRows (scope_99.w_14_0 ctx) -
        Kx k' * scope_99.w_24_0 ctx) + Kf k' + Ks k')
    {E ef : ErrorMatrix 8 1 1} {Bf : Nat}
    (hf : scope_99.w_326_0 ctx = maskPart s Kf -
      (((stepQq i_4 : Nat) : Int) : ExactPoly modulus_0 8) • reduceMatrix modulus_0 8 1 1 E +
      reduceMatrix modulus_0 8 1 1 ef) (hef : CoeffBound ef Bf)
    {Tsm : ExactMatrix modulus_0 8 1 1} {es : ErrorMatrix 8 1 1} {Bs : Nat}
    (hs : scope_99.w_550_0 ctx = maskPart s Ks - Tsm + reduceMatrix modulus_0 8 1 1 es)
    (hes : CoeffBound es Bs)
    {M : ErrorMatrix 8 1 1} {BM : Nat} (hTH : Tsm - scope_99.w_553_0 ctx = reduceMatrix modulus_0 8 1 1 M)
    (hM : CoeffBound M BM)
    (hnoise : 2 * (54 * 8 * Beb * BP + (25 * 8 * Beg * 2048 + 25 * 8 * Be1 * 2048 + 25 * 8 * Bex * 2048) +
      Bf + Bs + BM) < stepQq i_4) :
    TermOf (stepPrime i_4) (stepK i_4) (scope_99.w_556_0 ctx)
      (β • rowOf (scope_99.w_11_0 ctx) 0 + rowOf (scope_99.w_11_0 ctx) 1 -
        reducePoly modulus_0 8 (((stepk i_4 : Int) : ErrorPoly 8) * x) • colOf (scope_99.w_18_0 ctx) ⟨i_3, hi3⟩ +
        reduceMatrix modulus_0 8 1 1 E) := by
  have F := scope_99.facts ctx hbody
  obtain ⟨hR, hQq, hq, hodd, hk, -, hQqI⟩ := step_consts hi4
  obtain ⟨DI, hDI, hDb⟩ := F.c0.h14_0.2.2.2
  obtain ⟨YI, hYI, hYb⟩ := F.c0.h24_0.2.2.2
  have h555 := F.c37.h555_0
  rw [← hQqI] at h555
  have h12 : scope_99.w_12_0 ctx = matrixScale ((stepQq i_4 : Nat) : Int) (scope_99.w_11_0 ctx) := by
    rw [hQqI]; rfl
  have h21 : scope_99.w_21_0 ctx = matrixScale (stepK i_4) (matrixScale (stepS9 i_4) (scope_99.w_19_0 ctx)) := rfl
  have hnoise' : 2 * (54 * 8 * Beb * BP + (25 * 8 * Beg * 2048 + 25 * 8 * Be1 * 2048 + 25 * 8 * Bex * 2048) +
      Bf + Bs + BM) < stepQq i_4 := hnoise
  exact prime_term_round (by norm_num) hR hQq hq hodd (by rw [hR]; nlinarith) L hL hLx F.c0.h17_0 F.c0.h18_0
    F.c0.h19_0 hk h21 hi3 F.c0.h22_0 F.c0.h23_0 F.c0.h24_0 hYI hYb h12 F.c0.h13_0 F.c0.h14_0 hDI hDb
    F.c0.h10_0 heg he1 hex hg hc₁ hcx hb heb hP hPd F.c0.h7_0 hpre hf hef hs hes hTH hM hnoise' h555
    (stepK i_4)

/-- **The decoder `scope_99` and the common target**: the output is the CRT term for prime `i_4`
of `β A'₀ + A'₁ - x G'_col + E`. -/
theorem decoder99_v {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 i_2 i_3 i_4 : Nat}
    (ctx : scope_99.Ctx backend hashModel params i_0 i_1 i_2 i_3 i_4) {outputs : ExactMatrix modulus_0 8 1 1}
    (hbody : scope_99.body backend hashModel params i_0 i_1 i_2 i_3 i_4 ctx.inputs outputs ctx.witness)
    (hi3 : i_3 < 25) (hi4 : i_4 < 5) {β : ExactPoly modulus_0 8} {x : ErrorPoly 8} {E : ErrorMatrix 8 1 1}
    (h : TermOf (stepPrime i_4) (stepK i_4) (scope_99.w_556_0 ctx)
      (β • rowOf (scope_99.w_11_0 ctx) 0 + rowOf (scope_99.w_11_0 ctx) 1 -
        reducePoly modulus_0 8 (((stepk i_4 : Int) : ErrorPoly 8) * x) • colOf (scope_99.w_18_0 ctx) ⟨i_3, hi3⟩ +
        reduceMatrix modulus_0 8 1 1 E)) :
    TermOf (stepPrime i_4) (stepK i_4) (scope_99.w_556_0 ctx)
      (β • rowOf (scope_99.w_11_0 ctx) 0 + rowOf (scope_99.w_11_0 ctx) 1 -
        reducePoly modulus_0 8 x • colOf (scope_99.w_18_0 ctx) ⟨i_3, hi3⟩ +
        reduceMatrix modulus_0 8 1 1 E) := by
  obtain ⟨hR, hQq, hq, hodd, -, hk1, -⟩ := step_consts hi4
  have hqR : stepPrime i_4 ∣ modulus_0 := ⟨stepQq i_4, by rw [hR, Nat.mul_comm]⟩
  exact termOf_congr h (residue_k_one hq (by norm_num [modulus_0]) hqR hk1 _ _ _ _)
/-- **The decoder `scope_100` for column `i_3` and prime `i_4`**: its output is the CRT term of
`β A'₀ + A'₁ - (k x) G'_col + E` for the forms of its summands. -/
theorem decoder100 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 i_2 i_3 i_4 : Nat}
    (ctx : scope_100.Ctx backend hashModel params i_0 i_1 i_2 i_3 i_4) {outputs : ExactMatrix modulus_0 8 1 1}
    (hbody : scope_100.body backend hashModel params i_0 i_1 i_2 i_3 i_4 ctx.inputs outputs ctx.witness)
    (hi3 : i_3 < 25) (hi4 : i_4 < 5)
    {L : MxxRuntime.RegularLayout modulus_0} (hL : backend.regularLayout modulus_0 8 = some L)
    (hLx : L.droppedModuli = 0)
    {s β : ExactPoly modulus_0 8} {x : ErrorPoly 8}
    {Kg K₁ Kx : Fin 2 → ExactMatrix modulus_0 8 1 25}
    {eg e₁ ex : ErrorMatrix 8 1 25} {Beg Be1 Bex : Nat}
    (heg : CoeffBound eg Beg) (he1 : CoeffBound e₁ Be1) (hex : CoeffBound ex Bex)
    (hg : scope_100.w_8_0 ctx = maskPart s Kg - β • scope_100.w_17_0 ctx + reduceMatrix modulus_0 8 1 25 eg)
    (hc₁ : scope_100.w_9_0 ctx = maskPart s K₁ - scope_100.w_17_0 ctx + reduceMatrix modulus_0 8 1 25 e₁)
    (hcx : scope_100.w_16_0 ctx = maskPart s Kx - reducePoly modulus_0 8 x • scope_100.w_18_0 ctx +
      reduceMatrix modulus_0 8 1 25 ex)
    {Bk : Fin 2 → ExactMatrix modulus_0 8 1 54} {eb : ErrorMatrix 8 1 54} {Beb : Nat}
    (hb : scope_100.w_0_0 ctx = maskPart s Bk + reduceMatrix modulus_0 8 1 54 eb) (heb : CoeffBound eb Beb)
    {Pd : ErrorMatrix 8 54 1} {BP : Nat}
    (hP : scope_100.w_5_0 ctx = reduceMatrix modulus_0 8 54 1 Pd) (hPd : CoeffBound Pd BP)
    {Kf Ks : Fin 2 → ExactMatrix modulus_0 8 1 1}
    (hpre : ∀ k', Bk k' * scope_100.w_5_0 ctx =
      (Kg k' * topRows (scope_100.w_14_0 ctx) + K₁ k' * bottomRows (scope_100.w_14_0 ctx) -
        Kx k' * scope_100.w_24_0 ctx) + Kf k' + Ks k')
    {E ef : ErrorMatrix 8 1 1} {Bf : Nat}
    (hf : scope_100.w_326_0 ctx = maskPart s Kf -
      (((stepQq i_4 : Nat) : Int) : ExactPoly modulus_0 8) • reduceMatrix modulus_0 8 1 1 E +
      reduceMatrix modulus_0 8 1 1 ef) (hef : CoeffBound ef Bf)
    {Tsm : ExactMatrix modulus_0 8 1 1} {es : ErrorMatrix 8 1 1} {Bs : Nat}
    (hs : scope_100.w_550_0 ctx = maskPart s Ks - Tsm + reduceMatrix modulus_0 8 1 1 es)
    (hes : CoeffBound es Bs)
    {M : ErrorMatrix 8 1 1} {BM : Nat} (hTH : Tsm - scope_100.w_553_0 ctx = reduceMatrix modulus_0 8 1 1 M)
    (hM : CoeffBound M BM)
    (hnoise : 2 * (54 * 8 * Beb * BP + (25 * 8 * Beg * 2048 + 25 * 8 * Be1 * 2048 + 25 * 8 * Bex * 2048) +
      Bf + Bs + BM) < stepQq i_4) :
    TermOf (stepPrime i_4) (stepK i_4) (scope_100.w_556_0 ctx)
      (β • rowOf (scope_100.w_11_0 ctx) 0 + rowOf (scope_100.w_11_0 ctx) 1 -
        reducePoly modulus_0 8 (((stepk i_4 : Int) : ErrorPoly 8) * x) • colOf (scope_100.w_18_0 ctx) ⟨i_3, hi3⟩ +
        reduceMatrix modulus_0 8 1 1 E) := by
  have F := scope_100.facts ctx hbody
  obtain ⟨hR, hQq, hq, hodd, hk, -, hQqI⟩ := step_consts hi4
  obtain ⟨DI, hDI, hDb⟩ := F.c0.h14_0.2.2.2
  obtain ⟨YI, hYI, hYb⟩ := F.c0.h24_0.2.2.2
  have h555 := F.c37.h555_0
  rw [← hQqI] at h555
  have h12 : scope_100.w_12_0 ctx = matrixScale ((stepQq i_4 : Nat) : Int) (scope_100.w_11_0 ctx) := by
    rw [hQqI]; rfl
  have h21 : scope_100.w_21_0 ctx = matrixScale (stepK i_4) (matrixScale (stepS9 i_4) (scope_100.w_19_0 ctx)) := rfl
  have hnoise' : 2 * (54 * 8 * Beb * BP + (25 * 8 * Beg * 2048 + 25 * 8 * Be1 * 2048 + 25 * 8 * Bex * 2048) +
      Bf + Bs + BM) < stepQq i_4 := hnoise
  exact prime_term_round (by norm_num) hR hQq hq hodd (by rw [hR]; nlinarith) L hL hLx F.c0.h17_0 F.c0.h18_0
    F.c0.h19_0 hk h21 hi3 F.c0.h22_0 F.c0.h23_0 F.c0.h24_0 hYI hYb h12 F.c0.h13_0 F.c0.h14_0 hDI hDb
    F.c0.h10_0 heg he1 hex hg hc₁ hcx hb heb hP hPd F.c0.h7_0 hpre hf hef hs hes hTH hM hnoise' h555
    (stepK i_4)

/-- **The decoder `scope_100` and the common target**: the output is the CRT term for prime `i_4`
of `β A'₀ + A'₁ - x G'_col + E`. -/
theorem decoder100_v {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 i_2 i_3 i_4 : Nat}
    (ctx : scope_100.Ctx backend hashModel params i_0 i_1 i_2 i_3 i_4) {outputs : ExactMatrix modulus_0 8 1 1}
    (hbody : scope_100.body backend hashModel params i_0 i_1 i_2 i_3 i_4 ctx.inputs outputs ctx.witness)
    (hi3 : i_3 < 25) (hi4 : i_4 < 5) {β : ExactPoly modulus_0 8} {x : ErrorPoly 8} {E : ErrorMatrix 8 1 1}
    (h : TermOf (stepPrime i_4) (stepK i_4) (scope_100.w_556_0 ctx)
      (β • rowOf (scope_100.w_11_0 ctx) 0 + rowOf (scope_100.w_11_0 ctx) 1 -
        reducePoly modulus_0 8 (((stepk i_4 : Int) : ErrorPoly 8) * x) • colOf (scope_100.w_18_0 ctx) ⟨i_3, hi3⟩ +
        reduceMatrix modulus_0 8 1 1 E)) :
    TermOf (stepPrime i_4) (stepK i_4) (scope_100.w_556_0 ctx)
      (β • rowOf (scope_100.w_11_0 ctx) 0 + rowOf (scope_100.w_11_0 ctx) 1 -
        reducePoly modulus_0 8 x • colOf (scope_100.w_18_0 ctx) ⟨i_3, hi3⟩ +
        reduceMatrix modulus_0 8 1 1 E) := by
  obtain ⟨hR, hQq, hq, hodd, -, hk1, -⟩ := step_consts hi4
  have hqR : stepPrime i_4 ∣ modulus_0 := ⟨stepQq i_4, by rw [hR, Nat.mul_comm]⟩
  exact termOf_congr h (residue_k_one hq (by norm_num [modulus_0]) hqR hk1 _ _ _ _)
/-- **The decoder `scope_103` for column `i_3` and prime `i_4`**: its output is the CRT term of
`β A'₀ + A'₁ - (k x) G'_col + E` for the forms of its summands. -/
theorem decoder103 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 i_2 i_3 i_4 : Nat}
    (ctx : scope_103.Ctx backend hashModel params i_0 i_1 i_2 i_3 i_4) {outputs : ExactMatrix modulus_0 8 1 1}
    (hbody : scope_103.body backend hashModel params i_0 i_1 i_2 i_3 i_4 ctx.inputs outputs ctx.witness)
    (hi3 : i_3 < 25) (hi4 : i_4 < 5)
    {L : MxxRuntime.RegularLayout modulus_0} (hL : backend.regularLayout modulus_0 8 = some L)
    (hLx : L.droppedModuli = 0)
    {s β : ExactPoly modulus_0 8} {x : ErrorPoly 8}
    {Kg K₁ Kx : Fin 2 → ExactMatrix modulus_0 8 1 25}
    {eg e₁ ex : ErrorMatrix 8 1 25} {Beg Be1 Bex : Nat}
    (heg : CoeffBound eg Beg) (he1 : CoeffBound e₁ Be1) (hex : CoeffBound ex Bex)
    (hg : scope_103.w_8_0 ctx = maskPart s Kg - β • scope_103.w_17_0 ctx + reduceMatrix modulus_0 8 1 25 eg)
    (hc₁ : scope_103.w_9_0 ctx = maskPart s K₁ - scope_103.w_17_0 ctx + reduceMatrix modulus_0 8 1 25 e₁)
    (hcx : scope_103.w_16_0 ctx = maskPart s Kx - reducePoly modulus_0 8 x • scope_103.w_18_0 ctx +
      reduceMatrix modulus_0 8 1 25 ex)
    {Bk : Fin 2 → ExactMatrix modulus_0 8 1 54} {eb : ErrorMatrix 8 1 54} {Beb : Nat}
    (hb : scope_103.w_0_0 ctx = maskPart s Bk + reduceMatrix modulus_0 8 1 54 eb) (heb : CoeffBound eb Beb)
    {Pd : ErrorMatrix 8 54 1} {BP : Nat}
    (hP : scope_103.w_5_0 ctx = reduceMatrix modulus_0 8 54 1 Pd) (hPd : CoeffBound Pd BP)
    {Kf Ks : Fin 2 → ExactMatrix modulus_0 8 1 1}
    (hpre : ∀ k', Bk k' * scope_103.w_5_0 ctx =
      (Kg k' * topRows (scope_103.w_14_0 ctx) + K₁ k' * bottomRows (scope_103.w_14_0 ctx) -
        Kx k' * scope_103.w_24_0 ctx) + Kf k' + Ks k')
    {E ef : ErrorMatrix 8 1 1} {Bf : Nat}
    (hf : scope_103.w_326_0 ctx = maskPart s Kf -
      (((stepQq i_4 : Nat) : Int) : ExactPoly modulus_0 8) • reduceMatrix modulus_0 8 1 1 E +
      reduceMatrix modulus_0 8 1 1 ef) (hef : CoeffBound ef Bf)
    {Tsm : ExactMatrix modulus_0 8 1 1} {es : ErrorMatrix 8 1 1} {Bs : Nat}
    (hs : scope_103.w_550_0 ctx = maskPart s Ks - Tsm + reduceMatrix modulus_0 8 1 1 es)
    (hes : CoeffBound es Bs)
    {M : ErrorMatrix 8 1 1} {BM : Nat} (hTH : Tsm - scope_103.w_553_0 ctx = reduceMatrix modulus_0 8 1 1 M)
    (hM : CoeffBound M BM)
    (hnoise : 2 * (54 * 8 * Beb * BP + (25 * 8 * Beg * 2048 + 25 * 8 * Be1 * 2048 + 25 * 8 * Bex * 2048) +
      Bf + Bs + BM) < stepQq i_4) :
    TermOf (stepPrime i_4) (stepK i_4) (scope_103.w_556_0 ctx)
      (β • rowOf (scope_103.w_11_0 ctx) 0 + rowOf (scope_103.w_11_0 ctx) 1 -
        reducePoly modulus_0 8 (((stepk i_4 : Int) : ErrorPoly 8) * x) • colOf (scope_103.w_18_0 ctx) ⟨i_3, hi3⟩ +
        reduceMatrix modulus_0 8 1 1 E) := by
  have F := scope_103.facts ctx hbody
  obtain ⟨hR, hQq, hq, hodd, hk, -, hQqI⟩ := step_consts hi4
  obtain ⟨DI, hDI, hDb⟩ := F.c0.h14_0.2.2.2
  obtain ⟨YI, hYI, hYb⟩ := F.c0.h24_0.2.2.2
  have h555 := F.c37.h555_0
  rw [← hQqI] at h555
  have h12 : scope_103.w_12_0 ctx = matrixScale ((stepQq i_4 : Nat) : Int) (scope_103.w_11_0 ctx) := by
    rw [hQqI]; rfl
  have h21 : scope_103.w_21_0 ctx = matrixScale (stepK i_4) (matrixScale (stepS9 i_4) (scope_103.w_19_0 ctx)) := rfl
  have hnoise' : 2 * (54 * 8 * Beb * BP + (25 * 8 * Beg * 2048 + 25 * 8 * Be1 * 2048 + 25 * 8 * Bex * 2048) +
      Bf + Bs + BM) < stepQq i_4 := hnoise
  exact prime_term_round (by norm_num) hR hQq hq hodd (by rw [hR]; nlinarith) L hL hLx F.c0.h17_0 F.c0.h18_0
    F.c0.h19_0 hk h21 hi3 F.c0.h22_0 F.c0.h23_0 F.c0.h24_0 hYI hYb h12 F.c0.h13_0 F.c0.h14_0 hDI hDb
    F.c0.h10_0 heg he1 hex hg hc₁ hcx hb heb hP hPd F.c0.h7_0 hpre hf hef hs hes hTH hM hnoise' h555
    (stepK i_4)

/-- **The decoder `scope_103` and the common target**: the output is the CRT term for prime `i_4`
of `β A'₀ + A'₁ - x G'_col + E`. -/
theorem decoder103_v {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 i_2 i_3 i_4 : Nat}
    (ctx : scope_103.Ctx backend hashModel params i_0 i_1 i_2 i_3 i_4) {outputs : ExactMatrix modulus_0 8 1 1}
    (hbody : scope_103.body backend hashModel params i_0 i_1 i_2 i_3 i_4 ctx.inputs outputs ctx.witness)
    (hi3 : i_3 < 25) (hi4 : i_4 < 5) {β : ExactPoly modulus_0 8} {x : ErrorPoly 8} {E : ErrorMatrix 8 1 1}
    (h : TermOf (stepPrime i_4) (stepK i_4) (scope_103.w_556_0 ctx)
      (β • rowOf (scope_103.w_11_0 ctx) 0 + rowOf (scope_103.w_11_0 ctx) 1 -
        reducePoly modulus_0 8 (((stepk i_4 : Int) : ErrorPoly 8) * x) • colOf (scope_103.w_18_0 ctx) ⟨i_3, hi3⟩ +
        reduceMatrix modulus_0 8 1 1 E)) :
    TermOf (stepPrime i_4) (stepK i_4) (scope_103.w_556_0 ctx)
      (β • rowOf (scope_103.w_11_0 ctx) 0 + rowOf (scope_103.w_11_0 ctx) 1 -
        reducePoly modulus_0 8 x • colOf (scope_103.w_18_0 ctx) ⟨i_3, hi3⟩ +
        reduceMatrix modulus_0 8 1 1 E) := by
  obtain ⟨hR, hQq, hq, hodd, -, hk1, -⟩ := step_consts hi4
  have hqR : stepPrime i_4 ∣ modulus_0 := ⟨stepQq i_4, by rw [hR, Nat.mul_comm]⟩
  exact termOf_congr h (residue_k_one hq (by norm_num [modulus_0]) hqR hk1 _ _ _ _)
/-- **The decoder `scope_104` for column `i_3` and prime `i_4`**: its output is the CRT term of
`β A'₀ + A'₁ - (k x) G'_col + E` for the forms of its summands. -/
theorem decoder104 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 i_2 i_3 i_4 : Nat}
    (ctx : scope_104.Ctx backend hashModel params i_0 i_1 i_2 i_3 i_4) {outputs : ExactMatrix modulus_0 8 1 1}
    (hbody : scope_104.body backend hashModel params i_0 i_1 i_2 i_3 i_4 ctx.inputs outputs ctx.witness)
    (hi3 : i_3 < 25) (hi4 : i_4 < 5)
    {L : MxxRuntime.RegularLayout modulus_0} (hL : backend.regularLayout modulus_0 8 = some L)
    (hLx : L.droppedModuli = 0)
    {s β : ExactPoly modulus_0 8} {x : ErrorPoly 8}
    {Kg K₁ Kx : Fin 2 → ExactMatrix modulus_0 8 1 25}
    {eg e₁ ex : ErrorMatrix 8 1 25} {Beg Be1 Bex : Nat}
    (heg : CoeffBound eg Beg) (he1 : CoeffBound e₁ Be1) (hex : CoeffBound ex Bex)
    (hg : scope_104.w_8_0 ctx = maskPart s Kg - β • scope_104.w_17_0 ctx + reduceMatrix modulus_0 8 1 25 eg)
    (hc₁ : scope_104.w_9_0 ctx = maskPart s K₁ - scope_104.w_17_0 ctx + reduceMatrix modulus_0 8 1 25 e₁)
    (hcx : scope_104.w_16_0 ctx = maskPart s Kx - reducePoly modulus_0 8 x • scope_104.w_18_0 ctx +
      reduceMatrix modulus_0 8 1 25 ex)
    {Bk : Fin 2 → ExactMatrix modulus_0 8 1 54} {eb : ErrorMatrix 8 1 54} {Beb : Nat}
    (hb : scope_104.w_0_0 ctx = maskPart s Bk + reduceMatrix modulus_0 8 1 54 eb) (heb : CoeffBound eb Beb)
    {Pd : ErrorMatrix 8 54 1} {BP : Nat}
    (hP : scope_104.w_5_0 ctx = reduceMatrix modulus_0 8 54 1 Pd) (hPd : CoeffBound Pd BP)
    {Kf Ks : Fin 2 → ExactMatrix modulus_0 8 1 1}
    (hpre : ∀ k', Bk k' * scope_104.w_5_0 ctx =
      (Kg k' * topRows (scope_104.w_14_0 ctx) + K₁ k' * bottomRows (scope_104.w_14_0 ctx) -
        Kx k' * scope_104.w_24_0 ctx) + Kf k' + Ks k')
    {E ef : ErrorMatrix 8 1 1} {Bf : Nat}
    (hf : scope_104.w_326_0 ctx = maskPart s Kf -
      (((stepQq i_4 : Nat) : Int) : ExactPoly modulus_0 8) • reduceMatrix modulus_0 8 1 1 E +
      reduceMatrix modulus_0 8 1 1 ef) (hef : CoeffBound ef Bf)
    {Tsm : ExactMatrix modulus_0 8 1 1} {es : ErrorMatrix 8 1 1} {Bs : Nat}
    (hs : scope_104.w_550_0 ctx = maskPart s Ks - Tsm + reduceMatrix modulus_0 8 1 1 es)
    (hes : CoeffBound es Bs)
    {M : ErrorMatrix 8 1 1} {BM : Nat} (hTH : Tsm - scope_104.w_553_0 ctx = reduceMatrix modulus_0 8 1 1 M)
    (hM : CoeffBound M BM)
    (hnoise : 2 * (54 * 8 * Beb * BP + (25 * 8 * Beg * 2048 + 25 * 8 * Be1 * 2048 + 25 * 8 * Bex * 2048) +
      Bf + Bs + BM) < stepQq i_4) :
    TermOf (stepPrime i_4) (stepK i_4) (scope_104.w_556_0 ctx)
      (β • rowOf (scope_104.w_11_0 ctx) 0 + rowOf (scope_104.w_11_0 ctx) 1 -
        reducePoly modulus_0 8 (((stepk i_4 : Int) : ErrorPoly 8) * x) • colOf (scope_104.w_18_0 ctx) ⟨i_3, hi3⟩ +
        reduceMatrix modulus_0 8 1 1 E) := by
  have F := scope_104.facts ctx hbody
  obtain ⟨hR, hQq, hq, hodd, hk, -, hQqI⟩ := step_consts hi4
  obtain ⟨DI, hDI, hDb⟩ := F.c0.h14_0.2.2.2
  obtain ⟨YI, hYI, hYb⟩ := F.c0.h24_0.2.2.2
  have h555 := F.c37.h555_0
  rw [← hQqI] at h555
  have h12 : scope_104.w_12_0 ctx = matrixScale ((stepQq i_4 : Nat) : Int) (scope_104.w_11_0 ctx) := by
    rw [hQqI]; rfl
  have h21 : scope_104.w_21_0 ctx = matrixScale (stepK i_4) (matrixScale (stepS9 i_4) (scope_104.w_19_0 ctx)) := rfl
  have hnoise' : 2 * (54 * 8 * Beb * BP + (25 * 8 * Beg * 2048 + 25 * 8 * Be1 * 2048 + 25 * 8 * Bex * 2048) +
      Bf + Bs + BM) < stepQq i_4 := hnoise
  exact prime_term_round (by norm_num) hR hQq hq hodd (by rw [hR]; nlinarith) L hL hLx F.c0.h17_0 F.c0.h18_0
    F.c0.h19_0 hk h21 hi3 F.c0.h22_0 F.c0.h23_0 F.c0.h24_0 hYI hYb h12 F.c0.h13_0 F.c0.h14_0 hDI hDb
    F.c0.h10_0 heg he1 hex hg hc₁ hcx hb heb hP hPd F.c0.h7_0 hpre hf hef hs hes hTH hM hnoise' h555
    (stepK i_4)

/-- **The decoder `scope_104` and the common target**: the output is the CRT term for prime `i_4`
of `β A'₀ + A'₁ - x G'_col + E`. -/
theorem decoder104_v {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 i_2 i_3 i_4 : Nat}
    (ctx : scope_104.Ctx backend hashModel params i_0 i_1 i_2 i_3 i_4) {outputs : ExactMatrix modulus_0 8 1 1}
    (hbody : scope_104.body backend hashModel params i_0 i_1 i_2 i_3 i_4 ctx.inputs outputs ctx.witness)
    (hi3 : i_3 < 25) (hi4 : i_4 < 5) {β : ExactPoly modulus_0 8} {x : ErrorPoly 8} {E : ErrorMatrix 8 1 1}
    (h : TermOf (stepPrime i_4) (stepK i_4) (scope_104.w_556_0 ctx)
      (β • rowOf (scope_104.w_11_0 ctx) 0 + rowOf (scope_104.w_11_0 ctx) 1 -
        reducePoly modulus_0 8 (((stepk i_4 : Int) : ErrorPoly 8) * x) • colOf (scope_104.w_18_0 ctx) ⟨i_3, hi3⟩ +
        reduceMatrix modulus_0 8 1 1 E)) :
    TermOf (stepPrime i_4) (stepK i_4) (scope_104.w_556_0 ctx)
      (β • rowOf (scope_104.w_11_0 ctx) 0 + rowOf (scope_104.w_11_0 ctx) 1 -
        reducePoly modulus_0 8 x • colOf (scope_104.w_18_0 ctx) ⟨i_3, hi3⟩ +
        reduceMatrix modulus_0 8 1 1 E) := by
  obtain ⟨hR, hQq, hq, hodd, -, hk1, -⟩ := step_consts hi4
  have hqR : stepPrime i_4 ∣ modulus_0 := ⟨stepQq i_4, by rw [hR, Nat.mul_comm]⟩
  exact termOf_congr h (residue_k_one hq (by norm_num [modulus_0]) hqR hk1 _ _ _ _)
/-- **The decoder `scope_353` for column `i_1` and prime `i_2`**: its output is the CRT term of
`β A'₀ + A'₁ - (k x) G'_col + E` for the forms of its summands. -/
theorem decoder353 {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 i_2 : Nat}
    (ctx : scope_353.Ctx backend hashModel params i_0 i_1 i_2) {outputs : ExactMatrix modulus_0 8 1 1}
    (hbody : scope_353.body backend hashModel params i_0 i_1 i_2 ctx.inputs outputs ctx.witness)
    (hi3 : i_1 % 25 < 25) (hi4 : i_2 < 5)
    {L : MxxRuntime.RegularLayout modulus_0} (hL : backend.regularLayout modulus_0 8 = some L)
    (hLx : L.droppedModuli = 0)
    {s β : ExactPoly modulus_0 8} {x : ErrorPoly 8}
    {Kg K₁ Kx : Fin 2 → ExactMatrix modulus_0 8 1 25}
    {eg e₁ ex : ErrorMatrix 8 1 25} {Beg Be1 Bex : Nat}
    (heg : CoeffBound eg Beg) (he1 : CoeffBound e₁ Be1) (hex : CoeffBound ex Bex)
    (hg : scope_353.w_8_0 ctx = maskPart s Kg - β • scope_353.w_17_0 ctx + reduceMatrix modulus_0 8 1 25 eg)
    (hc₁ : scope_353.w_9_0 ctx = maskPart s K₁ - scope_353.w_17_0 ctx + reduceMatrix modulus_0 8 1 25 e₁)
    (hcx : scope_353.w_16_0 ctx = maskPart s Kx - reducePoly modulus_0 8 x • scope_353.w_18_0 ctx +
      reduceMatrix modulus_0 8 1 25 ex)
    {Bk : Fin 2 → ExactMatrix modulus_0 8 1 54} {eb : ErrorMatrix 8 1 54} {Beb : Nat}
    (hb : scope_353.w_0_0 ctx = maskPart s Bk + reduceMatrix modulus_0 8 1 54 eb) (heb : CoeffBound eb Beb)
    {Pd : ErrorMatrix 8 54 1} {BP : Nat}
    (hP : scope_353.w_5_0 ctx = reduceMatrix modulus_0 8 54 1 Pd) (hPd : CoeffBound Pd BP)
    {Kf Ks : Fin 2 → ExactMatrix modulus_0 8 1 1}
    (hpre : ∀ k', Bk k' * scope_353.w_5_0 ctx =
      (Kg k' * topRows (scope_353.w_14_0 ctx) + K₁ k' * bottomRows (scope_353.w_14_0 ctx) -
        Kx k' * scope_353.w_24_0 ctx) + Kf k' + Ks k')
    {E ef : ErrorMatrix 8 1 1} {Bf : Nat}
    (hf : scope_353.w_326_0 ctx = maskPart s Kf -
      (((stepQq i_2 : Nat) : Int) : ExactPoly modulus_0 8) • reduceMatrix modulus_0 8 1 1 E +
      reduceMatrix modulus_0 8 1 1 ef) (hef : CoeffBound ef Bf)
    {Tsm : ExactMatrix modulus_0 8 1 1} {es : ErrorMatrix 8 1 1} {Bs : Nat}
    (hs : scope_353.w_550_0 ctx = maskPart s Ks - Tsm + reduceMatrix modulus_0 8 1 1 es)
    (hes : CoeffBound es Bs)
    {M : ErrorMatrix 8 1 1} {BM : Nat} (hTH : Tsm - scope_353.w_553_0 ctx = reduceMatrix modulus_0 8 1 1 M)
    (hM : CoeffBound M BM)
    (hnoise : 2 * (54 * 8 * Beb * BP + (25 * 8 * Beg * 2048 + 25 * 8 * Be1 * 2048 + 25 * 8 * Bex * 2048) +
      Bf + Bs + BM) < stepQq i_2) :
    TermOf (stepPrime i_2) (stepK i_2) (scope_353.w_556_0 ctx)
      (β • rowOf (scope_353.w_11_0 ctx) 0 + rowOf (scope_353.w_11_0 ctx) 1 -
        reducePoly modulus_0 8 (((stepk i_2 : Int) : ErrorPoly 8) * x) • colOf (scope_353.w_18_0 ctx) ⟨i_1 % 25, hi3⟩ +
        reduceMatrix modulus_0 8 1 1 E) := by
  have F := scope_353.facts ctx hbody
  obtain ⟨hR, hQq, hq, hodd, hk, -, hQqI⟩ := step_consts hi4
  obtain ⟨DI, hDI, hDb⟩ := F.c0.h14_0.2.2.2
  obtain ⟨YI, hYI, hYb⟩ := F.c0.h24_0.2.2.2
  have h22 := F.c0.h22_0
  rw [show Int.fmod (Int.ofNat i_1) 25 = ((i_1 % 25 : Nat) : Int) by
    rw [Int.fmod_eq_emod_of_nonneg _ (by norm_num)]; push_cast; rfl] at h22
  have h555 := F.c37.h555_0
  rw [← hQqI] at h555
  have h12 : scope_353.w_12_0 ctx = matrixScale ((stepQq i_2 : Nat) : Int) (scope_353.w_11_0 ctx) := by
    rw [hQqI]; rfl
  have h21 : scope_353.w_21_0 ctx = matrixScale (stepK i_2) (matrixScale (stepS9 i_2) (scope_353.w_19_0 ctx)) := rfl
  have hnoise' : 2 * (54 * 8 * Beb * BP + (25 * 8 * Beg * 2048 + 25 * 8 * Be1 * 2048 + 25 * 8 * Bex * 2048) +
      Bf + Bs + BM) < stepQq i_2 := hnoise
  exact prime_term_round (by norm_num) hR hQq hq hodd (by rw [hR]; nlinarith) L hL hLx F.c0.h17_0 F.c0.h18_0
    F.c0.h19_0 hk h21 hi3 h22 F.c0.h23_0 F.c0.h24_0 hYI hYb h12 F.c0.h13_0 F.c0.h14_0 hDI hDb
    F.c0.h10_0 heg he1 hex hg hc₁ hcx hb heb hP hPd F.c0.h7_0 hpre hf hef hs hes hTH hM hnoise' h555
    (stepK i_2)

/-- **The decoder `scope_353` and the common target**: the output is the CRT term for prime `i_2`
of `β A'₀ + A'₁ - x G'_col + E`. -/
theorem decoder353_v {backend : MxxRuntime.BackendContext} {hashModel : MxxRuntime.HashModel}
    {params : Params} {i_0 i_1 i_2 : Nat}
    (ctx : scope_353.Ctx backend hashModel params i_0 i_1 i_2) {outputs : ExactMatrix modulus_0 8 1 1}
    (hbody : scope_353.body backend hashModel params i_0 i_1 i_2 ctx.inputs outputs ctx.witness)
    (hi3 : i_1 % 25 < 25) (hi4 : i_2 < 5) {β : ExactPoly modulus_0 8} {x : ErrorPoly 8} {E : ErrorMatrix 8 1 1}
    (h : TermOf (stepPrime i_2) (stepK i_2) (scope_353.w_556_0 ctx)
      (β • rowOf (scope_353.w_11_0 ctx) 0 + rowOf (scope_353.w_11_0 ctx) 1 -
        reducePoly modulus_0 8 (((stepk i_2 : Int) : ErrorPoly 8) * x) • colOf (scope_353.w_18_0 ctx) ⟨i_1 % 25, hi3⟩ +
        reduceMatrix modulus_0 8 1 1 E)) :
    TermOf (stepPrime i_2) (stepK i_2) (scope_353.w_556_0 ctx)
      (β • rowOf (scope_353.w_11_0 ctx) 0 + rowOf (scope_353.w_11_0 ctx) 1 -
        reducePoly modulus_0 8 x • colOf (scope_353.w_18_0 ctx) ⟨i_1 % 25, hi3⟩ +
        reduceMatrix modulus_0 8 1 1 E) := by
  obtain ⟨hR, hQq, hq, hodd, -, hk1, -⟩ := step_consts hi4
  have hqR : stepPrime i_2 ∣ modulus_0 := ⟨stepQq i_2, by rw [hR, Nat.mul_comm]⟩
  exact termOf_congr h (residue_k_one hq (by norm_num [modulus_0]) hqR hk1 _ _ _ _)

end Stage_evaluate
