import GenDecode
import GenFinal

/-!
# The round-divide CRT term

A refresh decoder of the label-hash graph extracts the CRT term of prime `q` from
`ζ = Q_q y + ν` (over `R = Q_q q`) by a centered round-divide by `Q_q` that stays at `R`
(`centeredRoundDivideRuns`), instead of switching to `q` and lifting back: for `2 |ν| < Q_q` and an
odd `q` the result is the centered lift of `y mod q` (`roundDivide_term`).
-/

set_option autoImplicit false

namespace LHProof

open Mxx.Primitives MxxRuntime MxxExponentLut RefreshTopProof RefreshTopProof.GenFinal GenDecode
  Mxx.ExponentLut.Refresh

/-- The centered representative of `y mod q`. -/
def centerLift (q y : Int) : Int := if y % q ≤ q / 2 then y % q else y % q - q

/-- **The integer core.** The centered representative of `u ≡ Q_q y + ν (mod Q_q q)` is
`Q_q Y₀ + ν` for the centered lift `Y₀` of `y mod q`, and rounding it divided by `Q_q` gives `Y₀`. -/
theorem round_core {Qq q u y ν : Int} (hQq : 0 < Qq) (hq : 1 < q) (hodd : q % 2 = 1)
    (hu0 : 0 ≤ u) (huR : u < Qq * q) (hmod : u ≡ Qq * y + ν [ZMOD Qq * q])
    (hν : 2 * |ν| < Qq) :
    (if u ≤ (Qq * q) / 2 then u else u - Qq * q) = Qq * centerLift q y + ν ∧
      (Qq * centerLift q y + ν + Qq / 2) / Qq = centerLift q y := by
  have hr0 := Int.emod_nonneg y (by omega : q ≠ 0)
  have hrq := Int.emod_lt_of_pos y (by omega : 0 < q)
  have hdiv := Int.emod_add_ediv y q
  have hνabs := abs_lt.mp (show |ν| < Qq / 2 + 1 by omega)
  have hν2 : 2 * ν < Qq ∧ -Qq < 2 * ν := by
    have := abs_lt.mp (show |ν| < Qq by omega)
    constructor <;> [skip; skip] <;> cases abs_cases ν <;> omega
  -- the centered lift: `y = q k + Y₀` and `|Y₀| ≤ (q - 1) / 2`
  obtain ⟨k, hk, hYb⟩ : ∃ k : Int, y = q * k + centerLift q y ∧
      -((q - 1) / 2) ≤ centerLift q y ∧ centerLift q y ≤ (q - 1) / 2 := by
    unfold centerLift
    split
    · exact ⟨y / q, by linarith, by omega, by omega⟩
    · exact ⟨y / q + 1, by linarith, by omega, by omega⟩
  set Y0 := centerLift q y
  set R := Qq * q with hRdef
  have hR0 : 0 < R := by positivity
  -- bounds of `v = Q_q Y₀ + ν`
  have hq1 : 2 * ((q - 1) / 2) = q - 1 := by omega
  have hup : Qq * Y0 ≤ Qq * ((q - 1) / 2) := mul_le_mul_of_nonneg_left hYb.2 hQq.le
  have hlo : Qq * (-((q - 1) / 2)) ≤ Qq * Y0 := mul_le_mul_of_nonneg_left hYb.1 hQq.le
  have hR2 : 2 * (Qq * ((q - 1) / 2)) = R - Qq := by rw [hRdef]; nlinarith
  have hv1 : 2 * (Qq * Y0 + ν) < R := by nlinarith
  have hv2 : -R < 2 * (Qq * Y0 + ν) := by nlinarith
  -- `u - v = R t` with `t ∈ {0, 1}`
  obtain ⟨t, ht⟩ : ∃ t, u - (Qq * Y0 + ν) = R * t := by
    obtain ⟨t, ht⟩ := (Int.modEq_iff_dvd.mp hmod.symm)
    have : u - (Qq * Y0 + ν) = Qq * q * (t + k) := by rw [hk] at ht; linear_combination ht
    exact ⟨t + k, this⟩
  have ht01 : t = 0 ∨ t = 1 := by
    rcases lt_trichotomy t 0 with h | h | h
    · exfalso; nlinarith
    · exact Or.inl h
    · by_cases h1 : t = 1
      · exact Or.inr h1
      · exfalso; have : 2 ≤ t := by omega
        nlinarith
  refine ⟨?_, ?_⟩
  · rcases ht01 with rfl | rfl
    · rw [if_pos (by omega)]; linarith
    · rw [if_neg (by omega)]; linarith
  · have hw0 : 0 ≤ ν + Qq / 2 := by omega
    have hw1 : ν + Qq / 2 < Qq := by omega
    rw [show Qq * Y0 + ν + Qq / 2 = (ν + Qq / 2) + Y0 * Qq by ring,
      Int.add_mul_ediv_right _ _ (by omega : Qq ≠ 0), Int.ediv_eq_zero_of_lt hw0 hw1, zero_add]

variable {n : Nat}

/-- **The round-divide CRT term.** A centered round-divide by `Q_q` of `ζ = Q_q y + ν` over
`R = Q_q q` (odd `q`, `2 |ν| < Q_q`) is the centered rebase of the residue of `y` modulo `q`. -/
theorem roundDivide_lift (hn : 0 < n) {R q Qq m : Nat} (hR : R = Qq * q) (hQq : 0 < Qq) (hq : 1 < q)
    (hodd : q % 2 = 1) {x l : ExactMatrix R n 1 m} (h : centeredRoundDivideRuns (Qq : Int) x l)
    {y : ExactMatrix R n 1 m} {ν : ErrorMatrix n 1 m}
    (hx : x = ((Qq : Int) : ExactPoly R n) • y + reduceMatrix R n 1 m ν)
    (hν : ∀ c i, 2 * |(ν 0 c).coeff i| < Qq) :
    ∃ r : ExactMatrix q n 1 m, (∀ c i, (r 0 c).coeff i = ((((y 0 c).coeff i).val : Nat) : ZMod q)) ∧
      centeredRebaseRuns r l := by
  have hR1 : 1 < R := by rw [hR]; nlinarith
  haveI : NeZero R := ⟨by omega⟩
  haveI : NeZero q := ⟨by omega⟩
  refine ⟨fun r c ↦ polynomialOfCoefficients (q := q) (fun i ↦ (((y r c).coeff i).val : Int)),
    fun c i ↦ ?_, h.1, ?_⟩
  · rw [polynomialOfCoefficients_coeff hq hn]
    push_cast
    rfl
  obtain ⟨-, -, rfl⟩ := h
  funext row c
  obtain rfl : row = 0 := Subsingleton.elim _ _
  unfold centeredRoundDivide centeredRebase
  congr 1
  funext i
  simp only
  -- the coefficient relation `u ≡ Q_q y + ν (mod R)`
  have hcoef : (x 0 c).coeff i = (Qq : ZMod R) * (y 0 c).coeff i + ((ν 0 c).coeff i : ZMod R) := by
    rw [hx, Matrix.add_apply, Matrix.smul_apply, smul_eq_mul, Negacyclic.coeff_add, reduceMatrix,
      reducePoly_coeff_eq hR1 hn]
    congr 1
    rw [intCast_eq_algebraMap, Negacyclic.coeff_smul]
    push_cast
    rfl
  set u : Int := (((x 0 c).coeff i).val : Int) with hu
  set yv : Int := (((y 0 c).coeff i).val : Int) with hyv
  have hmod : u ≡ (Qq : Int) * yv + (ν 0 c).coeff i [ZMOD ((Qq : Int) * q)] := by
    have : ((u : ZMod R)) = ((((Qq : Int) * yv + (ν 0 c).coeff i : Int)) : ZMod R) := by
      rw [hu, hyv]
      push_cast
      rw [ZMod.natCast_zmod_val, ZMod.natCast_zmod_val, hcoef]
    have h2 := (ZMod.intCast_eq_intCast_iff' _ _ _).mp this
    have hRi : ((R : Nat) : Int) = (Qq : Int) * q := by rw [hR]; push_cast; ring
    rw [hRi] at h2
    exact h2
  have hu0 : 0 ≤ u := by positivity
  have huR : u < (Qq : Int) * q := by
    have := ZMod.val_lt ((x 0 c).coeff i)
    rw [hu]; push_cast [← hR]; omega
  obtain ⟨h1, h2⟩ := round_core (Qq := Qq) (q := q) (by exact_mod_cast hQq) (by exact_mod_cast hq)
    (by omega) hu0 huR hmod (hν c i)
  have hRi : ((R : Nat) : Int) = (Qq : Int) * q := by rw [hR]; push_cast; ring
  have e1 : (if ((x 0 c).coeff i).val ≤ R / 2 then Int.ofNat ((x 0 c).coeff i).val
      else Int.ofNat ((x 0 c).coeff i).val - Int.ofNat R) =
      (if u ≤ (Qq : Int) * q / 2 then u else u - (Qq : Int) * q) := by
    have hu' : Int.ofNat ((x 0 c).coeff i).val = u := rfl
    have hRo : Int.ofNat R = (Qq : Int) * q := hRi
    rw [hu', hRo]
    by_cases hc : ((x 0 c).coeff i).val ≤ R / 2
    · rw [if_pos hc, if_pos]
      rw [hu, ← hRi]; omega
    · rw [if_neg hc, if_neg]
      rw [hu, ← hRi]; omega
  rw [e1, h1, h2, polynomialOfCoefficients_coeff hq hn]
  have ev : ((((((((y 0 c).coeff i).val : Nat) : Int) : ZMod q)).val : Nat) : Int) = yv % q :=
    ZMod.val_intCast _
  generalize ((((((y 0 c).coeff i).val : Nat) : Int) : ZMod q)).val = V at ev ⊢
  have hm0 := Int.emod_nonneg yv (by omega : (q : Int) ≠ 0)
  unfold centerLift
  simp only [Int.ofNat_eq_coe]
  split_ifs with h3 h4 h4 <;> omega

/-- **The round-divide final combination of one decoder instance**: `ζ = b P - ((comb + fresh) +
smudge) - H`, centered-round-divided by `Q_q` at `R = Q_q q` and scaled by `K`, is the CRT term
of `v` for `q` and `K`, when the residues of `v` are those of `Y + E`. -/
theorem final_round (hn : 0 < n) {R q Qq h m : Nat} (hR : R = Qq * q) (hQq : 0 < Qq) (hq : 1 < q)
    (hodd : q % 2 = 1) {s : ExactPoly R n}
    {b : ExactMatrix R n 1 h} {Bk : Fin 2 → ExactMatrix R n 1 h} {eb : ErrorMatrix n 1 h} {Beb : Nat}
    (hb : b = maskPart s Bk + reduceMatrix R n 1 h eb) (heb : CoeffBound eb Beb)
    {P : ExactMatrix R n h m} {Pd : ErrorMatrix n h m} {BP : Nat}
    (hP : P = reduceMatrix R n h m Pd) (hPd : CoeffBound Pd BP)
    {Kc Kf Ks : Fin 2 → ExactMatrix R n 1 m} (hpre : ∀ k, Bk k * P = Kc k + Kf k + Ks k)
    {comb Y : ExactMatrix R n 1 m} {ec : ErrorMatrix n 1 m} {Bc : Nat}
    (hc : comb = maskPart s Kc - ((Qq : Int) : ExactPoly R n) • Y + reduceMatrix R n 1 m ec)
    (hec : CoeffBound ec Bc)
    {fresh : ExactMatrix R n 1 m} {E ef : ErrorMatrix n 1 m} {Bf : Nat}
    (hf : fresh = maskPart s Kf - ((Qq : Int) : ExactPoly R n) • reduceMatrix R n 1 m E +
      reduceMatrix R n 1 m ef) (hef : CoeffBound ef Bf)
    {smudge T H : ExactMatrix R n 1 m} {es : ErrorMatrix n 1 m} {Bs : Nat}
    (hs : smudge = maskPart s Ks - T + reduceMatrix R n 1 m es) (hes : CoeffBound es Bs)
    {M : ErrorMatrix n 1 m} {BM : Nat} (hTH : T - H = reduceMatrix R n 1 m M) (hM : CoeffBound M BM)
    (hnoise : 2 * (h * n * Beb * BP + Bc + Bf + Bs + BM) < Qq)
    {ζ : ExactMatrix R n 1 m}
    (hζ : ζ = matrixSub (matrixSub (matrixMul b P) (matrixAdd (matrixAdd comb fresh) smudge)) H)
    {l : ExactMatrix R n 1 m} (hl : centeredRoundDivideRuns (Qq : Int) ζ l)
    {v term : ExactMatrix R n 1 m} {K : Int} (ht : term = matrixScale K l)
    (hyv : ResidueEq q (Y + reduceMatrix R n 1 m E) v) : TermOf q K term v := by
  obtain ⟨ν, hν, hval⟩ := unmask_gen hn hb heb hP hPd hpre hc hec hf hef hs hes hTH hM
  obtain ⟨r, hr, hrl⟩ := roundDivide_lift hn hR hQq hq hodd hl (hζ.trans hval) (fun c i ↦ by
    have := hν 0 c i
    rw [Int.abs_eq_natAbs]
    omega)
  refine ⟨l, ⟨r, fun c i ↦ (hr c i).trans (hyv c i), hrl⟩, ?_⟩
  rw [ht]
  funext a b
  simp [matrixScale, matrixMulScalarRight, matrixPolynomial, mul_comm]

end LHProof
