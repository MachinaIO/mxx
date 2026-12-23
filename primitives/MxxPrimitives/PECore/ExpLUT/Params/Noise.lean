import MxxPrimitives.PECore.ExpLUT.Params.Conf

/-! Noise propagation, trapdoor shifts and decoding bounds for variable layer counts. -/

namespace AdvancedEncryption.ExpLUT

open SigabaNeo.Lattices

variable {R : Type*} [CommRing R] (S : Setting R)

/-- `γ ≤ 2^{bw + ed(b+2)}`. -/
theorem gammaB_le_pow {bw ed : ℕ} (hW : S.E.W ≤ 2 ^ bw) (hD : S.gfac ≤ 2 ^ ed) :
    gammaB S ≤ 2 ^ (bw + ed * (S.b + 2)) := by
  unfold gammaB
  rw [pow_add 2 bw, pow_mul 2 ed]
  exact Nat.mul_le_mul hW (Nat.pow_le_pow_left hD _)

/-- The inner factor of `Δ`, with the bounds as variables. -/
theorem deltaInner_le {τ g β Bχ BC c d a : ℕ} (hτ : τ ≤ c) (hg : g ≤ d) (hβ : β ≤ a) (hχ : Bχ ≤ a)
    (hC : BC ≤ a) (hc : 1 ≤ c) (hd : 2 ≤ d) :
    2 * τ * g * β + BC + 2 * (2 * τ * β + 2 * Bχ) ≤ 8 * c * d * a := by
  have h1 : τ * g * β ≤ c * d * a := Nat.mul_le_mul (Nat.mul_le_mul hτ hg) hβ
  have h2 : τ * β ≤ c * a := Nat.mul_le_mul hτ hβ
  have hca : a ≤ c * a := Nat.le_mul_of_pos_left a hc
  have hcda : 2 * (c * a) ≤ c * d * a := by
    calc 2 * (c * a) = c * 2 * a := by ring
      _ ≤ c * d * a := Nat.mul_le_mul_right _ (Nat.mul_le_mul_left _ hd)
  calc 2 * τ * g * β + BC + 2 * (2 * τ * β + 2 * Bχ)
      = 2 * (τ * g * β) + BC + 4 * (τ * β) + 4 * Bχ := by ring
    _ ≤ 2 * (c * d * a) + a + 4 * (c * a) + 4 * a := by omega
    _ ≤ 8 * c * d * a := by
      have e : 8 * c * d * a = 8 * (c * d * a) := by ring
      rw [e]; omega

/-- `Δ ≤ 2^{bw + ed(b+1) + (x + et + ed + 3)}`. -/
theorem deltaB_le_pow {bw ed et x β Bχ BC : ℕ} (hW : S.E.W ≤ 2 ^ bw) (hD : S.gfac ≤ 2 ^ ed)
    (hed : 1 ≤ ed) (hτ : S.τ ≤ 2 ^ et) (hβ : β ≤ 2 ^ x) (hχ : Bχ ≤ 2 ^ x) (hC : BC ≤ 2 ^ x) :
    deltaB S β Bχ BC ≤ 2 ^ (bw + ed * (S.b + 1) + (x + et + ed + 3)) := by
  unfold deltaB
  have hd : 2 ≤ 2 ^ ed :=
    (show 2 = 2 ^ 1 from rfl).le.trans (Nat.pow_le_pow_right (n := 2) (by norm_num) hed)
  have hin := deltaInner_le hτ hD hβ hχ hC Nat.one_le_two_pow hd
  have e : 2 ^ (x + et + ed + 3) = 8 * 2 ^ et * 2 ^ ed * 2 ^ x := by
    rw [pow_add 2 (x + et + ed) 3, pow_add 2 (x + et) ed, pow_add 2 x et]; ring
  rw [← e] at hin
  rw [pow_add 2 (bw + ed * (S.b + 1)), pow_add 2 bw, pow_mul 2 ed]
  exact Nat.mul_le_mul (Nat.mul_le_mul hW (Nat.pow_le_pow_left hD _)) hin

theorem le_stepBound (hD : 1 ≤ S.gfac) (hW : 1 ≤ S.E.W) (β Bχ BC E : ℕ) :
    E ≤ stepBound S β Bχ BC E := by
  unfold stepBound
  have h1 : S.gfac * E + 2 * S.τ * S.gfac * β + BC ≤
      (autBound S β Bχ)^[S.b] (S.gfac * E + 2 * S.τ * S.gfac * β + BC) :=
    le_autBound_iterate hD β Bχ _ 0 S.b (Nat.zero_le _)
  have h2 : E ≤ S.gfac * E := Nat.le_mul_of_pos_left E hD
  calc E ≤ (autBound S β Bχ)^[S.b] (S.gfac * E + 2 * S.τ * S.gfac * β + BC) := by omega
    _ ≤ S.gfac * (autBound S β Bχ)^[S.b] (S.gfac * E + 2 * S.τ * S.gfac * β + BC) :=
        Nat.le_mul_of_pos_left _ hD
    _ ≤ S.E.W * (S.gfac * (autBound S β Bχ)^[S.b] (S.gfac * E + 2 * S.τ * S.gfac * β + BC)) :=
        Nat.le_mul_of_pos_left _ hW

/-- The iterate of Lemma 9 is monotone in the length. -/
theorem stepBound_iterate_mono (hD : 1 ≤ S.gfac) (hW : 1 ≤ S.E.W) (β Bχ BC B0 : ℕ) {T T' : ℕ}
    (h : T ≤ T') : (stepBound S β Bχ BC)^[T] B0 ≤ (stepBound S β Bχ BC)^[T'] B0 := by
  induction h with
  | refl => exact le_rfl
  | step _ ih =>
    rw [Function.iterate_succ_apply']
    exact ih.trans (le_stepBound S hD hW _ _ _ _)

/-- **Lemma 9 in exponents**: for every `T ≤ Tm`, `step^[T] B₀ ≤ 2^{Tm g + (δ + 1)}` with
`g = bw + ed(b+2)` and `δ = bw + ed(b+1) + (x + et + ed + 3)`. -/
theorem stepBound_iterate_le_pow {bw ed et x β Bχ BC B0 T Tm : ℕ} (hD2 : 2 ≤ S.gfac)
    (hW1 : 1 ≤ S.E.W) (hW : S.E.W ≤ 2 ^ bw) (hD : S.gfac ≤ 2 ^ ed) (hed : 1 ≤ ed)
    (hτ : S.τ ≤ 2 ^ et) (hβ : β ≤ 2 ^ x) (hχ : Bχ ≤ 2 ^ x) (hC : BC ≤ 2 ^ x) (hB0 : B0 ≤ 2 ^ x)
    (hT : T ≤ Tm) :
    (stepBound S β Bχ BC)^[T] B0 ≤
      2 ^ (Tm * (bw + ed * (S.b + 2)) + (bw + ed * (S.b + 1) + (x + et + ed + 3) + 1)) := by
  refine (stepBound_iterate_mono S (by omega) hW1 β Bχ BC B0 hT).trans ?_
  refine (stepBound_iterate_le hD2 hW1 β Bχ BC B0 Tm).trans ?_
  have hγ : gammaB S ^ Tm ≤ 2 ^ (Tm * (bw + ed * (S.b + 2))) := by
    rw [Nat.mul_comm Tm, pow_mul 2 _ Tm]
    exact Nat.pow_le_pow_left (gammaB_le_pow S hW hD) _
  have hΔ := deltaB_le_pow S hW hD hed hτ hβ hχ hC
  have hx : B0 ≤ 2 ^ (bw + ed * (S.b + 1) + (x + et + ed + 3)) :=
    hB0.trans (Nat.pow_le_pow_right (n := 2) (by norm_num) (by omega))
  have hs : B0 + deltaB S β Bχ BC ≤ 2 ^ (bw + ed * (S.b + 1) + (x + et + ed + 3) + 1) := by
    rw [pow_succ]; omega
  rw [pow_add 2 (Tm * (bw + ed * (S.b + 2)))]
  exact Nat.mul_le_mul hγ hs

end AdvancedEncryption.ExpLUT

namespace AdvancedEncryption.ExpLUT.Params

open SigabaNeo.Lattices Cslib

/-- The shift bound in exponents (generic). -/
theorem simShift_gen {W τ n g b B eW eτ en eg eB : ℕ} (hW : W ≤ 2 ^ eW) (hτ : τ ≤ 2 ^ eτ)
    (hn : n ≤ 2 ^ en) (hg : g ≤ 2 ^ eg) (hB : B + 2 ≤ 2 ^ eB) :
    W * τ * n * (g ^ b * (B + 2)) ≤ 2 ^ (eW + eτ + en + (eg * b + eB)) := by
  have hgb : g ^ b ≤ 2 ^ (eg * b) := by
    rw [pow_mul]; exact Nat.pow_le_pow_left hg b
  exact pow_mul_le' (pow_mul_le' (pow_mul_le' hW hτ rfl) hn rfl) (pow_mul_le' hgb hB rfl) rfl

/-- `B + 2 ≤ 2^{e+1}` for `B ≤ 2^e`, `e ≥ 1` (generic). -/
theorem add_two_le_pow {B e : ℕ} (hB : B ≤ 2 ^ e) (he : 1 ≤ e) : B + 2 ≤ 2 ^ (e + 1) := by
  have : 2 ≤ 2 ^ e := (show 2 = 2 ^ 1 from rfl).le.trans (pow_le_pow' he)
  rw [pow_succ]; omega

/-- `|KCol| = W(m̄ + τ) + W|J|2τ + 2τ` (generic, with the instance of `corrBound`). -/
theorem card_KCol_gen {τ W : ℕ} (Wb J : Type*) [Fintype Wb] [Fintype J] :
    Fintype.card (KCol Wb J τ W) =
      W * (Fintype.card Wb + τ) + (W * (Fintype.card J * (2 * τ)) + 2 * τ) := by
  simp only [Fintype.card_sum, Fintype.card_prod, Fintype.card_fin]

/-- The final arithmetic, with the large numbers as variables. -/
theorem four_lt_gen {c p Q : ℕ} (hc : c ≤ 16 + p) (hp : 32 ≤ p) (hQ : 8 * p ≤ Q) :
    4 * c + 2 < Q - 1 := by
  omega


/-- Decoding is exact for errors within `C` when `4C + 2 < q` (generic). -/
theorem decodeBit_ok {q N : ℕ} [NeZero q] (hN : 0 < N) (M : Bool) (e : Negacyclic (ZMod q) N)
    (C : ℕ) (he : cnorm e ≤ C) (hC : 4 * C + 2 < q) :
    decodeBit hN (algebraMap (ZMod q) _ (encodeBit q M) + e) = M := by
  apply decodeBit_encodeBit_add
  have h0 : zabs (e.coeffs ⟨0, hN⟩) ≤ C := (zabs_coeffs_le_cnorm _ _).trans he
  have h1 : |(e.coeffs ⟨0, hN⟩).valMinAbs| = ((zabs (e.coeffs ⟨0, hN⟩) : ℕ) : ℤ) := by
    simp only [zabs, Int.natCast_natAbs]
  rw [h1]
  have : 4 * zabs (e.coeffs ⟨0, hN⟩) + 2 < q := by omega
  exact_mod_cast this

end AdvancedEncryption.ExpLUT.Params
