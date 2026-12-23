import MxxImplPEExpLUT.Core.RingBTVW.LayerNoise
import MxxImplPEExpLUT.Core.RingBTVW.Params.Conf

/-! Box parameters and trapdoor widths for the growing public predicate class. -/
namespace AdvancedEncryption.RingBTVW.LayerProgram

open SigabaNeo SigabaNeo.Lattices Matrix Fresh Family Cslib
open scoped ENNReal

variable (n : ℕ)

theorem real_shift : (Fintype.card (Col (digits n)) * degree n)^2 * 16 ≤ 2^(shiftBits n) := by
  apply Params.Gen.realShift_le (wn_le n)
  unfold shiftBits
  have := Nat.le_self_pow (by decide : 2 ≠ 0) (scale n)
  have := scale_pos n
  omega

theorem abort_prod :
    Fintype.card (RingBTVW.Coef (columns n) (RingBTVW.TrapCol (digits n)) (degree n)) *
      (4 * 2^(shiftBits n) + 1) * 2^n ≤ 2^(boxBits n) := by
  have hs := scale_pos n
  have hsq := Nat.le_self_pow (by decide : 2 ≠ 0) (scale n)
  have h : 1 + 4*digits n ≤ 2^(65*scale n) := by
    have hd := digits_le n
    have hp : 1 ≤ 2^(28*scale n) := Nat.one_le_two_pow
    apply le_trans _ (Nat.pow_le_pow_right (by decide) (show 28*scale n+3 ≤ 65*scale n by omega))
    rw [pow_add]; norm_num; omega
  apply Params.Gen.abort_prod (Params.Gen.card_coef_le (columns_le n) h (degree_le n)
    (e := 102*scale n) (by omega))
  unfold shiftBits boxBits
  have := index_le n
  omega

private abbrev Coeffs := Coef (columns n) (TrapCol (digits n)) (degree n)
private abbrev halfWidth := 2 ^ (boxBits n - 1)
private abbrev shift := 2 ^ shiftBits n
abbrev radius := halfWidth n - 1 - shift n

theorem box_fits : 2^(boxBits n) ≤ 2^(modulusBits n) := by
  apply Nat.pow_le_pow_right (by decide)
  rw [modulusBits_eq]; unfold boxBits; norm_num; omega

theorem box_pos : 1 ≤ boxBits n := by
  unfold boxBits; have := pow_pos (scale_pos n) 2; omega

private theorem box_margin : shiftBits n + 3 ≤ boxBits n - 1 := by
  unfold shiftBits boxBits
  have : 0 < (scale n)^2 := pow_pos (scale_pos n) _
  omega

private theorem shift_margin : 2 * shift n + 2 ≤ halfWidth n := by
  apply le_trans _ (Nat.pow_le_pow_right (by decide) (box_margin n))
  rw [pow_add]; change 2 * shift n + 2 ≤ shift n * 8
  have : 0 < shift n := by apply Nat.two_pow_pos
  omega

private def firstColumn : Col (digits n) := (0, ⟨0, Nat.succ_pos _⟩)

private noncomputable abbrev decomp (u : Rg (degree n) (modulusBits n)) : Col (digits n) → Rg (degree n) (modulusBits n) :=
  fun c => (Sdw (N := degree n) (digit_capacity n)).Γ₁.ginv (Matrix.of fun _ _ => u) c (firstColumn n)

variable (limit : ℕ)

/-- The algorithmic parameters passed to Setup, KeyGen, Enc and Dec. -/
noncomputable def config : Conf (degree n) (modulusBits n) (digits n) where
  hN := Nat.two_pow_pos _
  d := columns n
  χc := ModuleLWE.coeffLaw _ (.cbd 16)
  mχ := 32
  hχ := BitLaw.cbd 16
  w := floodBits n
  mB := Fintype.card (Coeffs n) * boxBits n
  emb := keyEmb _ (box_fits n) _ rfl
  Small := keyBall _ _ _ _ (radius n)
  dec := decomp n
  L := limit

noncomputable def inner := keyBall (2 ^ modulusBits n) (columns n) (TrapCol (digits n))
  (degree n) (halfWidth n - 1 - 2 * shift n)

theorem abort_le_index :
    ((((config n limit).Big.card - (inner n).card : ℕ) : ℝ≥0∞) / (config n limit).Big.card) ≤
      ((2 : ℝ≥0∞)^n)⁻¹ := by
  have h4 := Params.Gen.four_τ_le (shiftBits n)
  exact abort_le (d := columns n) (Wt := TrapCol (digits n)) (N := degree n)
    (boxBits n) (shift n) n (box_fits n) (box_pos n) _ rfl
    (h4.trans (Nat.pow_le_pow_right (by decide) ((box_margin n).trans (Nat.sub_le ..)))) (abort_prod n)

theorem decomp_ok (u : Rg (degree n) (modulusBits n)) :
    gadgetMap (S := Sdw (N := degree n) (digit_capacity n)) ((config n limit).dec u) = u := by
  have h := congrFun (congrFun ((Sdw (N := degree n) (digit_capacity n)).Γ₁.mul_ginv
    (Matrix.of fun _ _ => u)) 0) (firstColumn n)
  simp only [Matrix.mul_apply, Matrix.of_apply] at h
  exact h

theorem decomp_short (u : Rg (degree n) (modulusBits n)) (i : Col (digits n)) :
    cnorm ((config n limit).dec u i) ≤ 1 :=
  cnorm_gadgetOf_binary_ginv_le (digit_capacity n).le (fun _ : Fin 1 => (0 : Fin 2)) (fun _ _ _ => Subsingleton.elim ..) (Matrix.of fun _ _ => u) i (firstColumn n)

theorem error_short : ∀ e ∈ (config n limit).χc.support, zabs e ≤ 16 := by
  intro e he
  change e ∈ (ModuleLWE.coeffLaw (2 ^ modulusBits n) (.cbd 16)).support at he
  simp only [ModuleLWE.coeffLaw, PMF.mem_support_map_iff] at he
  obtain ⟨ab, -, rfl⟩ := he
  rw [← Int.cast_sub]
  apply (zabs_intCast_le _).trans
  have h1 := Finset.card_le_univ (Finset.univ.filter fun i => ab.1 i)
  have h2 := Finset.card_le_univ (Finset.univ.filter fun i => ab.2 i)
  simp only [Fintype.card_fin] at h1 h2
  omega

theorem shifted_into_big {v T : KeyShort (Fin (columns n)) (TrapCol (digits n))
      (Rg (degree n) (modulusBits n))} (hv : v ∈ (config n limit).Small)
    (hT : ∀ i, zabs (keyEquiv T i) ≤ shift n) : v + T ∈ (config n limit).Big :=
  keyBall_subset_big (boxBits n) (box_fits n) (box_pos n) _ rfl
    (keyBall_mono (Params.box_arith _ _ (shift_margin n)).2.1 (add_mem_keyBall hv hT))

theorem inner_subset : inner n ⊆ (config n limit).Big :=
  (keyBall_mono (Params.box_arith _ _ (shift_margin n)).1).trans
    (keyBall_subset_big _ (box_fits n) (box_pos n) _ rfl)

theorem shifted_into_small {v T : KeyShort (Fin (columns n)) (TrapCol (digits n))
      (Rg (degree n) (modulusBits n))} (hv : v ∈ inner n)
    (hT : ∀ i, zabs (keyEquiv T i) ≤ shift n) : v - T ∈ (config n limit).Small :=
  keyBall_mono (Params.box_arith _ _ (shift_margin n)).2.2.1 (sub_mem_keyBall hv hT)

theorem radius_le : radius n ≤ 2^boxBits n :=
  (Nat.sub_le ..).trans ((Nat.sub_le ..).trans (Nat.pow_le_pow_right (by decide) (Nat.sub_le ..)))

end AdvancedEncryption.RingBTVW.LayerProgram
