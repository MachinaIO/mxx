import MxxImplPEExpLUT.Core.RingBTVW.LayerBoxes

/-! The honest sampler laws for attributes of length eight times the layer count. -/
namespace AdvancedEncryption.RingBTVW.LayerProgram

open SigabaNeo SigabaNeo.Lattices Matrix Fresh Family Cslib

variable (m n L : ℕ)

noncomputable abbrev ringAt := ringSetting (degree m) (2^modulusBits m) (digits m)
  (digit_capacity m) (Input n)

local instance : DecidableEq (ringAt m n).ctBits.Index :=
  inferInstanceAs (DecidableEq (Fin 2 × Col (digits m) × Fin (digits m) × Fin (degree m)))

noncomputable def setupKeys := setupLaw (S := ringAt m n) (Wd := Fin (columns m))
  (polyOf (config m L).χc)

noncomputable def encryptionCoins : PMF (EncCoins (ringAt m n) (Fin (columns m)) (TrapCol (digits m))) :=
  haveI : NeZero (2 ^ (config m L).w) := ⟨by positivity⟩
  lawCoins (lawRestNF lawRmBin (polyOf (config m L).χc))
    (floodRows (S := ringAt m n) (2 ^ (config m L).w))

theorem setup_short (v) (hv : v ∈ (setupKeys m n L).support) :
    rnorm v.2.2.1 ≤ 16 ∧ cnorm v.2.2.2 ≤ 16 := by
  unfold setupKeys setupLaw at hv
  simp only [Cslib.Probability.PMF.monad_bind_eq_bind, Cslib.Probability.PMF.monad_pure_eq_pure,
    PMF.mem_support_bind_iff, PMF.mem_support_pure_iff] at hv
  obtain ⟨_, -, _, -, _, ht, _, he, _, -, _, -, rfl⟩ := hv
  exact ⟨rowLaw_short (fun _ ha => polyOf_short (error_short m L) ha) he,
    polyOf_short (error_short m L) ht⟩

theorem encryption_short (r) (hr : r ∈ (encryptionCoins m n L).support) :
    cnorm r.e' ≤ 2 ^ floodBits m ∧ rnorm r.e₀ ≤ 2 ^ floodBits m ∧ rnorm r.e₁ ≤ 2 ^ floodBits m ∧
    (∀ i a b, cnorm (r.Rm i a b) ≤ 1) ∧ ∀ j, rnorm (r.ej j) ≤ 2 ^ floodBits m := by
  let c := config m L
  have hηw : 16 ≤ 2 ^ c.w := by
    change 2^4 ≤ 2^floodBits m
    apply Nat.pow_le_pow_right (by decide)
    unfold floodBits
    have := scale_pos m
    omega
  have hpoly : ∀ a ∈ (polyOf (N := degree m) c.χc).support, cnorm a ≤ 16 := fun a ha => polyOf_short (error_short m L) ha
  unfold encryptionCoins lawCoins at hr
  simp only [PMF.mem_support_bind_iff, PMF.mem_support_map_iff] at hr
  obtain ⟨rest, hrest, ej, hej, rfl⟩ := hr
  unfold lawRestNF at hrest
  simp only [Cslib.Probability.PMF.monad_bind_eq_bind, Cslib.Probability.PMF.monad_pure_eq_pure,
    PMF.mem_support_bind_iff, PMF.mem_support_pure_iff] at hrest
  obtain ⟨σ, hσ, u₀, -, e₀, he₀, ea, hea, ez, hez, Rm, hRm, e', he', rfl⟩ := hrest
  refine ⟨(hpoly e' he').trans hηw, (rowLaw_short hpoly he₀).trans hηw, ?_, ?_, ?_⟩
  · rw [rnorm_le_iff]
    intro col
    have hea' := (rnorm_le_iff ea 16).mp (rowLaw_short hpoly hea)
    have hez' := (rnorm_le_iff ez 16).mp (rowLaw_short hpoly hez)
    simp only [coinsOf]
    rcases col with _ | col | col
    · exact (hpoly σ hσ).trans hηw
    · exact (hea' col).trans hηw
    · exact (hez' col).trans hηw
  · intro i a b
    simp only [coinsOf]
    unfold lawRmBin at hRm
    rw [PMF.mem_support_map_iff] at hRm
    obtain ⟨bits, -, rfl⟩ := hRm
    exact cnorm_bitVal_le _
  · intro j
    simp only [coinsOf]
    have : NeZero (2 ^ c.w) := ⟨by positivity⟩
    unfold floodRows floodLaw at hej
    simp only [PMF.map_comp, PMF.mem_support_map_iff] at hej
    obtain ⟨T, -, rfl⟩ := hej
    rw [rnorm_le_iff]
    intro col
    rw [cnorm_le_iff]
    intro i
    simp only [Function.comp_apply, Matrix.of_apply, Negacyclic.coeffs_ofCoeffs]
    have := zabs_intCast_le (q := 2 ^ modulusBits m) ((T ((j, col), i) : ℕ) : ℤ)
    simp only [Int.cast_natCast, Int.natAbs_natCast] at this
    exact this.trans (T ((j, col), i)).isLt.le

theorem trapdoor_shift (v) (hv : v ∈ (setupKeys m n L).support)
    (B : Matrix (Fin 1) (Col (digits m)) (Rg (degree m) (modulusBits m)))
    (u : Rg (degree m) (modulusBits m)) :
    ∀ i, zabs (keyEquiv (realTrap (Wd := Fin (columns m)) (S := ringAt m n)
      (trapMat v.2.2.1 v.2.2.2) B ((config m L).dec u)) i) ≤ 2^shiftBits m := by
  obtain ⟨he, ht⟩ := setup_short m n L v hv
  obtain ⟨-, h⟩ := cnorm_realTrap_le (digit_capacity m) (config m L) (by decide : 1 ≤ 16)
    v.2.2.1 v.2.2.2 he ht B _ (decomp_short m L u)
  refine zabs_keyEquiv_le (fun i => ?_) (fun i => (h i).trans (real_shift m))
  show cnorm ((0 : Fin (columns m) → Rg (degree m) (modulusBits m)) i) ≤ _
  simp [cnorm_zero]

end AdvancedEncryption.RingBTVW.LayerProgram
