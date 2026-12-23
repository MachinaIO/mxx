import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerParameters
import MxxImplPEExpLUT.Core.ExpLUT.Prog.EncSamplers
import MxxImplPEExpLUT.Core.ExpLUT.Prog.DecodeBound

namespace AdvancedEncryption.ExpLUT.LayerFamily

open SigabaNeo.Lattices PE.BranchingProgram Prog

variable {states t : ℕ} (hS : 0 < states)

private abbrev D (states t : ℕ) := dimensions (address states) (t+1)

private theorem decrypt_at (d : Dims) (fl box : ℕ)
    (cap : states * 256 ≤ 2^d.b)
    (margin : 4*corrBound (setting d) (Wb d) (Jh d) (t+1) 16 (2^fl) (2^(box-1)) + 4 ≤ 2^d.K)
    (F : Growing.Program states (t+1)) (x : Growing.Attribute (t+1))
    (ha : Growing.output hS (t+1) F x = false) (μ : Bool)
    (mpk : MPK (setting d) (Wb d) (Jh d) (Fin (t+1)))
    (r : EncCoins (setting d) (Wb d) (Jh d) (Fin (t+1)))
    (hr : CoinBounds (coefficientNorm d) r 16 (2^fl))
    (key : KCol (Wb d) (Jh d) d.K (2^d.b) → Rg d)
    (hk : ValidKey (helperMap d) mpk (GrowingBP.program hS F) key)
    (hshort : RowBnd (coefficientNorm d) key (2^(box-1))) :
    decrypt (decodeBit d) (helperMap d) mpk (GrowingBP.program hS F) key
      (encrypt (helperMap d) states (half d) mpk (fun i => (x i).val)
        (msgR d μ) r) = μ := by
  have h8 : Lemma8 (setting d) := lemma8_canon (expRing d) rfl d.h2
    (binaryDigits _ _ _ d.q_le) (binaryDigits_g d.q_le)
  refine decrypt_correct_of_bounds (N := coefficientNorm d) h8 (helperMap d) (half d) mpk
    (GrowingBP.program hS F) (GrowingBP.wellFormed hS F cap)
    rfl (fun i => (x i).val) (fun i => (x i).isLt) ?_ (msgR d μ) r ?_ hr key hk hshort (decodeBit d) μ ?_
  · exact (GrowingBP.eval hS F x).trans (by rw [ha]; rfl)
  · change 1 ≤ 2 * d.K * d.N
    have := d.hK
    have := d.N_pos
    nlinarith
  · intro e he
    exact Prog.decodeBit_half_add d μ e _ he margin

/-- A valid short key decrypts every authorized growing byte program at these dimensions. -/
theorem decrypt_bit (F : Growing.Program states (t+1)) (x : Growing.Attribute (t+1))
    (ha : Growing.output hS (t+1) F x = false) (μ : Bool)
    (mpk : MPK (setting (D states t)) (Wb (D states t)) (Jh (D states t)) (Fin (t+1)))
    (r : EncCoins (setting (D states t)) (Wb (D states t)) (Jh (D states t)) (Fin (t+1)))
    (hr : CoinBounds (coefficientNorm (D states t)) r 16 (2^floodBits (address states) (t+1)))
    (key : KCol (Wb (D states t)) (Jh (D states t)) (D states t).K (2^address states) → Rg (D states t))
    (hk : ValidKey (helperMap (D states t)) mpk (GrowingBP.program hS F) key)
    (hshort : RowBnd (coefficientNorm (D states t)) key (2^(boxBits (address states) (t+1)-1))) :
    decrypt (decodeBit (D states t)) (helperMap (D states t)) mpk (GrowingBP.program hS F) key
      (encrypt (helperMap (D states t)) states (half (D states t)) mpk (fun i => (x i).val)
        (msgR (D states t) μ) r) = μ := by
  apply decrypt_at hS (D states t) (floodBits (address states) (t+1))
    (boxBits (address states) (t+1)) (Nat.le_pow_clog (by decide) _) _ F x ha μ mpk r hr key hk hshort
  have hm := decryption_margin (address states) (t+1) (t+1) le_rfl
  exact (show ∀ a m : ℕ, 4*a+2 < m-1 → 4*a+4 ≤ m by omega) _ _ hm

open SigabaNeo SigabaNeo.Lattices Cslib Cslib.Probability

theorem cbd_short (D : Dims) (a : Rg D) (ha : a ∈ (cbdR D 16).support) : cnorm a ≤ 16 := by
  simp only [cbdR, ringLawD, PMF.mem_support_map_iff] at ha
  obtain ⟨v, hv, rfl⟩ := ha
  rw [cnorm_le_iff]; intro j
  have he := (Cslib.Probability.PMF.mem_support_pi_iff _ v).mp hv j
  simp only [ModuleLWE.coeffLaw, PMF.mem_support_map_iff] at he
  obtain ⟨ab, -, he⟩ := he
  rw [Negacyclic.coeffs_ofCoeffs, ← he, ← Int.cast_sub]
  refine (zabs_intCast_le (q := D.q) _).trans ?_
  have h1 := Finset.card_le_univ (Finset.univ.filter fun i => ab.1 i)
  have h2 := Finset.card_le_univ (Finset.univ.filter fun i => ab.2 i)
  simp only [Fintype.card_fin] at h1 h2
  omega

theorem flood_short (D : Dims) (e : ℕ) (a : Rg D) (ha : a ∈ (floodR D e).support) : cnorm a ≤ 2^e := by
  simp only [floodR, PMF.mem_support_map_iff] at ha
  obtain ⟨T, -, rfl⟩ := ha
  rw [cnorm_le_iff]; intro j
  rw [Negacyclic.coeffs_ofCoeffs, ← Int.cast_natCast]
  exact (zabs_intCast_le (q := D.q) ((T j : ℕ) : ℤ)).trans (by simpa using (T j).isLt.le)


end AdvancedEncryption.ExpLUT.LayerFamily
