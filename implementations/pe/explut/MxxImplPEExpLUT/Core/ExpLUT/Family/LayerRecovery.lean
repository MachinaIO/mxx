import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerCorrect
import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerKeyBoxes
import CslibFrontier.Probability.PMF.Bind

/-! Recovery probability under the indexed setup, key generation and ciphertext distributions. -/
namespace AdvancedEncryption.ExpLUT.LayerFamily
open SigabaNeo SigabaNeo.Lattices Prog Cslib Cslib.Probability Matrix PE.BranchingProgram
open scoped ENNReal
private theorem bin_short (D : Dims) (a : Rg D) (ha : a ∈ (χbin D).support) : cnorm a ≤ 1 := by
  simp only [χbin, PMF.mem_support_map_iff] at ha
  obtain ⟨u, -, rfl⟩ := ha
  split_ifs
  · rw [cnorm_le_iff]; intro i
    change zabs (if (i : ℕ) = 0 then (1 : ZMod D.q) else 0) ≤ 1
    split_ifs
    · exact zabs_one_le
    · simp [zabs_zero]
  · simp [cnorm_zero]


theorem setup_support (d : Dims) (n : ℕ) {v}
    (hv : v ∈ (setupLawAt d n (χbin d)).support) :
    v.2.mpk = v.1 ∧ TrapOK v.1 v.2.T ∧ ∀ w c, cnorm (v.2.T w c) ≤ 1 := by
  simp only [setupLawAt, setupCoinsLawAt, PMF.support_map, PMF.support_bind, Set.mem_image,
    Set.mem_iUnion] at hv
  obtain ⟨r, ⟨Abar, -, T, hT, B2, -, H, -, a, -, A0, -, Ain, -, Aaut, -, d', -, rfl⟩, rfl⟩ := hv
  exact ⟨rfl, fun c => rfl, fun w c => bin_short d _ (mem_support_iidFam hT w c)⟩

theorem real_shift (b n : ℕ) (T : Matrix (Wb (dimensions b n)) (Fin (dimensions b n).K) (Rg (dimensions b n)))
    (short : ∀ w c, cnorm (T w c) ≤ 1) (y : Fin (setting (dimensions b n)).E.W → Rg (dimensions b n))
    (p : PIdxD (dimensions b n)) :
    cnorm (realTrap (J := Jh (dimensions b n)) T (gadDec (S := setting (dimensions b n)) y) p) ≤ 2^shiftBits b n := by
  have h := rowBnd_realTrap (J := Jh (dimensions b n)) (coefficientNorm (dimensions b n)) T 1 short
    (gadDec y) (fun ic => (coefficientNorm _).nrm_digit _ _) p
  refine h.trans ?_
  change (dimensions b n).K * ((dimensions b n).N * 1) ≤ _
  rw [mul_one]
  apply (Params.pow_mul_le' (digits_upper b n) (ring_upper b n) rfl).trans (Params.pow_le_pow' ?_)
  have := base_le b n
  unfold shiftBits
  nlinarith [Nat.le_self_pow (by decide : 2 ≠ 0) (unitSize b n)]

noncomputable def experiment (d : Dims) (n states fl : ℕ) (kb : KeyBoxes d)
    (f : BP (Fin n)) (x : Fin n → ℕ) (msg : Bool) : PMF Bool :=
  (setupLawAt d n (χbin d)).bind fun v =>
    (keyGenLaw kb.Big kb.Small kb.hBig gadDec (helperMap d) v.2 f).bind fun k =>
      (encLaw (setting d) (Wb d) (Jh d) (Fin n) (cbdR d 16) (cbdR d 16) (floodR d fl)
        (helperMap d) states (half d) v.1 x (msgR d msg)).map fun ct =>
          decide (decrypt (decodeBit d) (helperMap d) v.2.mpk f k ct = msg)

private theorem failure (d : Dims) (n states fl B G : ℕ) (kb : KeyBoxes d)
    (f : BP (Fin n)) (x : Fin n → ℕ) (msg : Bool)
    (wf : f.WF (setting d).E.W) (hw : f.w = states) (hx : ∀ i, x i < f.nsym)
    (auth : f.eval x = 0) (hg : 1 ≤ (setting d).gfac) (hB : 1 ≤ B)
    (hc : KbCover kb G)
    (shift : ∀ (T : Matrix (Wb d) (Fin d.K) (Rg d)), (∀ w c, cnorm (T w c) ≤ 1) →
      ∀ y p, cnorm (realTrap (S := setting d) (J := Jh d) T (gadDec y) p) ≤ G)
    (small : ∀ z ∈ kb.Small, ∀ j, cnorm (z j) ≤ B)
    (margin : 4*corrBound (setting d) (Wb d) (Jh d) f.T 16 (2^fl) B + 4 ≤ 2^d.K)
    (abortBound : ∀ (mpk : MPK (setting d) (Wb d) (Jh d) (Fin n)) T,
      (∀ y p, cnorm (T (gadDec (S := setting d) y) p) ≤ G) →
      keyLaw (S := setting d) kb.Big kb.Small kb.hBig gadDec (helperMap d) mpk f T none ≤ ((2:ℝ≥0∞)^n)⁻¹) :
    experiment d n states fl kb f x msg false ≤ ((2:ℝ≥0∞)^n)⁻¹ := by
  unfold experiment
  apply Cslib.Probability.PMF.bind_apply_le_on_support
  intro v hv
  obtain ⟨same, trap, short⟩ := setup_support d n (v := v) hv
  unfold keyGenLaw
  rw [PMF.bind_map, same]
  have h8 : Lemma8 (setting d) := lemma8_canon (expRing d) rfl d.h2
    (binaryDigits _ _ _ d.q_le) (binaryDigits_g d.q_le)
  exact (decrypt_fail_le (coefficientNorm d) h8 (helperMap d) (half d) v.1 f
    wf hw x hx auth (msgR d msg) (χs := cbdR d 16) (χ := cbdR d 16) (χfl := floodR d fl)
    (Bχ := 16) (Bfl := 2^fl) (K := B) hg (cbd_short d) (flood_short d fl)
    kb.Big kb.Small kb.hBig gadDec gadZ_gadDec (realTrap v.2.T)
    (realTrap_good (helperMap d) v.1 f v.2.T trap)
    (fun z hz y => hc z hz _ (shift v.2.T short y)) small
    (fun y ic => ((coefficientNorm d).nrm_digit _ _).trans hB) (decodeBit d) msg
    (fun e he => decodeBit_half_add d msg e _ he margin)).trans
    (abortBound v.1 _ (shift v.2.T short))

noncomputable def recovery {S t : ℕ} (hS : 0 < S) (F : Growing.Program S (t+1))
    (x : Growing.Attribute (t+1)) (msg : Bool) : PMF Bool :=
  experiment (dimensions (address S) (t+1)) (t+1) S (floodBits (address S) (t+1))
    (keyBox (address S) (t+1)) (GrowingBP.program hS F) (fun i => (x i).val) msg

attribute [local irreducible] experiment keyLaw

set_option maxRecDepth 12000 in
set_option maxHeartbeats 4000000 in
theorem recovery_probability {S t : ℕ} (hS : 0 < S) (F : Growing.Program S (t+1))
    (x : Growing.Attribute (t+1)) (auth : Growing.output hS (t+1) F x = false) (msg : Bool) :
    1 - ((2:ℝ≥0∞)^(t+1))⁻¹ ≤ recovery hS F x msg true := by
  let n := t+1
  let b := address S
  let d := dimensions b n
  let kb := keyBox b n
  let f := GrowingBP.program hS F
  have mass := (recovery hS F x msg).tsum_coe
  rw [tsum_bool] at mass
  rw [show recovery hS F x msg true = 1 - recovery hS F x msg false from
    ENNReal.eq_sub_of_add_eq (PMF.apply_ne_top _ _) (by rw [add_comm]; exact mass)]
  apply tsub_le_tsub_left _ 1
  have hFx : f.eval (fun i => (x i).val) = 0 := by
    exact (GrowingBP.eval hS F x).trans (by rw [auth]; rfl)
  change experiment d n S (floodBits b n) kb f (fun i => (x i).val) msg false ≤ ((2:ℝ≥0∞)^n)⁻¹

  have step := failure d n S (floodBits b n) (2^(boxBits b n-1)) (2^shiftBits b n) kb f
    (fun i => (x i).val) msg
  refine step ?_ ?_ ?_ hFx ?_ ?_ ?_ ?_ ?_ ?_ ?_
  · exact GrowingBP.wellFormed_dyadic hS F
  · rfl
  · exact fun i => (x i).isLt
  · change 1 ≤ 2*d.K*d.N
    have := d.hK
    have := d.N_pos
    nlinarith
  · exact Nat.one_le_two_pow
  · exact cover b n
  · exact real_shift b n
  · intro z hz j
    have small : kb.Small = famBall d.q d.N (PIdxD d) (acceptRadius b n) := by
      dsimp only [kb]; rw [keyBox_def]; rfl
    exact ((mem_of_eq_famBall small z).mp hz j).trans ((Nat.sub_le _ _).trans (Nat.sub_le _ _))
  · have h := decryption_margin b n n le_rfl
    change _ < 2^d.K - 1 at h
    exact (show ∀ a m : ℕ, 4*a+2 < m-1 → 4*a+4 ≤ m by omega) _ _ h
  · intro mpk T ht
    exact @abort b n (Fin n) _ _ mpk f T ht

end AdvancedEncryption.ExpLUT.LayerFamily
