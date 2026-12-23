import MxxImplPEExpLUT.Core.ExpLUT.Prog.KeyLut

/-! Algebraic identities for the public matrix evaluator at arbitrary ring dimensions. -/

namespace AdvancedEncryption.ExpLUT.Prog

open SigabaNeo SigabaNeo.Lattices SigabaNeo.Lattices.Algo.NegaG SigabaNeo.Tape SigabaNeo.Tape.MVM
  Matrix Cslib AdvancedEncryption.PE AdvancedEncryption.PE.BranchingProgram
open SigabaNeo.Lattices.Algo (encRM decRM val)

/-! ### Monomials -/

section Mono

variable {R : Type} [CommRing R] {n : ℕ}

theorem xInvG_mul_monoX (hn : 0 < n) : xInvG R n * monoX n = 1 := by
  rw [← rhoG_eq_mul]
  apply ext_coefG
  intro i hi
  rw [coefG_rhoG _ hi]
  have hX : ∀ t, t < n → coefG (monoX n : Negacyclic R n) t =
      (if 1 % (2 * n) = t then 1 else 0) - (if 1 % (2 * n) = t + n then 1 else 0) := by
    intro t ht; simp [coefG, ht, monoX, mono, monoCoeffs]
  have h1 : coefG (1 : Negacyclic R n) i = if i = 0 then 1 else 0 := by
    simp [coefG, hi, Negacyclic.coeffs_one]
  rw [h1]
  rcases Nat.lt_or_ge 1 n with h | h
  · have hm : 1 % (2 * n) = 1 := Nat.mod_eq_of_lt (by omega)
    by_cases hi1 : i + 1 < n
    · rw [if_pos hi1, hX _ hi1, hm]
      split_ifs <;> first | omega | simp
    · rw [if_neg hi1, hX 0 (by omega), hm]
      have hi0 : i ≠ 0 := by omega
      simp only [hi0, ↓reduceIte, if_neg (show (1 : ℕ) ≠ 0 + n by omega),
        if_neg (show (1 : ℕ) ≠ 0 by omega), sub_zero, neg_zero]
  · have hn1 : n = 1 := by omega
    subst hn1
    have hi0 : i = 0 := by omega
    subst hi0
    simp [hX]

theorem monoX_pow_two_n_sub_one (hn : 0 < n) : (monoX n : Negacyclic R n) ^ (2 * n - 1) = xInvG R n := by
  have h := xInvG_mul_monoX (R := R) hn
  calc (monoX n : Negacyclic R n) ^ (2 * n - 1)
      = (monoX n) ^ (2 * n - 1) * (xInvG R n * monoX n) := by rw [h, mul_one]
    _ = xInvG R n * (monoX n) ^ (2 * n - 1 + 1) := by ring
    _ = xInvG R n := by rw [Nat.sub_add_cancel (by omega), monoX_pow_two_n, mul_one]

theorem monoX_pow_eq_xInvG_pow (hn : 0 < n) {L c m : ℕ} (h : L + c = m) :
    (monoX n : Negacyclic R n) ^ L = xInvG R n ^ c * (monoX n) ^ m := by
  rw [← h, pow_add]
  have h1 := xInvG_mul_monoX (R := R) hn
  calc (monoX n : Negacyclic R n) ^ L = monoX n ^ L * (xInvG R n * monoX n) ^ c := by
        rw [h1, one_pow, mul_one]
    _ = _ := by ring

end Mono

/-! ### Table entries -/

theorem val_take_add_cmpl : ∀ (l : List Bool) (m : ℕ), val (l.take m) + cmpl l m = 2 ^ m - 1
  | _, 0 => by simp [cmpl]
  | [], m + 1 => by
    simp only [List.take_nil, Algo.val_nil, zero_add, cmpl, List.getD_nil]
    simp only [Bool.false_eq_true, ↓reduceIte]
    have := Nat.geomSum_eq (m := 2) (by norm_num) (m + 1)
    omega
  | x :: l, m + 1 => by
    have ih := val_take_add_cmpl l m
    have hc : cmpl (x :: l) (m + 1) = (if x then 0 else 1) + 2 * cmpl l m := by
      unfold cmpl
      rw [Finset.sum_range_succ', Finset.mul_sum]
      simp only [List.getD_cons_succ, List.getD_cons_zero, pow_zero]
      rw [add_comm]
      congr 1
      refine Finset.sum_congr rfl fun i _ => ?_
      split_ifs <;> ring
    rw [List.take_succ_cons, Algo.val_cons, hc]
    have : 1 ≤ 2 ^ m := Nat.one_le_two_pow
    cases x <;> simp <;> rw [pow_succ] <;> omega

/-! ### `α G` -/

variable (D : Dims)

theorem smul_G_eq_gM (α : Rg D) :
    (fun (a : Fin 2) (c : Fin 2 × Fin D.K) => (α • (setting D).G) a c) = gM (N := D.N) (K := D.K) α := by
  funext a c
  have h := G_apply (S := setting D) a c
  change α * (setting D).G a c = gM α a c
  rw [h]
  simp only [gM]
  split_ifs
  · show α * algebraMap (ZMod D.q) (Rg D) (2 ^ (c.2 : ℕ)) = _
    rw [map_pow, map_ofNat, mul_comm]
  · simp

end AdvancedEncryption.ExpLUT.Prog

namespace AdvancedEncryption.ExpLUT.Prog

open SigabaNeo SigabaNeo.Lattices SigabaNeo.Lattices.Algo.NegaG SigabaNeo.Tape SigabaNeo.Tape.MVM
  Matrix Cslib AdvancedEncryption.PE AdvancedEncryption.PE.BranchingProgram
open SigabaNeo.Lattices.Algo (encRM decRM val)

variable (D : Dims)

/-! ### The data of `EvalPK` as VM families -/

/-- `g = 1 + 2N/W`. -/
abbrev gD : ℕ := gGen D.N (2 ^ D.b)

theorem odd_gD : Odd (gD D) := odd_gGen D.W_dvd

/-- `H_{g_t}` (zero for `t ≥ b`). -/
noncomputable def HfK {ι : Type} (mpk : MPK (setting D) (Wb D) (Jh D) ι) (t : ℕ) : Fin 2 → Fin 2 × Fin D.K → Rq D.N D.K :=
  fun a c => (evalPub (helperMap D) mpk).aut.Hf t a c

/-- `H_{g_t⁻¹}` (zero for `t ≥ b`). -/
noncomputable def HiK {ι : Type} (mpk : MPK (setting D) (Wb D) (Jh D) ι) (t : ℕ) : Fin 2 → Fin 2 × Fin D.K → Rq D.N D.K :=
  fun a c => (evalPub (helperMap D) mpk).aut.Hi t a c

/-- `A^aut_t` (zero for `t ≥ b`). -/
noncomputable def AaK {ι : Type} (mpk : MPK (setting D) (Wb D) (Jh D) ι) (t : ℕ) : DigI D.K → Fin 2 → Fin 2 × Fin D.K → Rq D.N D.K :=
  fun d a c => (evalPub (helperMap D) mpk).aut.Aaut t d a c

/-! ### The rounds are the chains -/

theorem kf_setting (t : ℕ) : (setting D).kf t = gD D ^ (2 ^ t) := rfl

theorem bitChain_autPK {ι : Type} (mpk : MPK (setting D) (Wb D) (Jh D) ι) (B : Matrix (Fin 2) (Col (setting D).τ) (Rg D)) :
    ∀ t j : ℕ, (fun (a : Fin 2) (c : Fin 2 × Fin D.K) => bitChain (fun s M => autPK (setting D) ((setting D).kf s)
      ((evalPub (helperMap D) mpk).aut.Hf s) ((evalPub (helperMap D) mpk).aut.Aaut s) M) t j B a c) =
      chainM (N := D.N) (K := D.K) (gD D) (HfK D mpk) (AaK D mpk) t j (fun a c => B a c)
  | 0, j => rfl
  | t + 1, j => by
    rw [chainM_succ, ← bitChain_autPK mpk B t j]
    by_cases h : j.testBit t
    · simp only [bitChain, h, ↓reduceIte]
      rw [autPK_eq D (by rw [kf_setting]; exact (odd_gD D).pow)]
      show ginvMulm _ (mulPKm (fun a c => aut D.N _ _) _) = ginvMulm _ (mulPKm _ _)
      congr 2
      funext a' c'
      rw [aut_iterate D (odd_gD D), kf_setting]
    · simp only [bitChain, h, Bool.false_eq_true, ↓reduceIte]

theorem roundsPK_eq_chainM {ι : Type} (mpk : MPK (setting D) (Wb D) (Jh D) ι) (B : Matrix (Fin 2) (Col (setting D).τ) (Rg D)) (j : ℕ)
    (hj : j < 2 ^ D.b) :
    (fun (a : Fin 2) (c : Fin 2 × Fin D.K) =>
      roundsPK (evalPub (helperMap D) mpk).aut B (setting D).b j a c) =
      chainM (N := D.N) (K := D.K) (gD D) (HfK D mpk) (AaK D mpk) D.b j (fun a c => B a c) := by
  have h := roundsPK_eq_bitChain (S := setting D) (evalPub (helperMap D) mpk).aut B (setting D).b j hj
  exact (congrArg (fun M : Matrix (Fin 2) (Col (setting D).τ) (Rg D) =>
    fun (a : Fin 2) (c : Fin 2 × Fin D.K) => M a c) h).trans
    (bitChain_autPK D mpk B D.b j)

/-! ### The coefficients -/

theorem aut_xInvG (j : ℕ) :
    (aut D.N (gD D))^[j] (xInvG (ZMod (2 ^ D.K - 1)) D.N) =
      (setting D).E.σ ((setting D).idx j) ((setting D).E.X ^ (2 * (setting D).E.n - 1)) := by
  rw [aut_iterate D (odd_gD D)]
  show _ = autσ D.N (gD D ^ j) (monoX D.N ^ (2 * D.N - 1))
  rw [autσ_of_odd ((odd_gD D).pow), monoX_pow_two_n_sub_one D.N_pos]

theorem winv_mul (x : Rg D) :
    (setting D).E.Winv * x = (2 : ZMod (2 ^ D.K - 1)) ^ (D.K - D.b) • x := by
  show algebraMap (ZMod D.q) (Rg D) ((2 : ZMod D.q) ^ (D.K - D.b)) * x = _
  rw [← Algebra.smul_def]

end AdvancedEncryption.ExpLUT.Prog
