import MxxImplPEExpLUT.Core.RingBTVW.LayerSetupLower
import MxxImplPEExpLUT.Core.RingBTVW.Prog.TightConf

/-! Per-tape clock certificate including all eight public attribute bits per layer. -/
namespace AdvancedEncryption.RingBTVW.LayerProgram.SetupBounds

open SigabaNeo SigabaNeo.Encode SigabaNeo.Tape SigabaNeo.Tape.XProg SigabaNeo.Tape.Sym
open AdvancedEncryption.RingBTVW.Prog AdvancedEncryption.RingBTVW.Prog.TightS

variable {N K k : ℕ} (n : ℕ) (hk : 2^K < 2^k) (c : Conf N K k) (X : ChiSampler c)

def environment (nI G0 : ℕ) : List ℕ := [0, N, K, k, c.d, nI, G0, X.B.a, X.B.s, (8*n)]

theorem environment_dimensions (nI G0 : ℕ) : HN N K k (environment n c X nI G0) := ⟨rfl, rfl, rfl⟩

theorem eval_scratch (nI G0 : ℕ) : pEval (environment n c X nI G0) Sp =
    G0 + c.d * (N * K) + 2 * k * (N * K) + N + 2 * k * N + 8 * (N ^ 2 * K * k ^ 3 * (8*n)) + N * K := by
  simp [Sp, environment, pN, pNK, pdNK, p2kNK, p2kN, pBj, vG0, mq, pEval, mEval]; try ring

theorem eval_trapdoor (nI G0 : ℕ) : pEval (environment n c X nI G0) S3 =
    pEval (environment n c X nI G0) Sp + N * X.B.s := by
  simp [S3, environment, pNXs, mq, pEval, mEval]; try ring

theorem eval_errors (nI G0 : ℕ) : pEval (environment n c X nI G0) S4 =
    pEval (environment n c X nI G0) Sp + N * X.B.s + 2 * k * N * X.B.s := by
  simp [S4, S3, environment, pNXs, p2kNXs, mq, pEval, mEval]; try ring

private theorem rows : arrayBits (N := N) n hk = 8*(N^2*K*k^3*(8*n)) := by
  rw [public_array_length]; ring

def programClock (nI G0 : ℕ) : ℕ :=
  (bCoins (nRowD N K c.d)).T (bnd (environment n c X nI G0) σS0 (eB0 0)) (pEval (environment n c X nI G0) Sp) +
  ((bCoins (nRowC N K k)).T (bnd (environment n c X nI G0) σS1 (eAa 0)) (pEval (environment n c X nI G0) Sp) +
  ((X.B.count N).T (bnd (environment n c X nI G0) σS2 (eTt 0)) (pEval (environment n c X nI G0) Sp) +
  ((X.B.count ((Enum.list (α := RingBTVW.Fresh.Col k)).length * N)).T (bnd (environment n c X nI G0) σS3 (eEe 0))
    (pEval (environment n c X nI G0) S3) +
  ((bCoins (arrayBits (N := N) n hk)).T (bnd (environment n c X nI G0) σS4 (eBj 0)) (pEval (environment n c X nI G0) S4) +
  ((bCoins (N * K)).T (bnd (environment n c X nI G0) σS5 (ePp 0)) (pEval (environment n c X nI G0) S4) +
  detCostT (environment n c X nI G0))))))

set_option maxHeartbeats 4000000 in
set_option maxRecDepth 100000 in
/-- **The per-tape bounds of `setupP`.** -/
theorem bounds (nI G0 : ℕ) (hG1 : 1 ≤ G0) (hGS : X.B.S₀ ≤ G0) :
    VB (setupProgram n hk c X) (bnd (environment n c X nI G0) σS0) (programClock n hk c X nI G0)
      (bnd (environment n c X nI G0) D17) := by
  set ρ := environment n c X nI G0 with hρ
  have eSp := eval_scratch n c X nI G0
  have eS3 := eval_trapdoor n c X nI G0
  have eS4 := eval_errors n c X nI G0
  rw [← hρ] at eSp eS3 eS4
  have hH : HN N K k ρ := environment_dimensions n c X nI G0
  obtain ⟨k1, k2, k3, k4, k5, k6⟩ := chk_smp
  have z : ∀ σ : Asg, ∀ o : ℕ, aGet σ o = [] → pEval ρ (aGet σ o) = 0 := fun σ o h => by
    rw [h]; rfl
  have eA : ∀ x : ℕ, x * 1 = x := fun x => Nat.mul_one x
  -- the samplers
  have s1 := vb_smpS eB0 (atbb_coinsF (nRowD N K c.d)) ρ σS0 σS1 Sp pdNK [] k1
    (by show max 1 _ ≤ _; rw [eSp, nRowD_eq]; omega)
    (by show _ * 1 ≤ _; rw [nRowD_eq]; simp [hρ, environment, pdNK, mq, pEval, mEval]; ring_nf; omega)
    (by show _ * 0 ≤ _; simp)
  have s2 := vb_smpS eAa (atbb_coinsF (nRowC N K k)) ρ σS1 σS2 Sp p2kNK [] k2
    (by show max 1 _ ≤ _; rw [eSp, nRowC_eq]; omega)
    (by show _ * 1 ≤ _; rw [nRowC_eq]; simp [hρ, environment, p2kNK, mq, pEval, mEval]; ring_nf; omega)
    (by show _ * 0 ≤ _; simp)
  have s3 := vb_smpS eTt (atbb_repF X.atb X.pres6 N) ρ σS2 σS3 Sp pNXa pNXs k3
    (by show max X.B.S₀ N ≤ _; rw [eSp]; omega)
    (by show N * X.B.a ≤ _; simp [hρ, environment, pNXa, mq, pEval, mEval])
    (by show N * X.B.s ≤ _; simp [hρ, environment, pNXs, mq, pEval, mEval])
  have s4 := vb_smpS eEe (atbb_repF X.atb X.pres6 ((Enum.list (α := RingBTVW.Fresh.Col k)).length * N)) ρ σS3 σS4 S3 p2kNXa p2kNXs k4
    (by show max X.B.S₀ _ ≤ _; rw [eS3, eSp, nCol_eq]; omega)
    (by show _ * X.B.a ≤ _; rw [nCol_eq]; simp [hρ, environment, p2kNXa, mq, pEval, mEval]; ring_nf; omega)
    (by show _ * X.B.s ≤ _; rw [nCol_eq]; simp [hρ, environment, p2kNXs, mq, pEval, mEval]; ring_nf; omega)
  have s5 := vb_smpS eBj (atbb_coinsF (arrayBits (N := N) n hk)) ρ σS4 σS5 S4 pBj [] k5
    (by show max 1 _ ≤ _; rw [eS4, eSp, rows n hk]; omega)
    (by show _ * 1 ≤ _; rw [rows n hk]; simp [hρ, environment, pBj, mq, pEval, mEval]; ring_nf; omega)
    (by show _ * 0 ≤ _; simp)
  have s6 := vb_smpS4 ePp (N * K) ρ σS5 σS6 S4 pNK [] pNK k6
    (by show max 1 _ ≤ _; rw [eS4, eSp]; omega)
    (by show _ * 1 ≤ _; simp [hρ, environment, pNK, mq, pEval, mEval])
    (by show _ * 0 ≤ _; simp)
    (by simp [hρ, environment, pNK, mq, pEval, mEval])
  -- the deterministic part
  obtain ⟨q1, q4, q5, q8, q9⟩ := chk_copy
  obtain ⟨a1, a2, a3, a4, a5, a6, a7, a8, f1, f2⟩ := chk_app
  simp only [appChk, frChk, Bool.and_eq_true] at a1 a2 a3 a4 a5 a6 a7 a8 f1 f2
  have d1 := vb_copyS 0 83 ρ σS6 (aMax σS6) q1
  have d2 := vb_appCS 84 ρ D1 (appM D1 84) a1.1 a1.2
  have d3 := vb_appCS 85 ρ D2 (appM D2 85) a2.1 a2.2
  have d4 := vb_xcheck (XAst.fcall (H := HN N K k) e82 (c0P 0 (2 * k * (N * K)) (2 * k) N K)
    TightC0.σ0 TightC0.claim cC0P (θC0 G4 D3) (hS_c0 G4 D3))
    (xcheck_fcall _ _ _ _ _ _ _ _ _ _ chk_c0) D_length.1 ρ hH
  have d5 := vb_copyS 92 0 ρ D4 (aMax D4) q4
  have d6 := vb_copyS 0 83 ρ D5 (aMax D5) q5
  have d7 := vb_appCS 92 ρ D6 (appM D6 92) a3.1 a3.2
  have d8 := vb_xcheck (XAst.fcall (H := HN N K k) e82 (b1P N K k)
    TightB1.σ0 TightB1.claim cB1P (θB1 G8 D7) (hS_b1 G8 D7))
    (xcheck_fcall _ _ _ _ _ _ _ _ _ _ chk_b1) D_length.2 ρ hH
  have d9 := vb_copyS 92 0 ρ D8 (aMax D8) q8
  have d10 := vb_copyS 0 82 ρ D9 (aMax D9) q9
  have d11 := vb_appCS 92 ρ D10 (appM D10 92) a4.1 a4.2
  have d12 := vb_appCS 86 ρ D11 (appM D11 86) a5.1 a5.2
  have d13 := vb_appCS 87 ρ D12 (appM D12 87) a6.1 a6.2
  have d14 := vb_frS ρ D13 (frM D13) f1.1 f1.2
  have d15 := vb_appCS 85 ρ D14 (appM D14 85) a7.1 a7.2
  have d16 := vb_appCS 84 ρ D15 (appM D15 84) a8.1 a8.2
  have d17 := vb_frS ρ D16 (frM D16) f2.1 f2.2
  have h := s1.seq (s2.seq (s3.seq (s4.seq (s5.seq (s6.seq (d1.seq (d2.seq (d3.seq (d4.seq
    (d5.seq (d6.seq (d7.seq (d8.seq (d9.seq (d10.seq (d11.seq (d12.seq (d13.seq (d14.seq
    (d15.seq (d16.seq d17)))))))))))))))))))))
  exact h

set_option maxRecDepth 100000 in
theorem programClock_le (nI G0 : ℕ) {w E : ℕ} (hLin : Lin X.B.T w E) :
    programClock n hk c X nI G0 ≤
      countT (c.d * (N * K)) 1 0 tCoin 0 (pEval (environment n c X nI G0) Sp) +
      (countT (2 * k * (N * K)) 1 0 tCoin 0 (pEval (environment n c X nI G0) Sp) +
      (lxB N X.B.a X.B.s w E (pEval (environment n c X nI G0) Sp) +
      (lxB (2 * k * N) X.B.a X.B.s w E (pEval (environment n c X nI G0) S3) +
      (countT (8 * (N ^ 2 * K * k ^ 3 * (8*n))) 1 0 tCoin 0 (pEval (environment n c X nI G0) S4) +
      (countT (N * K) 1 0 tCoin 0 (pEval (environment n c X nI G0) S4) + detCostT (environment n c X nI G0)))))) := by
  have x1 := z_bnd (environment n c X nI G0) σS0 (eB0 0) (by decide +kernel)
  have x2 := z_bnd (environment n c X nI G0) σS1 (eAa 0) (by decide +kernel)
  have x3 := z_bnd (environment n c X nI G0) σS2 (eTt 0) (by decide +kernel)
  have x4 := z_bnd (environment n c X nI G0) σS3 (eEe 0) (by decide +kernel)
  have x5 := z_bnd (environment n c X nI G0) σS4 (eBj 0) (by decide +kernel)
  have x6 := z_bnd (environment n c X nI G0) σS5 (ePp 0) (by decide +kernel)
  unfold programClock
  rw [x1, x2, x3, x4, x5, x6]
  have c1 : (bCoins (nRowD N K c.d)).T 0 (pEval (environment n c X nI G0) Sp) =
      countT (c.d * (N * K)) 1 0 tCoin 0 (pEval (environment n c X nI G0) Sp) := by
    rw [← nRowD_eq]; rfl
  have c2 : (bCoins (nRowC N K k)).T 0 (pEval (environment n c X nI G0) Sp) =
      countT (2 * k * (N * K)) 1 0 tCoin 0 (pEval (environment n c X nI G0) Sp) := by
    rw [← nRowC_eq]; rfl
  have c5 : (bCoins (arrayBits (N := N) n hk)).T 0 (pEval (environment n c X nI G0) S4) =
      countT (8 * (N ^ 2 * K * k ^ 3 * (8*n))) 1 0 tCoin 0 (pEval (environment n c X nI G0) S4) := by
    rw [← rows n hk]; rfl
  have c3 := lin_Bcount hLin N 0 (pEval (environment n c X nI G0) Sp)
  have c4 := lin_Bcount hLin ((Enum.list (α := RingBTVW.Fresh.Col k)).length * N) 0
    (pEval (environment n c X nI G0) S3)
  rw [nCol_eq] at c4
  have c6 : (bCoins (N * K)).T 0 (pEval (environment n c X nI G0) S4) =
      countT (N * K) 1 0 tCoin 0 (pEval (environment n c X nI G0) S4) := rfl
  rw [c1, c2, c5, c6, nCol_eq]
  unfold lxB
  gcongr

/-- The loader, six samplers, deterministic assembly, and output tape all use this clock. -/
theorem machine_clock (h G : ℕ) (hG : 1 ≤ G) (threshold : X.B.S₀ ≤ G)
    {w E} (linear : Lin X.B.T w E) :
    ((setupProgram n hk c X).toMachineT 94 91 h).time ≤ setupF N K k c.d h G X.B.a X.B.s w E (8*n) := by
  let ρ := environment n c X h G
  have hin : Tape.Prog.inputBound (94 : Fin 96) h ≤ bnd ρ σS0 := by
    intro t
    simp only [Tape.Prog.inputBound, Function.update_apply]
    split_ifs with he
    · subst he
      change h ≤ pEval ρ (aGet σS0 94)
      rw [show aGet σS0 94 = vnI by decide +kernel]
      simp [ρ,vnI,mq,environment,pEval,mEval]
    · exact Nat.zero_le _
  obtain ⟨ht,hl⟩ := bounds n hk c X h G hG threshold _ hin
  have out := hl (91 : Fin 96)
  rw [setupF_eq]
  apply Nat.add_le_add (Nat.add_le_add_left (ht.trans (programClock_le n hk c X h G linear)) _)
  exact Nat.add_le_add_right (Nat.mul_le_mul_left 2 out) _

end AdvancedEncryption.RingBTVW.LayerProgram.SetupBounds
