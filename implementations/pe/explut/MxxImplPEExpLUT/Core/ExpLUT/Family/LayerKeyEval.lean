import MxxImplPEExpLUT.Core.ExpLUT.Prog.KeyAlgebra
import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerKeyTables

set_option backward.isDefEq.respectTransparency false

namespace AdvancedEncryption.ExpLUT.LayerFamily
open SigabaNeo SigabaNeo.Lattices SigabaNeo.Lattices.Algo.NegaG SigabaNeo.Tape SigabaNeo.Tape.MVM
  Matrix Cslib AdvancedEncryption.PE AdvancedEncryption.PE.BranchingProgram Prog
open SigabaNeo.Lattices.Algo (val)

variable (D : Dims) {S t : ℕ} (hS : 0 < S) (F : Growing.Program S (t+1))

noncomputable def coefficients (i : ℕ) : Rq D.N D.K → Rq D.N D.K :=
  let b := address S
  let C := matrixTableWord hS F
  if i < t then cvA b (2^D.b) D.b (monoX D.N ^ (2^b-1)) (C.drop (b*2^b*i))
  else cvV (2^D.b) D.b (C.drop (b*2^b*t))

theorem coefs_lt (hb : D.b = address S) {i : ℕ} (hi : i < t) (j : ℕ) :
    (GrowingBP.program hS F).coefs (setting D) i j =
      coefficients D hS F i ((aut D.N (gD D))^[j] (xInvG (ZMod (2 ^ D.K - 1)) D.N)) := by
  rw [BP.coefs, ite_eq_left (show i + 1 < (GrowingBP.program hS F).T by show i + 1 < t+1; omega), coefficients,
    ite_eq_left hi, cvA, alphaCoef, ExpRing.alpha, lutCoef_pow, winv_mul, aut_xInvG]
  congr 1
  simp only [sumA, Finset.sum_mul]
  have hW : (setting D).E.W = 2 ^ D.b := rfl
  rw [hW]
  refine Finset.sum_congr rfl fun u hu => ?_
  have hu' : u < 2 ^ address S := by rw [← hb]; exact Finset.mem_range.mp hu
  have entry := matrixTable_transition hS F hi hu'
  change _ = (GrowingBP.program hS F).table i u at entry
  rw [← entry, List.drop_drop]
  have e : address S * (2^address S*i+u) = address S*2^address S*i+address S*u := by ring
  rw [e]
  have h := val_take_add_cmpl ((matrixTableWord hS F).drop (address S*2^address S*i+address S*u)) (address S)
  show monoX D.N ^ _ * _ = _
  rw [monoX_pow_eq_xInvG_pow D.N_pos h]
  ring

theorem coefs_last (hb : D.b = address S) (j : ℕ) :
    (GrowingBP.program hS F).coefs (setting D) t j =
      coefficients D hS F t ((aut D.N (gD D))^[j] (xInvG (ZMod (2 ^ D.K - 1)) D.N)) := by
  rw [BP.coefs, ite_eq_right (show ¬ (t + 1 < (GrowingBP.program hS F).T) by show ¬ (t + 1 < t+1); omega),
    coefficients, ite_eq_right (by omega), cvV, vCoef, ExpRing.vcoef, lutCoef_pow, winv_mul, aut_xInvG]
  congr 1
  simp only [sumV]
  have hW : (setting D).E.W = 2 ^ D.b := rfl
  rw [hW]
  refine Finset.sum_congr rfl fun u hu => ?_
  have hu' : u < 2^address S := by rw [← hb]; exact Finset.mem_range.mp hu
  have out := matrixTable_output hS F u hu'
  change _ = decide ((GrowingBP.program hS F).table t u = 1) at out
  rw [out]
  simp only [BP.table, GrowingBP.program,lt_irrefl,dite_false]
  split_ifs <;> simp_all

/-! ### `EvalPK` -/

theorem coefs_eq (hb : D.b = address S) {i : ℕ} (hi : i < t+1) (j : ℕ) :
    (GrowingBP.program hS F).coefs (setting D) i j =
      coefficients D hS F i ((aut D.N (gD D))^[j] (xInvG (ZMod (2 ^ D.K - 1)) D.N)) := by
  rcases Nat.lt_or_ge i t with h | h
  · exact coefs_lt D hS F hb h j
  · obtain rfl : i = t := by omega
    exact coefs_last D hS F hb j

/-- One table: the VM's sum is `lutPK`. -/
theorem lutPK_eq (hb : D.b = address S) (mpk : MPK (setting D) (Wb D) (Jh D) (Fin (t+1))) {i : ℕ} (hi : i < t+1)
    (B : Matrix (Fin 2) (Col (setting D).τ) (Rg D)) :
    lutPK (evalPub (helperMap D) mpk).aut ((GrowingBP.program hS F).coefs (setting D) i) B =
      Matrix.of (accM (N := D.N) (K := D.K) (coefficients D hS F i) (gD D) (HfK D mpk) (AaK D mpk) D.b
        (fun a c => B a c) (xInvG (ZMod (2 ^ D.K - 1)) D.N) (2 ^ D.b)) := by
  have hW : (setting D).E.W = 2 ^ D.b := rfl
  have h1 : lutPK (evalPub (helperMap D) mpk).aut ((GrowingBP.program hS F).coefs (setting D) i) B =
      ∑ j ∈ Finset.range (2 ^ D.b), Matrix.of (ginvMulm (N := D.N) (K := D.K)
        (chainM (gD D) (HfK D mpk) (AaK D mpk) D.b j (fun a c => B a c))
        (gM (coefficients D hS F i ((aut D.N (gD D))^[j] (xInvG (ZMod (2 ^ D.K - 1)) D.N))))) := by
    unfold lutPK
    rw [hW]
    refine Finset.sum_congr rfl fun j hj => ?_
    have hj' : j < 2 ^ D.b := Finset.mem_range.mp hj
    rw [smulPK, mul_ginv_eq D, smul_G_eq_gM D, roundsPK_eq_chainM D mpk B j hj',
      coefs_eq D hS F hb hi j]
  rw [h1, accM]
  ext a c
  simp [Matrix.sum_apply, Finset.sum_apply]

/-- **The VM's `EvalPK` is `keyPK`**, step by step. -/
theorem evalPKAt_eq (hb : D.b = address S) (mpk : MPK (setting D) (Wb D) (Jh D) (Fin (t+1))) : ∀ i ≤ t+1,
    (fun a c => evalPKAt (GrowingBP.program hS F) (evalPub (helperMap D) mpk) i a c) =
      evalVM (N := D.N) (K := D.K) (coefficients D hS F) (gD D) (HfK D mpk) (AaK D mpk) D.b
        (xInvG (ZMod (2 ^ D.K - 1)) D.N) (2 ^ D.b) (fun i d a c => mpk.Ain ((GrowingBP.program hS F).read i) d a c) (fun a c => mpk.A0 a c) i
  | 0, _ => rfl
  | i + 1, hi => by
    have ih := evalPKAt_eq hb mpk i (by omega)
    simp only [evalPKAt]
    rw [lutPK_eq D hS F hb mpk (by omega), evalVM, ← ih, mulPK_eq_mulPKm]
    rfl

/-- **The VM's `EvalPK` is `A_F = keyPK mpk (GrowingBP.program hS F)`.** -/
theorem keyPK_eq_evalVM (hb : D.b = address S) (mpk : MPK (setting D) (Wb D) (Jh D) (Fin (t+1))) :
    (fun a c => keyPK (helperMap D) mpk (GrowingBP.program hS F) a c) =
      evalVM (N := D.N) (K := D.K) (coefficients D hS F) (gD D) (HfK D mpk) (AaK D mpk) D.b
        (xInvG (ZMod (2 ^ D.K - 1)) D.N) (2 ^ D.b) (fun i d a c => mpk.Ain ((GrowingBP.program hS F).read i) d a c) (fun a c => mpk.A0 a c) (t+1) :=
  evalPKAt_eq D hS F hb mpk (t+1) le_rfl

/-- Starting on the matrix evaluator's input registers, its actual register program
computes the scheme's public key matrix for all positive layer counts. -/
theorem exec_evalC_keyPK (hb : D.b = address S) (hn : 2^D.b ≤ D.q)
    (mpk : MPK (setting D) (Wb D) (Jh D) (Fin (t+1))) (w : St)
    (hi : StepIn w (gD D) D.b (2^D.b) (address S*2^address S)
      (HfK D mpk) (HiK D mpk) (AaK D mpk) (xInvG (ZMod D.q) D.N))
    (hc : CoefIn (K := D.K) w (address S) (2^D.b) D.b (monoX D.N ^ (2^address S-1)))
    (ha : w rA = encL D.N D.K (matL mpk.A0))
    (hs : w rAinS = encL D.N D.K (ainL
      (fun i d a c => mpk.Ain ((GrowingBP.program hS F).read i) d a c) (List.range (t+1))))
    (hp : w rCs = matrixTableWord hS F) (ht : w rTransitions = List.replicate t false) :
    exec D.N D.K evalC w rA =
      encL D.N D.K (matL (keyPK (helperMap D) mpk (GrowingBP.program hS F))) := by
  have run := exec_evalC t D.N_pos D.K_pos w _ _ _ _ _ (odd_gD D).pos D.hb hn
    _ _ _ _ _ hi hc _ _ _ ha hs hp ht
  exact run.trans (congrArg (fun A => encL D.N D.K (matL A))
    (keyPK_eq_evalVM D hS F hb mpk)).symm

end AdvancedEncryption.ExpLUT.LayerFamily
