import MxxImplPEExpLUT.Core.ExpLUT.Prog.KeySizeBasic
import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerKeyCoinCost

namespace AdvancedEncryption.ExpLUT.LayerFamily
open SigabaNeo SigabaNeo.Encode SigabaNeo.Lattices SigabaNeo.Lattices.Algo
  SigabaNeo.Tape SigabaNeo.Tape.MVM AdvancedEncryption.ExpLUT.Prog

set_option maxRecDepth 10000

private theorem cons_size (p q : Code) : (compile (.seq p q)).size = (compile p).size + (compile q).size := rfl

/-- Each radius bit is one compiled append before the remaining literal. -/
private theorem emit_states_lower (dst : Fin 64) : ∀ bs : List Bool,
    bs.length ≤ (compile (emitBitsC dst bs)).size
  | [] => Nat.zero_le _
  | b::bs => by
    have leaf (src : Fin 64) : 1 ≤ (compile (.app dst src)).size := by
      simp only [compile]; split <;> simp only [XProg.size_frame,XProg.size_prog] <;> decide +kernel
    exact (Nat.succ_le_succ (emit_states_lower dst bs)).trans
      (by change _ ≤ (compile (.app dst _)).size + _; have := leaf (if b then 5 else rB1); omega)

private theorem radius_weight (N K e r : ℕ) (hN : N < 2^e) :
    codeWeight (radiusC N K r) ≤ K + 3*e+12 := by
  have emit := weight_emitBitsC rRR (encM K (r : ZMod (2^K-1)))
  have count := weight_natC_bits 2 rB1 e N hN
  simp only [length_encM] at emit
  simp only [radiusC,bitsC,repAppC,codeWeight,emit]; omega

private theorem acceptance_weight (D : Dims) (B r e : ℕ)
    (hN : D.N < 2^e) (hB : B < 2^e) (hK : D.K < 2^e)
    (hP : nPI D < 2^e) (hKey : codecSize (keyEnc D) < 2^e) :
    codeWeight (acceptC D B r) ≤ D.K + 15*e+119 := by
  have radius := radius_weight D.N D.K e r hN
  have bits := weight_natC_bits rTBk rB1 e B hB
  have pad := weight_natC_bits rTKB rB1 e _ ((Nat.sub_le D.K B).trans_lt hK)
  have points := weight_natC_bits rQc rB1 e _ hP
  have key := weight_natC_bits 19 rB1 e _ hKey
  have box : codeWeight boxFamilyC ≤ 100 := by decide +kernel
  simp only [acceptC,acceptInitC,codeWeight]
  change codeWeight (radiusC D.N D.K r) + (codeWeight (natC rTBk rB1 B) +
    (codeWeight (natC rTKB rB1 (D.K-B)) + (1+codeWeight (natC rQc rB1 (nPI D))))) +
    (codeWeight boxFamilyC + (1+codeWeight (natC 19 rB1 (codecSize (keyEnc D)))+1)) ≤ _
  omega

private theorem key_bits_upper (b n : ℕ) :
    let D := dimensions b n
    codecSize (keyEnc D) ≤ 2^(22*unitSize b n) := by
  intro D
  change (Enum.list (α := KColt D)).length*(D.N*D.K) ≤ _
  have eq := Fintype.card_congr (enumEquiv (KColt D))
  rw [Fintype.card_fin] at eq
  have cols : (Enum.list (α := KColt D)).length ≤ 2^(16*unitSize b n) :=
    eq.symm.le.trans (key_columns_upper b n)
  have prod := Nat.mul_le_mul cols (Nat.mul_le_mul (ring_upper b n) (digits_upper b n))
  exact prod.trans_eq (by rw [←pow_add,←pow_add]; congr 1; omega)

private theorem acceptance_states_lower (D : Dims) (B r : ℕ) :
    D.K ≤ (compile (acceptC D B r)).size := by
  have h := emit_states_lower rRR (encM D.K (r : ZMod (2^D.K-1)))
  rw [length_encM] at h
  simp only [acceptC,acceptInitC,radiusC,cons_size]
  omega

/-- The acceptance program has quadratic compiled state count. The radius
contributes K literal bits, while all unary counters have short binary programs. -/
theorem acceptance_states (b : ℕ) :
    let D := dimensions b
    let states n := (compile (acceptC (D n) (boxBits b n) (acceptRadius b n))).size
    PolyCost states 2 ∧ ∀ n, (D n).K ≤ states n := by
  intro D states
  let e n := 22*unitSize b n+1
  have hu : PolyCost (unitSize b) 1 := ⟨b+16,fun n => by simp [unitSize]⟩
  have hk : PolyCost (fun n => (D n).K) 2 := (PolyCost.const 1024).mul (hu.pow 2)
  have he : PolyCost e 1 := ((PolyCost.const 22).mul hu).add (PolyCost.const 1)
  constructor
  · apply ((PolyCost.const 100000).mul ((hk.add ((PolyCost.const 15).mul he)).add (PolyCost.const 119))).mono
    intro n
    have less (a : ℕ) (ha : a ≤ 22*unitSize b n) : 2^a < 2^e n :=
      Nat.pow_lt_pow_right (by decide) (by dsimp [e]; omega)
    have hK := (digits_upper b n).trans_lt (less _ (by omega))
    have hB : boxBits b n ≤ (D n).K := by
      change 256*(unitSize b n)^2 ≤ 1024*(unitSize b n)^2
      omega
    have points : nPI (D n) ≤ 2^(16*unitSize b n) := by
      have eq := Fintype.card_congr (enumEquiv (PIdxD (D n)))
      rw [Fintype.card_fin] at eq
      have sub : Fintype.card (PIdxD (D n)) ≤ Fintype.card (KColt (D n)) := by
        simp only [PIdxD,KColt,PIdx,KCol,BCol,Fintype.card_sum,Fintype.card_prod]
        rw [Nat.mul_add]; omega
      exact eq.symm.le.trans (sub.trans (key_columns_upper b n))
    exact (size_compile_weight _).trans (Nat.mul_le_mul_left _ (acceptance_weight _ _ _ _
      ((ring_upper b n).trans_lt (less _ (by omega))) (hB.trans_lt hK) hK
      (points.trans_lt (less _ (by omega))) ((key_bits_upper b n).trans_lt (less _ le_rfl))))
  · exact fun n => acceptance_states_lower (D n) _ _

theorem acceptance_states_tight (S : ℕ) :
    TightCost (fun t => let n := t+1; let b := address S
      (compile (acceptC (dimensions b n) (boxBits b n) (acceptRadius b n))).size)
      (.polynomial 2 (by decide)) := by
  let b := address S
  obtain ⟨upper,lower⟩ := acceptance_states b
  apply TightCost.of_polynomial _ (upper.succIndex.costLe (by decide)) 1
  apply Filter.Eventually.of_forall
  intro t
  have hu : t ≤ unitSize b (t+1) := (Nat.le_succ t).trans
    ((Nat.le_succ _).trans (Nat.le_mul_of_pos_left _ (by omega : 0 < b+16)))
  have bound := (Nat.pow_le_pow_left hu 2).trans ((Nat.le_mul_of_pos_left _ (by decide : 0 < 1024)).trans
    (lower (t+1)))
  rw [one_mul]
  convert (show (t:ℝ)^2 ≤ (((compile (acceptC (dimensions b (t+1)) (boxBits b (t+1))
    (acceptRadius b (t+1)))).size : ℕ):ℝ) from by exact_mod_cast bound) using 1
  norm_num

end AdvancedEncryption.ExpLUT.LayerFamily
