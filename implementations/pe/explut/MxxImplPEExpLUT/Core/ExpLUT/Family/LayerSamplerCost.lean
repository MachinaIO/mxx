import MxxImplPEExpLUT.Core.ExpLUT.Prog.SetupConf
import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerParserCost
import MxxImplPEExpLUT.Core.ExpLUT.Prog.EncSamplerTime
import MxxImplPEExpLUT.Core.RingBTVW.Prog.CostConf

/-! Clock and tape bounds for the coin sampler of positive-layer encryption. -/
namespace AdvancedEncryption.ExpLUT.LayerFamily
open SigabaNeo SigabaNeo.Tape SigabaNeo.Tape.XProg SigabaNeo.Encode Prog
open AdvancedEncryption.RingBTVW.Prog

private def blocks (K e small flood last : ℕ) : Bnd :=
  ((bCbd 16 6 K).count small).seq (((bEntF K e).count flood).seq ((bCbd 16 6 K).count last))

private theorem cbd_width (K : ℕ) (h : 6 ≤ K) : (bCbd 16 6 K).a = K := by
  simp [bCbd, Bnd.seq, Bnd.rep_a, bChain_a _ _ h, bCoin2, bStep, Bnd.ite, Bnd.prim]

private theorem cbd_scratch (K : ℕ) : (bCbd 16 6 K).s = 64 := by
  simp [bCbd, Bnd.seq, Bnd.rep_s, bChain_s, bCoin2, bStep, Bnd.ite, Bnd.prim]

private theorem cbd_threshold (K : ℕ) (hK : 6 ≤ K) : (bCbd 16 6 K).S₀ ≤ K := by
  have h₁ := Bnd.rep_S₀_le bCoin2 (16+16)
  have h₂ := Bnd.rep_S₀_le (Bnd.prim 0 1) 16
  have h₃ := Bnd.rep_S₀_le bStep 16
  have h₄ := Bnd.rep_S₀_le (((Bnd.prim 0 0).ite (Bnd.prim 0 0)).seq (Bnd.prim 0 0)) 16
  have h₅ := bChain_S₀_le K 6 (16+16)
  simp only [bCbd,Bnd.seq,bCoin2,bStep,Bnd.prim,Bnd.ite] at *
  omega

private def factor (K : ℕ) := 1000000*(K+1)

private theorem cbd_linear (K : ℕ) : Lin (bCbd 16 6 K).T (factor K) (factor K) := by
  have hC := lin_bChain K 6 (lin_bLeaf _ 6) (16+16)
  have hD := lin_Bseq (lin_Bite (lin_Bprim 0 0) (lin_Bprim 0 0)) (lin_Bprim 0 0)
  have h := lin_Bseq (lin_Brep lin_bCoin2 (16+16)) (lin_Bseq (lin_Brep (lin_Bprim 0 1) 16)
    (lin_Bseq (lin_Brep lin_bStep 16) (lin_Bseq (lin_Brep hD 16) hC)))
  apply h.mono <;> simp only [Bnd.rep_a,Bnd.rep_s,bCoin2,bStep,Bnd.ite,Bnd.seq,Bnd.prim,factor] <;> omega

private def allowance (K small flood last : ℕ) :=
  10000000*(small+flood+last+1)*(K+65)

private theorem blocks_bounds (K e a b c : ℕ) (hK : 6 ≤ K) :
    let B := blocks K e a b c
    let U := allowance K a b c
    B.S₀ ≤ U ∧ B.a ≤ U ∧ B.s ≤ U ∧ Lin B.T U U := by
  have fwidth : (bEntF K e).a = K := by rw [(bEntF_as K e).1]; omega
  have fs : (bEntF K e).s = 0 := by rw [(bEntF_as K e).2]; simp
  have fth : (bEntF K e).S₀ ≤ K := by
    simp only [bEntF,bCoins,bZeros,Bnd.seq,Bnd.count,bCoin,Bnd.prim]
    omega
  have fLin : Lin (bEntF K e).T (factor K) (factor K) :=
    (lin_bEntF K e).mono (by unfold factor; omega) (by unfold factor; omega)
  have lin := lin_Bseq (lin_Bcount (cbd_linear K) a)
    (lin_Bseq (lin_Bcount fLin b) (lin_Bcount (cbd_linear K) c))
  have th := cbd_threshold K hK
  dsimp only
  refine ⟨?_, ?_, ?_, lin.mono ?_ ?_⟩
  all_goals simp only [blocks,Bnd.seq,Bnd.count,cbd_width K hK,cbd_scratch,fwidth,fs,
    allowance,factor, max_le_iff]
  all_goals (ring_nf; omega)

def coinsAllowance (D : Dims) (n : ℕ) := allowance D.K
  (nEncSmall D * D.N) (EncW.Layer.nFl D n * D.N) D.N

theorem coinsAllowance_counts (D : Dims) (n : ℕ) :
    nEncSmall D*D.N + EncW.Layer.nFl D n*D.N + D.N ≤ coinsAllowance D n := by
  exact (Nat.le_succ _).trans ((Nat.le_mul_of_pos_left _ (by decide : 0 < 10000000)).trans
    (Nat.le_mul_of_pos_right _ (by omega : 0 < D.K+65)))

theorem coins_bounds (D : Dims) (n e M : ℕ) (hK : 6 ≤ D.K) (l : Fin 7 → ℕ)
    (fit : ∀ i, l i ≤ M) :
    let U := coinsAllowance D n
    let p := EncW.Layer.encCoinsP D n 16 6 e
    p.timeBoundT l ≤ U*(2*M+2*U) ∧ ∀ i, p.lenBoundT l i ≤ M+2*U := by
  let U := coinsAllowance D n
  let B := blocks D.K e (nEncSmall D*D.N) (EncW.Layer.nFl D n*D.N) D.N
  have cert : ATBb (EncW.Layer.encCoinsP D n 16 6 e) B :=
    (atbb_repF (atbb_cbdPM 16 6 D.K) (preserves_cbdPM 16 6 D.K (by simp [Outside])) _).seq
      ((atbb_repF (atbb_entF D.K e) (preserves6_entF D.K e) _).seq
        (atbb_repF (atbb_cbdPM 16 6 D.K) (preserves_cbdPM 16 6 D.K (by simp [Outside])) _))
  obtain ⟨hth,ha,hs,ht⟩ := blocks_bounds D.K e (nEncSmall D*D.N) (EncW.Layer.nFl D n*D.N) D.N hK
  have h := cert M (M+U) (hth.trans (Nat.le_add_left ..))
  have shape : l ≤ shp (0 : Fin 7) M (M+U) := by intro i; have := fit i; simp [shp]; split_ifs <;> omega
  dsimp only
  constructor
  · apply ((XProg.timeBoundT_mono _ shape).trans h.1).trans
    exact (ht M (M+U)).trans_eq (by change U*(_+_+U) = U*_; ring)
  · intro i
    apply ((XProg.lenBoundT_mono _ shape i).trans (h.2 i)).trans
    change B.a ≤ U at ha
    change B.s ≤ U at hs
    change _ ≤ M+2*U
    simp only [shp]; split_ifs <;> omega

theorem allowance_degree (b : ℕ) :
    PolyCost (fun n => coinsAllowance (dimensions b n) n) 11 := by
  have hN : PolyCost (fun n => (dimensions b n).N) 2 := ⟨_,ring_size_upper b⟩
  have hK : PolyCost (fun n => (dimensions b n).K) 2 :=
    ⟨1024*(b+16)^2, fun n => by change 1024*((b+16)*(n+1))^2 ≤ _; rw [mul_pow, ←mul_assoc]⟩
  have hu : PolyCost (unitSize b) 1 := ⟨b+16, fun n => by simp [unitSize]⟩
  have hm : PolyCost (fun n => (dimensions b n).mb) 4 :=
    ((PolyCost.const 3).mul (hN.mul hK)).add ((PolyCost.const 408).mul hu)
  have hi : PolyCost (fun n : ℕ => n) 1 := PolyCost.index
  simp only [coinsAllowance,allowance,nEncSmall,EncW.Layer.nFl,BCol,Wb,Jh,Col,Dig,
    Prog.len_sum,Enum.length_prod,Prog.len_fin,show ∀ n, (dimensions b n).b = b from fun _ => rfl]
  apply PolyCost.weaken
  · with_reducible repeat' first | assumption | exact PolyCost.const _ | apply PolyCost.add | apply PolyCost.mul
  · decide

def loaded (S : ℕ) (hS : 0 < S) (t : ℕ) := Tape.Prog.inputBound (0 : Fin 326) (encryptionInputBits S hS t)

noncomputable def preparation (S t : ℕ) :=
  EncW.Layer.widePrepare (dimensions (address S) (t+1)) t 16 6 (floodBits (address S) (t+1))

def work (S : ℕ) (hS : 0 < S) (t : ℕ) := 16*encryptionInputBits S hS t +
    2*coinsAllowance (dimensions (address S) (t+1)) (t+1)

theorem work_degree (S : ℕ) (hS : 0 < S) : PolyCost (work S hS) 11 := by
  have shifted := (allowance_degree (address S)).succIndex
  exact ((PolyCost.const 16).mul (encryptionInput_degree S hS)).add ((PolyCost.const 2).mul shifted)

theorem prepare_bounds (S : ℕ) (hS : 0 < S) (t : ℕ) :
    let W := work S hS t
    let L := encryptionInputBits S hS t
    let p := preparation S t
    p.timeBoundT (loaded S hS t) ≤ 4096*(L+1)^2+2*W^2 ∧
      ∀ i, p.lenBoundT (loaded S hS t) i ≤ W := by
  let D := dimensions (address S) (t+1)
  let L := encryptionInputBits S hS t
  let U := coinsAllowance D (t+1)
  let l := loaded S hS t
  have fit : ∀ i, l i ≤ L := by intro i; unfold l loaded Tape.Prog.inputBound; simp only [Function.update_apply,L]; split_ifs <;> omega
  let v := fun j => l (EncW.prepareFrame j)
  have parse := EncW.parser_bounds L v (fun j => fit _)
  have hk : 6 ≤ D.K := by
    have := base_le (address S) (t+1)
    change 6 ≤ 1024*(unitSize (address S) (t+1))^2
    nlinarith
  have coin := coins_bounds D (t+1) (floodBits (address S) (t+1)) (16*L) hk
    (fun j => Tape.Prog.lenBoundT EncIO.parse v (EncIO.sampleFrame j)) (fun j => parse.2 _)
  have inside : ∀ i, XProg.lenBoundT (EncW.Layer.prepare D t 16 6 (floodBits (address S) (t+1))) v i ≤
      16*L+2*U := by
    intro i
    change embedF EncIO.sampleFrame _ _ i ≤ _
    rcases embedF_cases EncIO.sampleFrame _ _ i with h | ⟨j,_,h⟩
    · exact h.2.le.trans ((parse.2 i).trans (Nat.le_add_right ..))
    · exact h.le.trans (coin.2 j)
  constructor
  · apply (Nat.add_le_add parse.1 coin.1).trans
    change _ + U*(2*(16*L)+2*U) ≤ _ + 2*(16*L+2*U)^2
    apply Nat.add_le_add_left
    nlinarith
  · intro i
    change embedF EncW.prepareFrame _ _ i ≤ _
    rcases embedF_cases EncW.prepareFrame _ _ i with h | ⟨j,_,h⟩
    · exact h.2.le.trans ((fit i).trans (by change L ≤ 16*L+2*U; omega))
    · exact h.le.trans (inside j)

theorem preparation_clock_degree (S : ℕ) (hS : 0 < S) :
    PolyCost (fun t => (preparation S t).timeBoundT (loaded S hS t)) 22 :=
  ((((PolyCost.const 4096).mul (((encryptionInput_degree S hS).add (PolyCost.const 1)).pow 2)).add
    ((PolyCost.const 2).mul ((work_degree S hS).pow 2))).mono fun t => (prepare_bounds S hS t).1)

end AdvancedEncryption.ExpLUT.LayerFamily
