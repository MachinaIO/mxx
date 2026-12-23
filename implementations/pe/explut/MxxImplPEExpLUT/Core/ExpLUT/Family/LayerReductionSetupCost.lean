import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerReductionDecoder
import MxxImplPEExpLUT.Core.ExpLUT.Prog.RedSetupPUC
import MxxImplPEExpLUT.Core.ExpLUT.Prog.SetupSize
import SigabaNeoStd.Machines.Prog.MacroSize
import MxxImplPEExpLUT.Core.RingBTVW.Prog.CostConf

namespace AdvancedEncryption.ExpLUT.LayerFamily.ReductionSetup
open SigabaNeo SigabaNeo.Tape SigabaNeo.Tape.XProg AdvancedEncryption.ExpLUT.Prog
open AdvancedEncryption.RingBTVW.Prog

private def prefixTime (a W : ℕ) :=
  2*(W+1)+3 + 2*(a*(6*(W+2*a)+13)+2*(W+2*a)+3)

private theorem prefix_bound (n w W : ℕ) (fit : w+8*n ≤ W) :
    VB (prog (inputProgram n)) (io2 (R := 38) w (8*n) 0) (prefixTime (8*n) W) (ucIn' W) := by
  let l := io2 (R := 38) w (8*n) 0
  let v := (Prim.tail (0 : Fin 40)).lenT l
  have hl : supB l ≤ W := supB_le_of fun j => by simp only [l,io2]; split_ifs <;> omega
  have hv : supB v ≤ W := supB_le_of fun j => by
    simp only [v,Prim.lenT,Function.update_apply,l,io2]; split_ifs <;> omega
  apply vb_of_top
  · have p := Tape.Prog.timeBoundT_le_timeBound (Tape.Prog.prependN (8*n) 1 0 2 3) v
    have h := Tape.Prog.timeBound_prependN_le (src := (1 : Fin 40)) (dst := 0) (t₁ := 2) (t₂ := 3) (8*n) (supB v)
    unfold prefixTime
    change 2*(supB l + 0) + 3 + _ ≤ _
    exact Nat.add_le_add (by omega)
      (p.trans (h.trans (by gcongr)))
  · change (Tape.Prog.prependN (8*n) 1 0 2 3).lenBoundT v ≤ _
    rw [Tape.Prog.lenBoundT_prependN _ (by decide) (by decide) (by decide) (by decide)
      (by decide) (by decide) _ (by simp [v,Prim.lenT,l,io2])]
    intro j
    simp only [Function.update_apply,v,Prim.lenT,l,io2,ucIn']
    split_ifs <;> simp_all <;> omega

private def room (B : Bnd) (M : ℕ) := M+B.S₀+B.a+B.s

private theorem frame_bound {p : XProg 7} {B : Bnd} (h : ATBb p B) (M : ℕ) :
    VB (frame Prog.e7 p) (fun _ => M) (B.T M (M+B.S₀)) (fun _ => room B M) :=
  vb_smp Prog.e7 h le_rfl (fun _ _ => Nat.le_add_right ..) (Nat.le_add_left ..)
    (by dsimp [room]; omega) (fun _ _ => by dsimp [room]; omega) (fun _ => by dsimp [room]; omega)

noncomputable def floodBound (D : Dims) (n e : ℕ) :=
  (bEntF D.K e).count (EncW.Layer.nFl D n * D.N)

noncomputable def uniformRoom (D : Dims) (W : ℕ) := W+D.K+nU D*(D.N*D.K)

noncomputable def samplerTime (D : Dims) (n e W : ℕ) :=
  let F := floodBound D n e
  let Z := bCoins (programBits D n)
  let M := uniformRoom D W
  let M' := room F M
  ucT' D.N D.K (nU D) W + (F.T M (M+F.S₀) + Z.T M' (M'+Z.S₀))

/-- Clock and peak output tape bounds of the three consecutive sampling blocks. -/
theorem sampler_bound (D : Dims) (n e W : ℕ)
    (hw : nU D*(D.N*D.K) ≤ W) (hk : D.K ≤ W) (hl : nU D*D.N ≤ W) (h1 : 1 ≤ W) :
    VB (sampler D n e) (ucIn' W) (samplerTime D n e W)
      (fun _ => room (bCoins (programBits D n)) (room (floodBound D n e) (uniformRoom D W))) := by
  have u := vb_unifCanonP' D.N D.K (nU D) W hw hk hl h1
  have f := frame_bound (atbb_repF (atbb_entF D.K e) (preserves6_entF D.K e) (EncW.Layer.nFl D n*D.N))
    (uniformRoom D W)
  have z := frame_bound (atbb_coinsF (programBits D n)) (room (floodBound D n e) (uniformRoom D W))
  have tail : ucOut' W D.K (nU D*(D.N*D.K)) ≤ fun _ => uniformRoom D W := by
    intro j
    simp only [ucOut',uniformRoom]
    split_ifs <;> omega
  exact (u.mono le_rfl le_rfl tail).seq (f.seq z)

/-- The width includes the registry marker, the subgroup word and scratch for a modulus word. -/
noncomputable def workspaceSize (D : Dims) (n : ℕ) :=
  1+D.K+EncW.fixedSize (wordEnc D n)

noncomputable def decodedWidth (D : Dims) := 1 + 2*(rowsD D*(D.N*D.K))

theorem workspace_degree (S : ℕ) :
    PolyCost (fun n => workspaceSize (dimensions (address S) n) n) 11 := by
  have u : PolyCost (unitSize (address S)) 1 := ⟨address S+16,fun n => by simp [unitSize]⟩
  exact ((PolyCost.const 1).add ((PolyCost.const 1024).mul (u.pow 2))).add (secret_width_upper S)

private theorem program_bound (D : Dims) (n e input : ℕ) :
    let W := workspaceSize D n + input
    VB (program D n e) (io2 (R := 38) input (8*n) 0)
      (prefixTime (8*n) W + samplerTime D n e W)
      (fun _ => room (bCoins (programBits D n)) (room (floodBound D n e) (uniformRoom D W))) := by
  let W := workspaceSize D n + input
  have size : W = _ := show W = 1+D.K+(8*n+2*(rowsD D*(D.N*D.K))+
      (nU D)*(D.N*D.K)+(EncW.Layer.nFl D n)*(D.N*D.K)+programBits D n)+input by
    unfold W workspaceSize
    rw [secret_width]
    ring
  have hw : nU D*(D.N*D.K) ≤ W := by omega
  have hl : nU D*D.N ≤ W := by
    have h := Nat.le_mul_of_pos_right (nU D*D.N) D.K_pos
    rw [Nat.mul_assoc] at h
    exact h.trans hw
  exact (prefix_bound n input W (by omega)).seq
    (sampler_bound D n e W hw (by omega) hl (by omega))

private theorem flood_cost (K e m W : ℕ) (hK : K ≤ W) (hm : m ≤ W) (hprod : m*K ≤ W) :
    let B := (bEntF K e).count m
    B.S₀ ≤ W+1 ∧ B.a ≤ W ∧ B.s = 0 ∧ Lin B.T (120*(W+1)) (100*(W+1)) := by
  have width : (bEntF K e).a = K := by rw [(bEntF_as K e).1]; omega
  have scratch : (bEntF K e).s = 0 := by simp [(bEntF_as K e).2]
  have base : Lin (bEntF K e).T (50*(K+1)) (50*(K+1)) :=
    (lin_bEntF K e).mono (by omega) (by omega)
  refine ⟨?_,?_,?_,(lin_Bcount base m).mono ?_ ?_⟩
  · simp only [Bnd.count,bEntF,bCoins,bZeros,Bnd.seq,bCoin,Bnd.prim,max_le_iff]
    omega
  · simpa only [Bnd.count,width] using hprod
  · simp [Bnd.count,scratch]
  · nlinarith
  · rw [width,scratch]; omega

private theorem uniform_time (N K u W : ℕ) (hk : K ≤ W) (hb : u*(N*K) ≤ W) (hc : u*N ≤ W) :
    ucT' N K u W ≤ 200*(W+1)^2 := by
  unfold ucT' countT tCoin appT'
  simp only [zero_add,mul_one,mul_zero,add_zero, Nat.mul_assoc u N K]
  calc
    _ ≤ (2*W+1)*(4*W+12)+(2*W+3)+(W*(2*(W+W)+3+(6*(W+W)+16)+1)+2)+
          (2*(W+W)+3)+((2*W+1)*(4*W+12)+((2*W+1)*(4*W+12)+
          ((2*W+3)*(12+19*W+18*W)+(4*(2*(W+W+W)+3)+(W*(6*(W+W+W)+12)+2))))) := by gcongr
    _ ≤ _ := by nlinarith

/-- The setup handler's 40-tape program has quadratic clock in its encoded workspace
and a linear final tape bound, uniformly over the flooding parameter. -/
theorem program_resources (D : Dims) (n e input : ℕ) :
    let W := workspaceSize D n + input
    VB (program D n e) (io2 (R := 38) input (8*n) 0)
      (20000*(W+1)^2) (fun _ => 8*(W+1)) := by
  let W := workspaceSize D n + input
  let m := EncW.Layer.nFl D n * D.N
  let z := programBits D n
  have size : W = 1+D.K+(8*n+2*(rowsD D*(D.N*D.K))+
      (nU D)*(D.N*D.K)+m*D.K+z)+input := by
    unfold W workspaceSize m z
    rw [secret_width]
    ring
  have hw : nU D*(D.N*D.K) ≤ W := by omega
  have hm : m*D.K ≤ W := by omega
  have hK : D.K ≤ W := by omega
  have hz : z ≤ W := by omega
  have hL := Nat.le_mul_of_pos_right (nU D*D.N) D.K_pos
  rw [Nat.mul_assoc] at hL
  have uniform := uniform_time D.N D.K (nU D) W hK hw (hL.trans hw)
  have ⟨ft,fa,fs,fl⟩ := flood_cost D.K e m W hK ((Nat.le_mul_of_pos_right m D.K_pos).trans hm) hm
  let F := floodBound D n e
  let M := uniformRoom D W
  let U := room F M
  change F.S₀ ≤ _ at ft
  change F.a ≤ _ at fa
  change F.s = 0 at fs
  change Lin F.T _ _ at fl
  have hM : M ≤ 3*W := by dsimp [M,uniformRoom]; omega
  have hU : U ≤ 5*W+1 := by dsimp [U,room]; omega
  have timeF := fl M (M+F.S₀)
  have zt : (bCoins z).S₀ ≤ W+1 := by change max 1 z ≤ _; omega
  have zLin : Lin (bCoins z).T (25*(W+1)) (10*(W+1)) :=
    (lin_bCoins z).mono (by omega) (by omega)
  have ftime : F.T M (M+F.S₀) ≤ 14000*(W+1)^2 := by
    apply timeF.trans
    calc
      _ ≤ (120*(W+1))*(3*W+(3*W+(W+1))+100*(W+1)) := by gcongr
      _ ≤ _ := by nlinarith
  have ztime : (bCoins z).T U (U+(bCoins z).S₀) ≤ 600*(W+1)^2 := by
    apply (zLin ..).trans
    calc
      _ ≤ (25*(W+1))*((5*W+1)+((5*W+1)+(W+1))+10*(W+1)) := by gcongr
      _ ≤ _ := by nlinarith
  have hp : prefixTime (8*n) W ≤ 100*(W+1)^2 := by
    have ha : 8*n ≤ W := by omega
    unfold prefixTime
    calc
      _ ≤ 2*(W+1)+3 + 2*(W*(6*(W+2*W)+13)+2*(W+2*W)+3) := by gcongr
      _ ≤ _ := by nlinarith
  apply (program_bound D n e input).mono le_rfl
  · change prefixTime (8*n) W + (ucT' _ _ _ W + (F.T M (M+F.S₀) + (bCoins z).T U (U+(bCoins z).S₀))) ≤ _
    change _ ≤ 20000*(W+1)^2
    omega
  · intro j
    change U+(bCoins z).S₀+z*1+z*0 ≤ 8*(W+1)
    omega

/-- Rounded tape capacity for setup inside the adaptive handler, including framing. -/
noncomputable def handlerInput (D : Dims) (n : ℕ) :=
  max (decodedWidth D) (1+8*n+EncW.fixedSize (wordEnc D n)+3)

theorem handler_input_degree (S : ℕ) :
    PolyCost (fun n => handlerInput (dimensions (address S) n) n) 11 := by
  have mark := (PolyCost.const 1).add (secret_width_upper S)
  have rest := ((((PolyCost.const 1).add ((PolyCost.const 8).mul PolyCost.index)).add
    (secret_width_upper S)).add (PolyCost.const 3))
  apply (mark.max rest).mono
  intro n
  apply max_le_max _ le_rfl
  let D := dimensions (address S) n
  change 1+2*(rowsD D*(D.N*D.K)) ≤ 1+EncW.fixedSize (wordEnc D n)
  rw [secret_width]
  rw [← Nat.mul_assoc 2]
  omega

theorem clean_resources (D : Dims) (n e input : ℕ) :
    let W := workspaceSize D n + input
    VB (cleanProgram D n e) (io2 (R := 38) input (8*n) 0)
      (21000*(W+1)^2) (io2 (R := 38) (8*(W+1)) 0 0) := by
  let W := workspaceSize D n + input
  let bound := 8*(W+1)
  have clear := vb_clearL (M := bound) (scrFrom 40 1) (a := fun _ => bound) (fun _ => le_rfl)
  apply ((program_resources D n e input).seq clear).mono le_rfl
  · change 20000*(W+1)^2+(39*(2*(8*(W+1)+1)+3)+(2*(8*(W+1)+1)+3)) ≤ 21000*(W+1)^2
    nlinarith
  · intro j
    simp only [mem_scrFrom,io2]
    split_ifs <;> first | exact le_rfl | omega

theorem setupHandler_resources (S t : ℕ) {R : ℕ} (h : 38 ≤ R) :
    let D := dimensions (address S) (t+1)
    let I := handlerInput D (t+1)
    let W := workspaceSize D (t+1)+I
    let input := io2 (R := R) I (8*(t+1)) 0
    (setupHandler S t h).timeBoundT input ≤ 21000*(W+1)^2 ∧
      (setupHandler S t h).lenBoundT input ≤ io2 (R := R) (8*(W+1)) 0 0 := by
  dsimp only
  unfold setupHandler
  rw [timeBoundT_liftP]
  have cert := clean_resources (dimensions (address S) (t+1)) (t+1) (floodBits (address S) (t+1))
    (handlerInput (dimensions (address S) (t+1)) (t+1)) _ le_rfl
  exact ⟨cert.1,lenBoundT_liftP_le _ _ cert.2⟩

theorem setupHandler_clock_degree (S : ℕ) {R : ℕ} (h : 38 ≤ R) :
    PolyCost (fun t => let D := dimensions (address S) (t+1)
      (setupHandler S t h).timeBoundT (io2 (R := R) (handlerInput D (t+1)) (8*(t+1)) 0)) 22 :=
  (((PolyCost.const 21000).mul ((((workspace_degree S).add (handler_input_degree S)).add
    (PolyCost.const 1)).pow 2)).succIndex).mono fun t => (setupHandler_resources S t h).1

private theorem ent_size (K e M : ℕ) (h : K ≤ M) :
    (entF K e).size ≤ 390*M+3000 := by
  have a := size_coinsF_le (n := min e K) (m := M) ((min_le_right ..).trans_lt (h.trans_lt Nat.lt_two_pow_self))
  have b := size_natP_le (3 : Fin 7) 4 (K-e) M ((Nat.sub_le ..).trans_lt (h.trans_lt Nat.lt_two_pow_self))
  have c : (forN (4 : Fin 7) 3 (bitAp 0 false)).size ≤ 1000 := by decide +kernel
  have d : (prog (.prim (.clear (3 : Fin 7)))).size = 36 := rfl
  simp only [entF,zerosF,withCount,XProg.size_seq]
  omega

/-- The setup routine's transition count, including the literal attribute-length
prefix and cleanup, at every scratch width used by the reduction. -/
theorem setupHandler_size_degree (S : ℕ) {R : ℕ} (h : 38 ≤ R) :
    PolyCost (fun t => (setupHandler S t h).size) 11 := by
  let b := address S
  let d := dimensions b
  let M n := workspaceSize (d n) n + (d n).K*((d n).N*(d n).K)
  have u : PolyCost (unitSize b) 1 := ⟨b+16,fun n => by simp [unitSize]⟩
  have k : PolyCost (fun n => (d n).K) 2 := (PolyCost.const 1024).mul (u.pow 2)
  have N : PolyCost (fun n => (d n).N) 2 := ⟨_,ring_size_upper b⟩
  have major : PolyCost M 11 := (workspace_degree S).add (k.mul (N.mul k))
  apply ((((PolyCost.const 5000).mul major).add (PolyCost.const 200000)).succIndex).mono
  intro t
  let n := t+1
  let D := d n
  let e := floodBits b n
  have shape : M n = 1+D.K+(8*n+2*rowsD D*(D.N*D.K)+
      nU D*(D.N*D.K)+(EncW.Layer.nFl D n*D.N)*D.K+programBits D n)+D.K*(D.N*D.K) := by
    unfold M workspaceSize
    rw [secret_width]
    change 1+D.K+_+_ = _
    dsimp only [D,d,b]
    ring
  have hk : D.K ≤ M n := by omega
  have hm := Nat.le_mul_of_pos_right (EncW.Layer.nFl D n*D.N) D.K_pos
  have pow := Nat.lt_two_pow_self (n := M n)
  have a := size_unifCanonP_le (D := D) (n := nU D) (m := M n)
    (lt_of_le_of_lt (by omega) pow) (lt_of_le_of_lt (by omega) pow)
  have f := size_repF_le (entF D.K e) (n := EncW.Layer.nFl D n*D.N) (m := M n)
    (lt_of_le_of_lt (by omega) pow)
  have body := ent_size D.K e (M n) hk
  have z := size_coinsF_le (n := programBits D n) (m := M n) (lt_of_le_of_lt (by omega) pow)
  change (liftP h (cleanProgram D n e)).size ≤ 5000*M n + 200000
  simp only [liftP,size_frame,cleanProgram,program,inputProgram,sampler,size_clearL,
    show (scrFrom 40 1).length = 39 from rfl, XProg.size_seq,size_prog,Tape.Prog.size_seq,
    Tape.Prog.size_prependN,show (Tape.Prog.prim (.tail (0 : Fin 40))).size = 36 from rfl]
  omega

end AdvancedEncryption.ExpLUT.LayerFamily.ReductionSetup
