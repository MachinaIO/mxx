import MxxImplPEExpLUT.Core.RingBTVW.LayerGateSum
import MxxImplPEExpLUT.Core.RingBTVW.Prog.KeyTryRealLaw

namespace AdvancedEncryption.RingBTVW.LayerProgram

open SigabaNeo SigabaNeo.Encode SigabaNeo.Lattices SigabaNeo.Lattices.Algo SigabaNeo.Tape
open Matrix Fresh Family RingBTVW.Algo Cslib

noncomputable def tryConfig (m : ℕ) : RingBTVW.Prog.KeyCfg where
  B := boxBits m
  m := Fintype.card (Coef (columns m) (TrapCol (digits m)) (degree m)) * boxBits m
  sW := toBits (modulusBits m) (radius m)

theorem tryConfig_valid (m L : ℕ) : (tryConfig m).Valid (digit_capacity m) (config m L) := by
  have hm : nCoef (columns m) (TrapCol (digits m)) (degree m) * boxBits m = (tryConfig m).m := by
    rw [nCoef_eq_card]; rfl
  refine ⟨Nat.succ_pos _,Nat.two_pow_pos _,box_fits _,hm,?_,length_toBits ..,?_,rfl⟩
  · exact (univ_map_keyEmbE_eq (boxBits m) (box_fits m) (tryConfig m).m hm rfl).symm
  · change keyBall _ _ _ _ (radius m) = keyBall _ _ _ _ (val (toBits (modulusBits m) (radius m)))
    rw [val_toBits,Nat.mod_eq_of_lt]
    exact lt_of_le_of_lt (radius_le _) (Nat.pow_lt_pow_right (by decide) (by
      rw [modulusBits_eq]; unfold boxBits; have := pow_pos (scale_pos m) 2; norm_num; omega))

section
variable {n N K k : ℕ} (hk : 2^K < 2^k) (c : Conf N K k)
variable (pk : MPK (paramsAt (N := N) n hk) (Fin c.d) (TrapCol k))

theorem public_parts :
    let w := (publicCodec n hk c).enc pk
    w.take (c.d*(N*K)) = vecW N K (pk.B₀ 0) ∧
    (w.drop (c.d*(N*K))).take (nT k*(N*K)) = vecW N K (pk.B₁ 0) ∧
    w.drop (w.length-N*K) = (ringEnc N K).enc pk.p := by
  let a := (FixedEnc.fun (α := Input n × BI N k) (matEnc (N := N) (K := K) (Fin 1) (Fresh.Col k))).enc pk.Bj
  have layout : (publicCodec n hk c).enc pk = vecW N K (pk.B₀ 0) ++ (vecW N K (pk.B₁ 0) ++
      (a ++ (ringEnc N K).enc pk.p)) := by
    change (matEnc (Fin 1) (Fin c.d)).enc pk.B₀ ++ ((matEnc (Fin 1) (TrapCol k)).enc pk.B₁ ++ _) = _
    rw [matEnc_row1,matEnc_row1]
    rfl
  have l0 : (vecW N K (pk.B₀ 0)).length = c.d*(N*K) := by rw [length_vecW,len_fin]
  have l1 : (vecW N K (pk.B₁ 0)).length = nT k*(N*K) := by rw [length_vecW,len_trapCol]
  dsimp only
  rw [layout]
  refine ⟨List.take_left' l0,by rw [List.drop_left' l0]; exact List.take_left' l1,?_⟩
  simp only [← List.append_assoc]
  exact List.drop_left' (by simp only [List.length_append,(ringEnc N K).length]; omega)

theorem public_shortMap (p : KeyShort (Fin c.d) (TrapCol k) (Rq N K)) : shortMapW N K c.d (nT k) (vecW N K (pk.B₀ 0)) (vecW N K (pk.B₁ 0)) (shortW N K p) =
      (ringEnc N K).enc (shortMap pk p) := by
  have h0 := dotW_vecW (N := N) (K := K) (pk.B₀ 0) p.1
  have h1 := dotW_vecW (N := N) (K := K) (pk.B₁ 0) p.2
  rw [len_fin] at h0
  rw [len_trapCol] at h1
  rw [shortMapW,take_shortW,drop_shortW,h0,h1,addRW_enc]
  rfl

variable (cf : RingBTVW.Prog.KeyCfg) (hc : cf.Valid hk c)
variable (e : Matrix (Fin 1) (Fresh.Col k) (Rq N K)) (t : Rq N K)
variable (bf : Matrix (Fin 1) (Fresh.Col k) (Rq N K))

private noncomputable abbrev targetTrap := realTrap (S := paramsAt (N := N) n hk) (Wd := Fin c.d) (trapMat e t) bf

/-- The real sampler consumes a matrix row at any attribute dimension. For every proposal
it writes the public key followed by the encoded secret key, including the rejection case. -/
theorem keyTry_word (l : List Bool) :
    ProgKeyR.keyTryRW N K k c.d cf.B cf.sW ((publicCodec n hk c).enc pk)
        (rowW N K k e) ((ringEnc N K).enc t) (rowW N K k bf) l =
      (publicCodec n hk c).enc pk ++ (keyEnc (N := N) (K := K) c).enc (keyOfOutput
        (boxTry c.Small (shortMap pk) c.dec (targetTrap (n := n) hk c e t bf) pk.p
          (keyEmbE cf.B hc.hB cf.m hc.hm (bitsOf cf.m l)))) := by
  let p := keyEmbE cf.B hc.hB cf.m hc.hm (bitsOf cf.m l)
  have proposal : embW ((c.d+nT k)*N) cf.B K l = shortW N K p := by
    rw [← nCoef_trap]; exact embW_eq ..
  obtain ⟨g0,g1,gp⟩ := public_parts hk c pk
  have short := public_shortMap hk c pk p
  rw [ProgKeyR.keyTryRW_eq_core _ _ _ _ _ _ ((ringEnc N K).length _),keyTryCoreW]
  rw [g0,g1,gp,proposal,short,subRW_enc,decW_vec hk hc.h0,← hc.hdec,trapShiftW_eq hk,
    subShiftW_eq,← nCoef_trap,ballW_shortW hc.hsl rfl,← hc.hSmall,Bool.true_and]
  let z := c.dec (pk.p - shortMap pk p)
  let x := p - targetTrap (n := n) hk c e t bf z
  change _ ++ (if decide (x ∈ c.Small) = true then shortW N K x ++ vecW N K z else _) =
    _ ++ (keyEnc c).enc (keyOfOutput (if x ∈ c.Small then some (x,z) else none))
  by_cases hx : x ∈ c.Small
  · simp only [hx,decide_true,ite_true,keyOfOutput,keyEnc_eq,shortW,List.append_assoc]
    rfl
  · simp only [hx,decide_false,Bool.false_eq_true,ite_false,keyOfOutput,keyEnc_zero]

/-- Concrete layout for one call to the compiled real-trapdoor sampler. Tape two
receives the key-matrix stage's output. The scratch tapes start empty. -/
def tryStore (N K k d P : ℕ) (cf : RingBTVW.Prog.KeyCfg) (pk bf e t : List Bool) : Store 101 :=
  fun i => if 26 ≤ i.val ∧ i.val < 90 ∨ 94 ≤ i.val ∧ i.val < 100 then [] else
    match i.val with
    | 1 => pk | 2 => bf | 4 => cf.sW | 5 => powW K (cf.B-1) | 90 => e | 91 => t
    | j => List.replicate (match j with
      | 6 => K | 7 => N | 8 => N*K | 9 => cf.B | 10 => (d+nT k)*N | 11 => (d+nT k)*N*K
      | 12 => k | 13 | 100 => 2*k | 14 | 15 => 1 | 16 => d | 17 => nT k
      | 18 => d*(N*K) | 19 => nT k*(N*K) | 20 => 2*k*(N*K) | 21 => d*N
      | 22 => P-N*K | 23 => P | 24 => P+(d+nT k)*N*K+2*k*(N*K) | 25 => cf.m
      | 92 => 2*k*N | 93 => 2*k*(2*k*(N*K)) | _ => 0) false

include hc in
/-- The initialized sampler uses fresh fair bits and implements the scheme's key law. -/
theorem tryStore_law :
    let pub := (publicCodec n hk c).enc pk
    let s := tryStore N K k c.d pub.length cf pub (rowW N K k bf) (rowW N K k e) ((ringEnc N K).enc t)
    ProgKeyR.keyTryRCoinsP.law s = (keyLaw c.Big c.Small c.hBig c.dec pk
      (targetTrap (n := n) hk c e t bf)).map (fun o => Function.update s 0
        (pub ++ (keyEnc c).enc (keyOfOutput o))) := by
  intro pub s
  have base : c.d*(N*K)+nT k*(N*K) ≤ pub.length := by
    dsimp only [pub]
    rw [(publicCodec n hk c).length]
    simp only [len_fin,len_trapCol,Nat.one_mul,nT]
    omega
  have onCoins : keyLaw c.Big c.Small c.hBig c.dec pk (targetTrap (n := n) hk c e t bf) =
      (BitString.uniformList cf.m).map (fun l => boxTry c.Small (shortMap pk) c.dec
        (targetTrap (n := n) hk c e t bf) pk.p (keyEmbE _ hc.hB _ hc.hm (bitsOf _ l))) := by
    generalize_proofs hbig
    revert hbig
    rw [hc.hBig]
    intro hbig
    exact RingBTVW.Algo.keyLaw_coins ..
  rw [onCoins,PMF.map_comp]
  rw [ProgKeyR.law_keyTryRCoinsP (N := N) (K := K) (k := k) (d := c.d) (P := pub.length)
    (m := cf.m) (B := cf.B) hc.hK0 s (fun i lo hi => ite_eq_left (Or.inl ⟨lo,hi⟩))
    (fun i lo hi => ite_eq_left (Or.inr ⟨lo,hi⟩)) rfl rfl base (length_rowW _) hc.hsl rfl]
  · congr 1
    funext l
    exact congrArg (Function.update s 0) (keyTry_word hk c pk cf hc e t bf l)
  all_goals first | exact length_rowW _ | exact (ringEnc N K).length _ | exact List.length_replicate ..

end
end AdvancedEncryption.RingBTVW.LayerProgram
