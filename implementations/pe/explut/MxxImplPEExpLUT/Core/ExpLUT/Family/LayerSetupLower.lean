import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerKeySize
import MxxImplPEExpLUT.Core.ExpLUT.Prog.SetupConf
import SigabaNeoStd.Machines.Prog.FirstRoundLower

/-! Lower bounds on the Setup clock from the initialized tapes at the matrix product. -/
namespace AdvancedEncryption.ExpLUT.LayerFamily

open Cslib SigabaNeo.Encode SigabaNeo SigabaNeo.Tape SigabaNeo.Tape.XProg
open Prog AdvancedEncryption.RingBTVW.Prog

set_option maxHeartbeats 2000000

private theorem afterInput (D : Dims) (k : ℕ) (l : Fin 128 → ℕ) :
    k*(D.N*D.K) ≤ lenBoundT (.frame (eUC 88 (by decide)) (unifCanonP D.N D.K k)) l 88 := by
  let p := unifCanonP D.N D.K k
  let μ := catPow (υW D.N D.K) k
  have law := appendLaw_unifCanonP (N := D.N) D.K_pos k (fun _ => []) (by intro _ _; rfl)
  have lengths : LenSupp μ (k*(D.N*D.K)) := by
    apply lenSupp_catPow
    rw [← υW_eq D]
    intro w hw
    obtain ⟨x, _, rfl⟩ := (PMF.mem_support_map_iff _ _ _).mp hw
    exact (rEnc D).length x
  obtain ⟨w,hw⟩ := μ.support_nonempty
  let s : Store 40 := Function.update (fun _ => []) 0 w
  have hs : s ∈ (p.law (fun _ => [])).support := by
    rw [show p.law _ = _ from law, PMF.mem_support_map_iff]
    exact ⟨w,hw,rfl⟩
  have fit := lenBoundT_spec p (fun j => l (eUC 88 (by decide) j)) (fun _ => [])
    (fun _ => Nat.zero_le _) s hs 0
  change (embedF (eUC 88 (by decide)) l (lenBoundT p (fun j => l (eUC 88 (by decide) j))) (eUC 88 (by decide) 0)) ≥ _
  rw [embedF_apply_self, ← lengths w hw]
  simpa only [s, Function.update_self] using fit

private theorem otherSampler (F : Fin 128) (hf : 40 ≤ F.val) (h88 : F ≠ 88)
    (p : XProg 40) (l : Fin 128 → ℕ) : lenBoundT (.frame (eUC F hf) p) l 88 = l 88 := by
  rcases embedF_cases (eUC F hf) l (lenBoundT p (fun j => l (eUC F hf j))) 88 with h | ⟨j,h,_⟩
  · exact h.2
  · have he := congrArg Fin.val h
    change (if j.val = 0 then F else (⟨j.val,by omega⟩ : Fin 128)).val = 88 at he
    split_ifs at he with hj
    · exact False.elim (h88 (Fin.ext he))
    · change j.val = 88 at he; omega

private def templateCode (i : Fin 128) : ℕ :=
  match i.val with
  | 40 | 45 => 3
  | 41 => 3
  | 42 | 44 => 5
  | 43 => 1
  | 46 => 7
  | 88 => 12
  | _ => 0

private theorem afterTemplates (D : Dims) (n : ℕ) (hN : n^2 ≤ D.N) (hK : n^2 ≤ D.K)
    (hm : n^4 ≤ D.mb) (l : Fin 128 → ℕ) (ht : n^11 ≤ l 88) :
    ∀ i, Tape.Prog.FirstRound.value n (templateCode i) ≤ lenBoundT (Prog.tmplP D) l i := by
  let s : Store 128 := Function.update (fun _ => []) 88 (List.replicate (n^11) false)
  have fits : Fits s l := by
    intro i
    by_cases h : i = 88
    · simpa [s,h] using ht
    · simp [s,Function.update_of_ne h]
  have hs := law_tmplP (D := D) s (by simp [s])
  have hmem : tmplS D s ∈ ((Prog.tmplP D).law s).support := by rw [hs]; simp
  have hout := lenBoundT_spec (Prog.tmplP D) l s fits (tmplS D s) hmem
  have hNK : n^4 ≤ D.N*D.K := by simpa only [←pow_add] using Nat.mul_le_mul hN hK
  have ht6 : n^6 ≤ D.K*(D.N*D.K) := by simpa only [←pow_add] using Nat.mul_le_mul hK hNK
  intro i
  apply le_trans _ (hout i)
  rcases i with ⟨i,hi⟩
  change Tape.Prog.FirstRound.value n (templateCode ⟨i,hi⟩) ≤ _
  unfold templateCode
  split <;> subst_vars <;> first
    | exact Nat.zero_le _
    | (simp [Prog.tmplS,s,Tape.Prog.FirstRound.value] <;> assumption)

private theorem setupDetLower (D : Dims) (n : ℕ) (hn : 1 ≤ n)
    (hN : n^2 ≤ D.N) (hK : n^2 ≤ D.K) (hm : n^4 ≤ D.mb)
    (hA : n^11 ≤ nAinAt D n * (D.N*D.K)) {χ : PMF (Rg D)}
    (X : RingSampler D χ) (l : Fin 128 → ℕ) :
    Tape.Prog.FirstRound.value n (Tape.Prog.FirstRound.analyzeAt 88 detCore templateCode).1 ≤
      timeBoundT (Prog.setupLayers n X) l := by
  unfold Prog.setupLayers
  iterate 10 apply le_trans _ (Nat.le_add_left ..)
  apply le_trans _ (Nat.le_add_right ..)
  apply (Tape.Prog.FirstRound.soundAt 88 hn detCore templateCode _ _).1
  apply afterTemplates D n hN hK hm
  iterate 2 rw [otherSampler _ _ (by decide)]
  exact hA.trans (afterInput D _ _)
private theorem detDegree : 26 ≤ (Tape.Prog.FirstRound.analyzeAt 88 detCore templateCode).1 := by
  decide +kernel

theorem setup_clock_degree_lower (S : ℕ) (hS : 0 < S) (n : ℕ) :
    n^25 ≤ (setupMachine S hS n).time := by
  cases n with
  | zero => simp
  | succ t =>
    let n := t+1
    let b := address S
    let D := dimensions b n
    have hb : 1 ≤ b := Nat.clog_pos (by decide) (show 1 < S*256 by omega)
    have hN : n^2 ≤ D.N := by
      change _ ≤ 2^(b+1+2*(n+1).log2)
      rw [pow_add, Nat.mul_comm 2, pow_mul]
      have h := Nat.lt_pow_succ_log_self (b := 2) (by decide) (n+1)
      rw [← Nat.log2_eq_log_two, pow_succ] at h
      have hc : 4 ≤ 2^(b+1) := Nat.pow_le_pow_right (by decide : 0 < 2) (show 2 ≤ b+1 by omega)
      have z := Nat.pow_le_pow_left (show n ≤ 2^(n+1).log2*2 by omega) 2
      exact z.trans ((by rw [mul_pow]; ring : (2^(n+1).log2*2)^2 = 4*(2^(n+1).log2)^2).le.trans
        (Nat.mul_le_mul_right _ hc))
    have hk : n^2 ≤ D.K := by
      change _ ≤ 1024*((b+16)*(n+1))^2
      have h1 := Nat.le_mul_of_pos_left (n+1) (by omega : 0 < b+16)
      nlinarith [Nat.pow_le_pow_left (show n ≤ (b+16)*(n+1) by omega) 2]
    have hNK : n^4 ≤ D.N*D.K := by simpa only [← pow_add] using Nat.mul_le_mul hN hk
    have hm : n^4 ≤ D.mb := hNK.trans (by change D.N*D.K ≤ 3*(D.N*D.K)+_; omega)
    have hA : n^11 ≤ nAinAt D n*(D.N*D.K) := by
      rw [nAinAt_eq]
      have hc := Nat.pow_le_pow_left hk 3
      have z := Nat.mul_le_mul (Nat.mul_le_mul_left n hc) hNK
      calc _ = n*(n^2)^3*n^4 := by ring
           _ ≤ n*D.K^3*(D.N*D.K) := z
           _ ≤ _ := by ring_nf; omega
    have hn : 1 ≤ n := by dsimp [n]; omega
    have mono : Monotone (Tape.Prog.FirstRound.value n) := by
      intro a b h
      cases a with
      | zero => exact Nat.zero_le _
      | succ a =>
        cases b with
        | zero => omega
        | succ b => exact Nat.pow_le_pow_right hn (by omega)
    have lower := (mono detDegree).trans (setupDetLower D n hn hN hk hm hA (binSampler D)
      (Prog.inputBound 126 (setupInput S hS n).length))
    exact lower.trans ((Nat.le_add_left ..).trans (Nat.le_add_right ..))

end AdvancedEncryption.ExpLUT.LayerFamily
