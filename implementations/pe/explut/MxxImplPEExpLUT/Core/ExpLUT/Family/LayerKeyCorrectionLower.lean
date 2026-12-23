import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerKeyGatherLower
import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerKeyGen

namespace AdvancedEncryption.ExpLUT.LayerFamily
open SigabaNeo.Encode SigabaNeo.Tape SigabaNeo.Tape.MVM AdvancedEncryption.ExpLUT.Prog
open KeyMachine
set_option maxHeartbeats 100000
set_option pp.deepTerms false

attribute [local irreducible] dimensions keyDigitsC correctionC candidateC prepare assembleC acceptC

private theorem seqClock (p q : Code) (l : Fin 105 → ℕ) :
    (compile (.seq p q)).timeBoundT l =
      (compile p).timeBoundT l + (compile q).timeBoundT ((compile p).lenBoundT l) := rfl

private theorem afterCode (D : Dims) (p : Code) (w : St) (l : Fin 105 → ℕ)
    (fit : Fits (enc D.N D.K w) l) :
    Fits (enc D.N D.K (exec D.N D.K p w)) ((compile p).lenBoundT l) := by
  apply (compile p).lenBoundT_spec l _ fit
  rw [law_compile D.N_pos D.K_pos]
  simp

private theorem candidate_lower (S : ℕ) (hS : 0 < S) (t B r : ℕ) (w : St) (l : Fin 105 → ℕ)
    (hl : Fits (enc (dimensions (address S) (t+1)).N (dimensions (address S) (t+1)).K w) l) :
    (t+1)^26 ≤ (compile (candidateTryC (dimensions (address S) (t+1)) (t+1) B r)).timeBoundT l := by
  let D := dimensions (address S) (t+1)
  let c := candidateC D B
  let a := keyDigitsC D (t+1)
  let cp : Code := .cp 17 rDq
  let v := exec D.N D.K c w
  let va := exec D.N D.K a v
  let vc := exec D.N D.K cp va
  let z := (compile c).lenBoundT l
  let za := (compile a).lenBoundT z
  let zc := (compile cp).lenBoundT za
  have hz : Fits (enc D.N D.K v) z := afterCode D c w l hl
  have ha : Fits (enc D.N D.K va) za := afterCode D a v z hz
  have hc : Fits (enc D.N D.K vc) zc := afterCode D cp va za ha
  have bit : vc rB1 = [false] := (exec_writes (N := D.N) (K := D.K) cp va rB1 rfl).trans
    ((exec_writes (N := D.N) (K := D.K) a v rB1 (keyDigitsC_frame D (t+1) rB1 (by simp))).trans
      (candidateC_templates D B w).1)
  have h := correction_degree_lower S hS t vc bit zc hc
  rw [candidateTryC,seqClock,tryKeyC,seqClock,proposalKeyC,seqClock,proposalC,seqClock,seqClock]
  apply le_trans _ (Nat.le_add_left ..)
  apply le_trans _ (Nat.le_add_right ..)
  apply le_trans _ (Nat.le_add_right ..)
  apply le_trans _ (Nat.le_add_left ..)
  exact h.trans (Nat.le_add_left ..)

private theorem sampleFits (N K k : ℕ) (u : St) (l : Fin 105 → ℕ) (hu : Fits (enc N K u) l) :
    ∃ cs : List Bool, Fits (enc N K (Function.update u rCoin cs)) ((sampleP k).lenBoundT l) := by
  obtain ⟨s,hs⟩ := ((sampleP k).law (enc N K u)).support_nonempty
  have out := (sampleP k).lenBoundT_spec l _ hu s hs
  rw [law_sampleP, PMF.support_map] at hs
  obtain ⟨cs, _, rfl⟩ := hs
  exact ⟨cs,out⟩

private theorem twoPrefixes (p q z : XProg 105) (l : Fin 105 → ℕ) :
    z.timeBoundT (q.lenBoundT (p.lenBoundT l)) ≤ (XProg.seq p (.seq q z)).timeBoundT l :=
  (Nat.le_add_left ..).trans (Nat.le_add_left ..)

private theorem program_lower (S : ℕ) (hS : 0 < S) (t B r : ℕ) (w : St) (l : Fin 105 → ℕ)
    (hl : Fits (enc (dimensions (address S) (t+1)).N (dimensions (address S) (t+1)).K w) l) :
    (t+1)^26 ≤ (program (dimensions (address S) (t+1)) S t B r).timeBoundT l := by
  let D := dimensions (address S) (t+1)
  let c := prepare D S t
  let u := exec D.N D.K c w
  let k := nPI D * D.N * B
  let lc := (compile c).lenBoundT l
  obtain ⟨cs,fit⟩ := sampleFits D.N D.K k u lc (afterCode D c w l hl)
  exact (candidate_lower S hS t B r (Function.update u rCoin cs) ((sampleP k).lenBoundT lc) fit).trans
    (twoPrefixes (compile c) (sampleP k) (compile (candidateTryC D (t+1) B r)) l)

/-- The correction phase contributes its full clock to each call of the public KeyGen machine. -/
theorem key_correction_lower (S : ℕ) (hS : 0 < S) (t : ℕ) :
    (t+1)^26 ≤ (keyMachine S hS t).time := by
  let D := dimensions (address S) (t+1)
  let B := boxBits (address S) (t+1)
  let r := acceptRadius (address S) (t+1)
  have core (l : Fin 105 → ℕ) : (t+1)^26 ≤ (framed D S t B r).timeBoundT l := by
    let z := parse.lenBoundT l
    let w := initialState [] []
    let v := (enterP D).lenBoundT z
    have fit : Fits (enc D.N D.K w) v := by
      let blank : Store 105 := fun _ => []
      apply (enterP D).lenBoundT_spec z blank (fun _ => Nat.zero_le _)
      rw [law_enterP]
      simp [blank,w]
    have hp := program_lower S hS t B r w v fit
    rw [framed,XProg.timeBoundT_seq,XProg.timeBoundT_seq,XProg.timeBoundT_seq,
      outputProgram,XProg.timeBoundT_seq]
    exact ((hp.trans (Nat.le_add_right ..)).trans (Nat.le_add_right ..)).trans
      ((Nat.le_add_left ..).trans (Nat.le_add_left ..))
  exact (core _).trans (key_clock_contains S hS t)

end AdvancedEncryption.ExpLUT.LayerFamily
