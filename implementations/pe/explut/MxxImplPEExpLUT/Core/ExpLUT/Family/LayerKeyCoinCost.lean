import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerKeyGen
import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerKeySize
import SigabaNeoStd.Machines.Prog.LiteralCostLower

namespace AdvancedEncryption.ExpLUT.LayerFamily

open SigabaNeo SigabaNeo.Encode SigabaNeo.Tape Prog

private theorem proposal_coordinates (D : Dims) :
    nPI D = 2^D.b * D.mb + (2^D.b * ((D.b*2)*(2*D.K)) + 2*D.K) := by
  have card := Fintype.card_congr (enumEquiv (PIdxD D))
  simpa [PIdxD, PIdx, Wb, Jh, Col, nPI] using card.symm

/-- Number of independent fair bits read in the actual one-try KeyGen proposal. -/
abbrev keyCoinCount (b n : ℕ) :=
  nPI (dimensions b n) * (dimensions b n).N * boxBits b n

theorem key_coordinate_upper (b : ℕ) : PolyCost (fun n => nPI (dimensions b n)) 4 := by
  have hN : PolyCost (fun n => (dimensions b n).N) 2 := ⟨_,ring_size_upper b⟩
  have hu : PolyCost (unitSize b) 1 := ⟨b+16,fun n => by simp [unitSize]⟩
  have hK : PolyCost (fun n => (dimensions b n).K) 2 := (PolyCost.const 1024).mul (hu.pow 2)
  have hm : PolyCost (fun n => (dimensions b n).mb) 4 :=
    ((PolyCost.const 3).mul (hN.mul hK)).add ((PolyCost.const 408).mul hu)
  simp only [proposal_coordinates, show ∀ n, (dimensions b n).b = b from fun _ => rfl]
  let col := (PolyCost.const 2).mul hK
  let tail := ((PolyCost.const (2^b)).mul ((PolyCost.const (b*2)).mul col)).add col
  exact ((PolyCost.const (2^b)).mul hm).add tail

theorem keyCoinCount_upper (b : ℕ) : PolyCost (keyCoinCount b) 8 := by
  have points := key_coordinate_upper b
  have hN : PolyCost (fun n => (dimensions b n).N) 2 := ⟨_,ring_size_upper b⟩
  have hu : PolyCost (unitSize b) 1 := ⟨b+16,fun n => by simp [unitSize]⟩
  exact (points.mul hN).mul ((PolyCost.const 256).mul (hu.pow 2))

theorem keyCoinCount_lower {b : ℕ} (hb : 0 < b) (n : ℕ) : 2*n^8 ≤ keyCoinCount b n := by
  let D := dimensions b n
  have hN : n^2 ≤ D.N := by
    change _ ≤ 2^(b+1+2*(n+1).log2)
    rw [pow_add, Nat.mul_comm 2, pow_mul]
    have h := Nat.lt_pow_succ_log_self (b := 2) (by decide) (n+1)
    rw [← Nat.log2_eq_log_two, pow_succ] at h
    have hc : 4 ≤ 2^(b+1) := Nat.pow_le_pow_right (by decide : 0 < 2) (show 2 ≤ b+1 by omega)
    calc n^2 ≤ (2^(n+1).log2*2)^2 := Nat.pow_le_pow_left (by omega) 2
         _ = 4*(2^(n+1).log2)^2 := by ring
         _ ≤ _ := Nat.mul_le_mul_right _ hc
  have hu : n ≤ unitSize b n := (Nat.le_succ n).trans (Nat.le_mul_of_pos_left _ (by omega : 0 < b+16))
  have hsq := Nat.pow_le_pow_left hu 2
  have hk : n^2 ≤ D.K := by change _ ≤ 1024 * (unitSize b n)^2; omega
  have hB : 2*n^2 ≤ boxBits b n := by unfold boxBits; omega
  have hmb : n^4 ≤ D.mb := by
    have h : n^4 ≤ D.N*D.K := by simpa only [←pow_add] using Nat.mul_le_mul hN hk
    exact h.trans (by change D.N*D.K ≤ 3*(D.N*D.K)+_; omega)
  have hp : n^4 ≤ nPI D := by
    rw [proposal_coordinates]
    exact hmb.trans ((Nat.le_mul_of_pos_left _ (Nat.two_pow_pos _)).trans (Nat.le_add_right ..))
  calc 2*n^8 = n^4*n^2*(2*n^2) := by ring
       _ ≤ _ := Nat.mul_le_mul (Nat.mul_le_mul hp hN) hB

open SigabaNeo.Tape.XProg AdvancedEncryption.RingBTVW.Prog in
/-- The unary counter of the proposal sampler forces this many steps in the KeyGen clock. -/
theorem key_clock_lower_from_coins (S : ℕ) (hS : 0 < S) (t : ℕ) :
    (t+1)^16 ≤ (keyMachine S hS t).time := by
  let q := keyCoinCount (address S) (t+1)
  have h := keyCoinCount_lower (b := address S)
    (Nat.clog_pos (by decide) (show 1 < S*256 by omega)) (t+1)
  have half : (t+1)^8 ≤ q/2 := by dsimp [q]; omega
  have bits : (t+1)^16 ≤ (q/2)^2 := by
    rw [show 16 = 8*2 by decide,pow_mul]
    exact Nat.pow_le_pow_left half 2
  apply bits.trans
  apply le_trans _ (key_clock_contains S hS t)
  unfold KeyMachine.framed
  iterate 2 apply le_trans _ (Nat.le_add_left ..)
  apply le_trans _ (Nat.le_add_right ..)
  unfold KeyMachine.outputProgram
  apply le_trans _ (Nat.le_add_right ..)
  unfold KeyMachine.program
  apply le_trans _ (Nat.le_add_left ..)
  apply le_trans _ (Nat.le_add_right ..)
  unfold KeyMachine.sampleP
  apply le_trans _ (Nat.le_add_left ..)
  exact (natP_clock_lower (t := 3) (c := 4) (by decide) q _).trans (Nat.le_add_right ..)

end AdvancedEncryption.ExpLUT.LayerFamily
