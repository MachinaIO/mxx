import MxxPrimitives.PECore.ExpLUT.Params.Noise
import MxxPrimitives.PECore.ExpLUT.Prog.Words
import MxxPrimitives.PECore.ExpLUT.GrowingBP

/-! ExpLUT dimensions and error margins for one new byte at each security-indexed layer. -/

namespace AdvancedEncryption.ExpLUT.LayerFamily

open Prog
open Params (pow_mul_le' pow_le_pow')

/-- The state count is fixed for the family. The byte and state together address a table. -/
def address (states : ℕ) := Nat.clog 2 (states * 256)
def unitSize (b n : ℕ) := (b+16)*(n+1)
def ringBits (b n : ℕ) := b+1+2*(n+1).log2
def modulusBits (b n : ℕ) := 1024*(unitSize b n)^2
def floodBits (b n : ℕ) := 16*unitSize b n
def shiftBits (b n : ℕ) := 128*(unitSize b n)^2
def boxBits (b n : ℕ) := 256*(unitSize b n)^2

theorem base_le (b n : ℕ) : b+16 ≤ unitSize b n :=
  Nat.le_mul_of_pos_right _ (Nat.succ_pos _)

def dimensions (b n : ℕ) : Dims where
  e := ringBits b n
  b := b
  K := modulusBits b n
  mb := 3*(2^ringBits b n * modulusBits b n) + 408*unitSize b n
  hK := by have := base_le b n; unfold modulusBits; nlinarith
  hb := by have := base_le b n; unfold modulusBits; nlinarith
  h2 := by rw [show 2*2^b = 2^(b+1) by rw [pow_succ, Nat.mul_comm]]; exact pow_dvd_pow 2 (by unfold ringBits; omega)
  hlt := Nat.pow_lt_pow_right (by decide) (by unfold ringBits; omega)

theorem ring_upper (b n : ℕ) : (dimensions b n).N ≤ 2^(3*unitSize b n) := by
  have hu := base_le b n
  have hn : n+1 ≤ unitSize b n := Nat.le_mul_of_pos_left _ (by omega : 0 < b+16)
  apply pow_le_pow'
  change b+1+2*(n+1).log2 ≤ _
  have := Nat.log2_le_self (n+1)
  omega

private theorem square_bits (u : ℕ) (hu : 10 ≤ u) : 1024*u^2 ≤ 2^(3*u) := by
  have h : u ≤ 2^u := Nat.lt_two_pow_self.le
  have hs := Nat.pow_le_pow_left h 2
  have hm := Nat.mul_le_mul_left 1024 hs
  rw [show (1024 : ℕ) = 2^10 by decide, ← pow_mul, ← pow_add] at hm
  exact hm.trans (Nat.pow_le_pow_right (by decide) (by omega))

theorem digits_upper (b n : ℕ) : (dimensions b n).K ≤ 2^(3*unitSize b n) :=
  square_bits _ ((by omega : 10 ≤ b+16).trans (base_le b n))

private theorem factor_upper (b n : ℕ) : (setting (dimensions b n)).gfac ≤ 2^(7*unitSize b n) := by
  change 2 * (dimensions b n).K * (dimensions b n).N ≤ _
  have := base_le b n
  exact (pow_mul_le' (pow_mul_le' (le_refl (2^1)) (digits_upper b n) rfl)
    (ring_upper b n) rfl).trans (pow_le_pow' (by omega))

theorem error_iterate (b n x β χ C B T : ℕ) (hT : T ≤ n)
    (hβ : β ≤ 2^x) (hχ : χ ≤ 2^x) (hC : C ≤ 2^x) (hB : B ≤ 2^x) :
    (stepBound (setting (dimensions b n)) β χ C)^[T] B ≤
      2^(32*(unitSize b n)^2+x) := by
  let u := unitSize b n
  have hu := base_le b n
  have hg : 2 ≤ (setting (dimensions b n)).gfac := by
    change 2 ≤ 2 * (dimensions b n).K * (dimensions b n).N
    have := (dimensions b n).hK
    have := (dimensions b n).N_pos
    nlinarith
  have h := stepBound_iterate_le_pow (setting (dimensions b n))
    (bw := b) (ed := 7*u) (et := 3*u) hg Nat.one_le_two_pow le_rfl
    (factor_upper b n) (by dsimp [u]; omega) (digits_upper b n) hβ hχ hC hB hT
  apply h.trans (pow_le_pow' ?_)
  change n*(b + 7*u*(b+2)) + (b + 7*u*(b+1) + (x+3*u+7*u+3)+1) ≤ 32*u^2+x
  have e : n*b + 16*n + b + 16 = u := by dsimp [u,unitSize]; ring
  have he := congrArg (fun a => a*u) e
  change (n*b + 16*n + b + 16)*u = u*u at he
  nlinarith

theorem sim_shift_le (b n T : ℕ) (hT : T ≤ n) :
    let S := setting (dimensions b n)
    S.E.W * S.τ * S.E.n * (S.gfac ^ S.b * ((stepBound S 1 1 1)^[T] 1 + 2))
      ≤ 2 ^ shiftBits b n := by
  let u := unitSize b n
  have hu := base_le b n
  have he := error_iterate b n 0 1 1 1 1 T hT le_rfl le_rfl le_rfl le_rfl
  have ha := Params.add_two_le_pow he (by nlinarith)
  apply (Params.simShift_gen (b := b) (le_refl (2^b)) (digits_upper b n)
    (ring_upper b n) (factor_upper b n) ha).trans
  apply pow_le_pow'
  change b + 3*u + 3*u + (7*u*b + (32*u^2+0+1)) ≤ 128*u^2
  have hb : b ≤ u := by exact Nat.le_trans (by omega) hu
  have := Nat.mul_le_mul_left u hb
  nlinarith

theorem key_columns_upper (b n : ℕ) :
    let D := dimensions b n
    Fintype.card (KCol (Wb D) (Jh D) D.K (2^b)) ≤ 2^(16*unitSize b n) := by
  let u := unitSize b n
  let v := 2^(3*u)
  have hu := base_le b n
  have hb : b ≤ u := by dsimp [u]; omega
  have huv : u ≤ v := (Nat.lt_two_pow_self.le : u ≤ 2^u).trans (pow_le_pow' (by omega))
  have hw : 2^b ≤ v := pow_le_pow' (by omega)
  have hk := digits_upper b n
  have hr := ring_upper b n
  dsimp only
  rw [Params.card_KCol_gen]
  simp only [Wb, Jh, Fintype.card_fin, Fintype.card_prod]
  change 2^b * (3*((dimensions b n).N * (dimensions b n).K) + 408*u + (dimensions b n).K) +
    (2^b * ((b*2)*(2*(dimensions b n).K)) + 2*(dimensions b n).K) ≤ _
  have h : 2^b * (3*((dimensions b n).N * (dimensions b n).K) + 408*u + (dimensions b n).K) +
      (2^b * ((b*2)*(2*(dimensions b n).K)) + 2*(dimensions b n).K) ≤
      v*(3*(v*v)+408*v+v) + (v*((v*2)*(2*v))+2*v) := by
    gcongr; exact hb.trans huv
  apply h.trans
  have hv : 1 ≤ v := Nat.one_le_two_pow
  calc v*(3*(v*v)+408*v+v) + (v*((v*2)*(2*v))+2*v) ≤ 512*v^3 := by
         nlinarith [Nat.le_self_pow (by decide : 2 ≠ 0) v,
           Nat.mul_le_mul_left v (Nat.le_self_pow (by decide : 2 ≠ 0) v)]
       _ = 2^(9+3*u*3) := by dsimp [v]; rw [pow_add 2 9 (3*u*3), pow_mul 2 (3*u) 3]; norm_num
       _ ≤ _ := pow_le_pow' (by dsimp [u]; omega)

theorem decryption_margin (b n T : ℕ) (hT : T ≤ n) :
    let D := dimensions b n
    4 * corrBound (setting D) (Wb D) (Jh D) T 16 (2 ^ floodBits b n)
        (2 ^ (boxBits b n - 1)) + 2 < D.q := by
  let u := unitSize b n
  have hu := base_le b n
  have h16 : 16 ≤ 2^floodBits b n :=
    (le_refl (2^4)).trans (pow_le_pow' (by unfold floodBits; omega))
  have he := error_iterate b n (floodBits b n) _ 16 _ _ T hT le_rfl h16 le_rfl le_rfl
  have hm : max 16 (evalBound (setting (dimensions b n)) T 16 (2 ^ floodBits b n)) ≤
      2^(32*u^2 + floodBits b n) := max_le (h16.trans (pow_le_pow' (by omega))) he
  let E := 16*u + (3*u + (32*u^2 + floodBits b n) + (boxBits b n - 1))
  have h := pow_mul_le' (key_columns_upper b n) (pow_mul_le'
    (pow_mul_le' (ring_upper b n) hm rfl) (le_refl (2^(boxBits b n-1))) rfl) (γ := E) rfl
  have h32 : 32 ≤ 2^E := (le_refl (2^5)).trans (pow_le_pow' (by dsimp [E,u]; omega))
  apply Params.four_lt_gen (Nat.add_le_add_left h 16) h32
  change 8*2^E ≤ 2 ^ modulusBits b n
  rw [Nat.mul_comm, show 8 = 2^3 by decide, ← pow_add]
  apply pow_le_pow'
  dsimp [E,u,modulusBits,boxBits,floodBits]
  have := Nat.sub_le (256*(unitSize b n)^2) 1
  nlinarith

end AdvancedEncryption.ExpLUT.LayerFamily
