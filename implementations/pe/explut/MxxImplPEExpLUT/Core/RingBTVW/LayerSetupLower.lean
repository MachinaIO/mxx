import MxxImplPEExpLUT.Core.RingBTVW.LayerSetup
import SigabaNeoStd.Machines.Prog.LiteralCostLower
import SigabaNeoStd.Machines.Prog.FamilyCost

/-! The random public rows force a quadratic counter scan in the charged Setup clock. -/
namespace AdvancedEncryption.RingBTVW.LayerProgram

open SigabaNeo SigabaNeo.Encode SigabaNeo.Tape SigabaNeo.Tape.XProg Family Prog

theorem public_array_length (n N K k : ℕ) (hk : 2^K < 2^k) :
    arrayBits (N := N) n hk = 64*n*k^3*N^2*K := by
  change (Enum.list (α := Fin (n*8) × Fin 2 × Fresh.Col k × Fin k × Fin N)).length *
    ((Enum.list (α := Fin 1)).length * ((Enum.list (α := Fresh.Col k)).length * (N*K))) = _
  simp only [Enum.length_prod, AdvancedEncryption.RingBTVW.Algo.len_fin]
  ring

theorem scale_ge_layers (S n : ℕ) (hS : 0 < S) : n ≤ scale (parameterIndex S n) := by
  have hs : 1 ≤ S*1020 := by omega
  have := Nat.mul_le_mul_left n hs
  have h := index_le (parameterIndex S n)
  unfold parameterIndex at h ⊢
  omega

theorem public_array_lower (S n : ℕ) (hS : 0 < S) :
    let m := parameterIndex S n
    2*n^17 ≤ arrayBits (N := degree m) n (digit_capacity m) := by
  let m := parameterIndex S n
  have hs := scale_ge_layers S n hS
  have hK : n^2 ≤ modulusBits m := (Nat.pow_le_pow_left hs 2).trans
    ((Nat.le_mul_of_pos_left _ (Nat.two_pow_pos 27)).trans_eq (modulusBits_eq m).symm)
  have hk : n^2 ≤ digits m := hK.trans (Nat.le_succ _)
  have hN : n^4 ≤ degree m := (Nat.pow_le_pow_left hs 4).trans
    ((Nat.le_mul_of_pos_left _ (Nat.two_pow_pos 36)).trans_eq (degree_eq m).symm)
  dsimp only
  rw [public_array_length]
  calc 2*n^17 = 2*n*(n^2)^3*(n^4)^2*n^2 := by ring
       _ ≤ 64*n*(digits m)^3*(degree m)^2*modulusBits m := by gcongr; decide

set_option maxHeartbeats 1000000 in
/-- For fixed state count, the table of random public rows has tight degree 17. -/
theorem array_tight (S : ℕ) (hS : 0 < S) :
    TightCost (fun n => arrayBits (N := degree (parameterIndex S n)) n (digit_capacity (parameterIndex S n)))
      (.polynomial 17 (by decide)) := by
  let m := parameterIndex S
  have hi : PolyCost m 1 := ⟨128*(3+S*1020),fun n => by dsimp [m,parameterIndex]; ring_nf; omega⟩
  have hs : PolyCost (fun n => scale (m n)) 1 :=
    ((PolyCost.const 2).mul (hi.add (PolyCost.const 1))).mono fun n => scale_le (m n)
  have hK : PolyCost (fun n => modulusBits (m n)) 2 := by
    simp only [modulusBits_eq]
    exact (PolyCost.const _).mul (hs.pow 2)
  have hN : PolyCost (fun n => degree (m n)) 4 := by
    simp only [degree_eq]
    exact (PolyCost.const _).mul (hs.pow 4)
  have hk : PolyCost (fun n => digits (m n)) 2 := hK.add (PolyCost.const 1)
  have upper : PolyCost (fun n => arrayBits (N := degree (m n)) n (digit_capacity (m n))) 17 := by
    have polynomial := ((((PolyCost.const 64).mul PolyCost.index).mul (hk.pow 3)).mul (hN.pow 2)).mul hK
    apply polynomial.mono
    intro n
    exact (public_array_length n _ _ _ _).le
  apply TightCost.of_polynomial _ (upper.costLe (by decide)) 1
  apply Filter.Eventually.of_forall
  intro n
  have h : n^17 ≤ arrayBits (N := degree (m n)) n (digit_capacity (m n)) :=
    (Nat.le_mul_of_pos_left _ (by decide : 0 < 2)).trans (public_array_lower S n hS)
  rw [one_mul]
  convert (show (n : ℝ)^17 ≤ (arrayBits (N := degree (m n)) n (digit_capacity (m n)) : ℝ) by exact_mod_cast h) using 1
  norm_num

private theorem coins_clock (b : ℕ) (l : Fin 7 → ℕ) :
    (b/2)^2 ≤ timeBoundT (coinsF b) l :=
  (natP_clock_lower (t := 3) (c := 4) (by decide) b l).trans (Nat.le_add_right ..)

theorem setup_clock_lower (S : ℕ) (hS : 0 < S) (n : ℕ) :
    n^34 ≤ (setupMachine S hS n).time := by
  let m := parameterIndex S n
  let b := arrayBits (N := degree m) n (digit_capacity m)
  have hab : 2*n^17 ≤ b := public_array_lower S n hS
  have hb : n^34 ≤ (b/2)^2 := by
    rw [show 34 = 17*2 by decide, pow_mul]
    exact Nat.pow_le_pow_left (by omega) 2
  apply hb.trans
  unfold setupMachine
  change _ ≤ (_ + XProg.timeBoundT (setupProgram ..) _ + _)
  apply le_trans _ (Nat.le_add_right ..)
  apply le_trans _ (Nat.le_add_left ..)
  unfold setupProgram
  iterate 4 apply le_trans _ (Nat.le_add_left ..)
  apply le_trans _ (Nat.le_add_right ..)
  exact coins_clock b _

theorem total_cost_lower (S : ℕ) (hS : 0 < S) (n : ℕ) (impl : Impl PE.sig)
    (usesSetup : impl.machine .setup = setupMachine S hS n) :
    n^34 ≤ PE.cost (PE.BranchingProgram.linearUseParams n) impl := by
  have lower := setup_clock_lower S hS n
  rw [← usesSetup] at lower
  exact lower.trans (((Nat.le_add_right ..).trans (Nat.le_add_right ..)).trans (Nat.le_add_right ..))

end AdvancedEncryption.RingBTVW.LayerProgram
