import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerMultiplyTight

namespace AdvancedEncryption.ExpLUT.LayerFamily.Address
open SigabaNeo SigabaNeo.Tape Tape.Prog Tape.RingVM AdvancedEncryption.PE.TapeBanks
open AdvancedEncryption.ExpLUT.Prog

private noncomputable abbrev entry (S : ℕ) (hS : 0 < S) (idx : ℕ → ℕ) (t : ℕ) :=
  (traverse (dimensions (address S) (t+1)) (address S) t (idx t)).lenBoundT
    ((front S t).lenBoundT (frontInput S hS t))

/-- Work of the address computations and their two accumulator transfers in all layers. -/
noncomputable def addressWork (S : ℕ) (hS : 0 < S) (t : ℕ) :=
  let D := dimensions (address S) (t+1)
  ∑ i ∈ Finset.range (t+1), ((layer D (address S) t i).timeBoundT (entry S hS (fun _ => i) t)
    - multiplyClocks S hS t i)

private theorem combine_bounds {x a m f l k C L R : ℕ}
    (eq : x = l + (a+m) + f) (lm : k ≤ m) (hm : m ≤ C*k)
    (front : l ≤ L*k) (finish : f ≤ R*k) :
    a+k ≤ x ∧ x ≤ a+(C+R+L)*k := by
  simp only [Nat.add_mul]
  omega

theorem traversal_clock_sum (D : Dims) (b t : ℕ) (l : Fin 352 → ℕ) (k : ℕ) :
    (traverse D b t k).timeBoundT l = 2*supB l+3 +
      ∑ i ∈ Finset.range k, (layer D b t i).timeBoundT ((traverse D b t i).lenBoundT l) := by
  induction k with
  | zero => simp only [Finset.range_zero,Finset.sum_empty,Nat.add_zero]; rfl
  | succ k ih => rw [traverse,timeBoundT_seq,ih,Finset.sum_range_succ,Nat.add_assoc]

private theorem first_le_layer (D : Dims) (b t i : ℕ) (l : Fin 352 → ℕ) :
    (first 105 (compile (mulC i)).flat).timeBoundT l ≤ (layer D b t i).timeBoundT l :=
  (Nat.le_add_right _ _).trans (Nat.le_add_right _ _)

/-- All remaining work in one submitted Dec clock has tight degree 26. -/
theorem decryption_outside_addresses (S : ℕ) (hS : 0 < S) :
    ∃ C : ℕ, ∀ t, let n := t+1
      let a := addressWork S hS t
      a+n^26 ≤ (machine S hS t).time ∧ (machine S hS t).time ≤ a+C*n^26 := by
  obtain ⟨c,mults⟩ := multiply_layers_bounds S hS
  obtain ⟨r,rest⟩ := decryption_remainder_of_finish S hS (finish_clock_refined S hS)
  have start := (PolyCost.const 2).mul (front_bounds S hS).2 |>.add (PolyCost.const 3)
  obtain ⟨v,cap⟩ := start
  refine ⟨c+r+v,fun t => ?_⟩
  let D := dimensions (address S) (t+1)
  let l := (front S t).lenBoundT (frontInput S hS t)
  let part i := (layer D (address S) t i).timeBoundT (entry S hS (fun _ => i) t)
  let mult := multiplyClocks S hS t
  have accumulated := traversal_clock_sum D (address S) t l (t+1)
  change _ = _ + ∑ i ∈ Finset.range (t+1), part i at accumulated
  have terms (i : ℕ) : mult i ≤ part i := first_le_layer D (address S) t i _
  have sum : ∑ i ∈ Finset.range (t+1), part i =
      addressWork S hS t + ∑ i ∈ Finset.range (t+1), mult i := by
    unfold addressWork
    rw [← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun i _ => (Nat.sub_add_cancel (terms i)).symm
  have total := decryption_clock_split S hS t
  change (machine S hS t).time = (traverse D (address S) t (t+1)).timeBoundT l + _ at total
  rw [sum] at accumulated
  have eq := total.trans (congrArg (· + decryptionRemainder S hS t) accumulated)
  have input : 2*supB l+3 ≤ v*(t+1)^11 := cap t
  have tail : decryptionRemainder S hS t ≤ r*(t+1)^23 := rest t
  have h1 := input.trans (Nat.mul_le_mul_left v (Nat.pow_le_pow_right (Nat.succ_pos t) (by decide : 11 ≤ 26)))
  have h2 := tail.trans (Nat.mul_le_mul_left r (Nat.pow_le_pow_right (Nat.succ_pos t) (by decide : 23 ≤ 26)))
  simp only [Nat.succ_eq_add_one] at h1 h2
  obtain ⟨lo,hi⟩ := mults t
  dsimp only at lo hi ⊢
  change _ ≤ ∑ i ∈ Finset.range (t+1), mult i at lo
  change ∑ i ∈ Finset.range (t+1), mult i ≤ _ at hi
  exact combine_bounds eq lo hi h1 h2

end AdvancedEncryption.ExpLUT.LayerFamily.Address
