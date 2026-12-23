import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerCoefficientSpace

namespace AdvancedEncryption.ExpLUT.LayerFamily.Address

open SigabaNeo SigabaNeo.Tape SigabaNeo.Tape.RingVM AdvancedEncryption.PE.TapeBanks

set_option maxHeartbeats 1600000
attribute [local irreducible] PolyCost

/-- A uniform certificate for a component of the physical Mul instruction sequence. -/
private def Phase (p : ℕ → Code) : Prop :=
  ∃ w : ℕ, ∀ i M, i ≤ M →
    Tape.Prog.UBP (first 105 (compile (p i)).flat) M (w*(M+1)^8) M

private theorem fixedPhase (p : Code) (depth : (compile p).flat.tbD ≤ 8) : Phase (fun _ => p) := by
  refine ⟨(compile p).flat.tbC, fun _ M _ => ?_⟩
  apply (Tape.Prog.ubp_global _ M).mono
  · rw [first,Tape.Prog.timeBound_map]
    exact (Tape.Prog.timeBound_le _ (noGrow_flat_compile p) _).trans
      (Nat.mul_le_mul_left _ (Nat.pow_le_pow_right (by omega) depth))
  · rw [first,Tape.Prog.lenBound_map,Tape.Prog.lenBound_eq _ (noGrow_flat_compile p)]

private theorem seekPhase (a b c s : Fin 200) : Phase (segC a b c s) := by
  refine ⟨segmentWeight a b c s, fun i M hi => (segment_bound a b c s i M).mono ?_ le_rfl⟩
  calc
    _ ≤ segmentWeight a b c s * (M+1) * (M+1)^2 := by gcongr
    _ = segmentWeight a b c s * (M+1)^3 := by ring
    _ ≤ _ := Nat.mul_le_mul_left _ (Nat.pow_le_pow_right (by omega) (by decide : 3 ≤ 8))

private theorem consPhase {p : ℕ → Code} {ps : ℕ → List Code}
    (h : Phase p) (k : Phase (fun i => ofList (ps i))) : Phase (fun i => ofList (p i :: ps i)) := by
  obtain ⟨u,hu⟩ := h
  obtain ⟨v,hv⟩ := k
  refine ⟨u+v, fun i M hi => ?_⟩
  rw [Nat.add_mul]
  exact (hu i M hi).seq (hv i M hi)

/-- A capacity M covers segment indices up to M. Eight is the largest compiled clock
degree among the fixed arithmetic calls (attained by the accumulator). -/
theorem multiply_bound : ∃ w : ℕ, ∀ i M, i ≤ M →
    Tape.Prog.UBP (first 105 (compile (mulC i)).flat) M (w*(M+1)^8) M := by
  change Phase mulC
  unfold mulC
  repeat' first | exact seekPhase .. | exact fixedPhase _ (by decide +kernel) | apply consPhase

/-- The physical multiplication clock at the store left by the preceding layers. -/
theorem traversal_multiply_upper (S : ℕ) (hS : 0 < S) (idx : ℕ → ℕ) (hi : ∀ t, idx t ≤ t) :
    PolyCost (fun t => (first 105 (compile (mulC (idx t))).flat).timeBoundT
      ((traverse (dimensions (address S) (t+1)) (address S) t (idx t)).lenBoundT
        ((front S t).lenBoundT (frontInput S hS t)))) 88 := by
  have cap := traversal_space_upper S hS idx (fun t => (hi t).trans (Nat.le_succ t))
  let l t := (traverse (dimensions (address S) (t+1)) (address S) t (idx t)).lenBoundT
    ((front S t).lenBoundT (frontInput S hS t))
  let M t := max (supB (l t)) t
  have hm : PolyCost M 11 := cap.max PolyCost.index
  obtain ⟨w,clock⟩ := multiply_bound
  have time := (PolyCost.const w).mul ((hm.add (PolyCost.const 1)).pow 8)
  exact time.mono fun t => (clock _ (M t) ((hi t).trans (Nat.le_max_right ..)) (l t)
    (fun i => (le_supB _ i).trans (Nat.le_max_left ..))).1

/-- Clock of the physical Mul step at its actual layer entry in the decryptor. -/
noncomputable def multiplyClocks (S : ℕ) (hS : 0 < S) (t i : ℕ) : ℕ :=
  (first 105 (compile (mulC i)).flat).timeBoundT
    ((traverse (dimensions (address S) (t+1)) (address S) t i).lenBoundT
      ((front S t).lenBoundT (frontInput S hS t)))

theorem multiply_clocks_sum_upper (S : ℕ) (hS : 0 < S) :
    PolyCost (fun t => ∑ i ∈ Finset.range (t+1), multiplyClocks S hS t i) (88+1) := by
  have ex t := Finset.exists_mem_eq_sup (Finset.range (t+1))
    (⟨0,Finset.mem_range.mpr (Nat.zero_lt_succ _)⟩) (multiplyClocks S hS t)
  choose idx mem peak using ex
  have per : PolyCost (fun t => multiplyClocks S hS t (idx t)) 88 :=
    traversal_multiply_upper S hS idx fun t => Nat.le_of_lt_succ (Finset.mem_range.mp (mem t))
  apply (per.mul (PolyCost.index.add (PolyCost.const 1))).mono
  intro t
  calc
    _ ≤ ∑ _i ∈ Finset.range (t+1), multiplyClocks S hS t (idx t) := by
      apply Finset.sum_le_sum
      intro i hi
      exact (Finset.le_sup (f := multiplyClocks S hS t) hi).trans_eq (peak t)
    _ = _ := by simp [Nat.mul_comm]

end AdvancedEncryption.ExpLUT.LayerFamily.Address
