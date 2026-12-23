import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerValueClock

namespace AdvancedEncryption.ExpLUT.LayerFamily.Address
open SigabaNeo SigabaNeo.Tape Tape.Prog Tape.RingVM AdvancedEncryption.PE.TapeBanks
open AdvancedEncryption.ExpLUT.Prog PackedDegree

attribute [local irreducible] PolyCost

private abbrev D (b t : ℕ) := dimensions b (t+1)
private abbrev phys (c : Code) := first 105 (compile c).flat
private abbrev FamilyPhase (p : ℕ → Tape.Prog 352) (d : ℕ) := ∀ l, FitsDegrees matrixGrade l →
  PolyCost (fun t => (p t).timeBoundT (l t)) d ∧ FitsDegrees matrixGrade (fun t => (p t).lenBoundT (l t))

private theorem serial {p q : ℕ → Tape.Prog 352} {d} (a : FamilyPhase p d) (b : FamilyPhase q d) :
    FamilyPhase (fun t => .seq (p t) (q t)) d := by
  intro l hl
  obtain ⟨f,v⟩ := a l hl
  obtain ⟨u,w⟩ := b _ v
  exact ⟨by simpa only [timeBoundT_seq,Nat.max_self] using f.add u,w⟩

set_option maxRecDepth 500000
set_option maxHeartbeats 400000

private theorem block (p : Tape.Prog 352) {d} (ok : closed 11 5 matrixLayout d p = true) :
    FamilyPhase (fun _ => p) d := DegreePhase.of_closed ok

private theorem coefficient (b : ℕ) (idx : ℕ → ℕ) (hi : ∀ t, idx t ≤ t) (j : ℕ) :
    FamilyPhase (fun t => second 247 (coefficientProgram (D b t) b t (idx t) j)) 25 := by
  intro l hl
  have cap := hl.peak (d := 11) fun k => min_le_left ..
  refine ⟨(coefficient_clock_degree b idx (fun _ => j) hi l cap).weaken (by decide),fun k => ?_⟩
  let M t := supB (l t) + coefficientCapacity (D b t) b t + 2^b
  have hm : PolyCost M 11 := (cap.add (coefficient_capacity_degree b)).add (PolyCost.const (2^b))
  by_cases left : k.val < 247
  · have kept (t) : (second 247 (coefficientProgram (D b t) b t (idx t) j)).lenBoundT (l t) k = l t k := by
      apply lenBoundT_of_preserves
      apply preserves_map_of_not_mem
      intro a eq
      have ha := congrArg Fin.val eq
      simp at ha
      omega
    exact (hl k).mono fun t => (kept t).le
  · have full : ∀ i : Fin 352, 247 ≤ i.val → matrixGrade i = 11 := by decide +kernel
    rw [full k (by omega)]
    apply hm.mono
    intro t
    have m : coefficientCapacity (D b t) b (idx t) ≤ coefficientCapacity (D b t) b t := by
      unfold coefficientCapacity
      gcongr
      exact hi t
    exact (coefficient_capacity _ _ _ _ _ (M t) (m.trans ((Nat.le_add_left ..).trans (Nat.le_add_right ..)))
      (Nat.le_add_left ..)).right _ (fun a => (le_supB _ a).trans ((Nat.le_add_right ..).trans (Nat.le_add_right ..))) k

private abbrev selector : Fin 352 := Fin.castAdd 105 (tWd 20)
private def selectorState := write matrixLayout selector.val 7
private abbrev selectorGrade (k : Fin 352) := grade 11 selectorState k.val
private theorem selector_grades : ∀ k : Fin 352,
    selectorGrade k = if k = selector then 2 else matrixGrade k := by decide +kernel
private theorem selector_subset (k : Fin 352) : selectorGrade k ≤ matrixGrade k := by
  rw [selector_grades]
  split
  · rename_i h; subst k; decide +kernel
  · exact le_rfl
private theorem round_cert : DegreePhase selectorGrade 25 (phys roundC) :=
  DegreePhase.of_closed (by decide +kernel : closed 11 5 selectorState 25 (phys roundC) = true)
private theorem attachSelector (w : List Bool) :
    first 105 ((Tape.Prog.putW (tWd 20) w).seq (compile roundC).flat) =
      (Tape.Prog.putW selector w).seq (phys roundC) := by
  exact congrArg (fun x => x.seq (phys roundC)) (EncW.map_putW_enc (Fin.castAdd 105) (tWd 20) w)

private theorem selectedRound (b j : ℕ) : FamilyPhase (fun t =>
    first 105 ((Tape.Prog.putW (tWd 20) (List.replicate (κD (D b t) j) false)).seq (compile roundC).flat)) 25 := by
  simp only [attachSelector]
  let w t := List.replicate (κD (D b t) j) false
  let put t := Tape.Prog.putW selector (w t)
  have width : PolyCost (fun t => (w t).length) 2 := by
    apply ((PolyCost.const 2).mul (order_upper b)).mono
    intro t
    simp only [w,List.length_replicate]
    exact Nat.le_of_lt (Nat.mod_lt _ (by have := (D b t).N_pos; omega))
  intro l hl
  have cap := hl.peak (d := 11) fun k => min_le_left ..
  have cnt := width.add (PolyCost.const 1)
  have load : PolyCost (fun t => (put t).timeBoundT (l t)) 13 := by
    apply (cnt.mul (((PolyCost.const 2).mul (cap.add cnt)).add (PolyCost.const 5))).mono
    intro t
    simpa only [put,pcount_putW] using timeBoundT_le_pcount (put t) (loopFree_putW ..) (l t) (le_supB _)
  have fitted : FitsDegrees selectorGrade (fun t => (put t).lenBoundT (l t)) := by
    intro k
    rw [selector_grades]
    simp only [put,lenBoundT_putW,Function.update_apply]
    by_cases e : k = selector
    · subst k; simpa using width
    · simpa only [ite_eq_right e] using hl k
  obtain ⟨clock,out⟩ := round_cert _ fitted
  refine ⟨?_,fun k => (out k).weaken (selector_subset k)⟩
  change PolyCost (fun t => (put t).timeBoundT (l t) + (phys roundC).timeBoundT ((put t).lenBoundT (l t))) 25
  simpa only [show max 13 25 = 25 by decide] using load.add clock

private theorem productPhase (b j : ℕ) : FamilyPhase (fun t => first 105 (productAddress (D b t) j)) 25 := by
  have roundsPhase (k : ℕ) : FamilyPhase (fun t => first 105 (rounds (D b t) j k)) 25 := by
    induction k with
    | zero => exact block _ (by decide +kernel)
    | succ k ih =>
      refine serial ih (serial (block (phys loadOperands) (by decide +kernel)) ?_)
      unfold addressRound
      split
      · exact selectedRound b k
      · exact block _ (by decide +kernel)
  exact serial (block (phys seedAddress) (by decide +kernel))
    (serial (block (phys rewind) (by decide +kernel)) (roundsPhase b))

private theorem addressPhase (b : ℕ) (idx : ℕ → ℕ) (hi : ∀ t, idx t ≤ t) (j : ℕ) :
    FamilyPhase (fun t => addAddress (D b t) b t (idx t) j) 25 :=
  serial (productPhase b j) (serial (block _ (by decide +kernel)) (serial (coefficient b idx hi j)
    (serial (block _ (by decide +kernel)) (block (phys accumulate) (by decide +kernel)))))

private theorem tablePhase (b : ℕ) (idx : ℕ → ℕ) (hi : ∀ t, idx t ≤ t) (k : ℕ) :
    FamilyPhase (fun t => addressSum (D b t) b t (idx t) k) 25 := by
  induction k with
  | zero => exact block _ (by decide +kernel)
  | succ k ih => exact serial ih (addressPhase b idx hi k)

private noncomputable abbrev layerEntry (S : ℕ) (hS : 0 < S) (t i : ℕ) :=
  (traverse (D (address S) t) (address S) t i).lenBoundT ((front S t).lenBoundT (frontInput S hS t))

private theorem reassociate (p q v : Tape.Prog 352) (l : Fin 352 → ℕ) :
    ((p.seq q).seq v).timeBoundT l = p.timeBoundT l + (q.seq v).timeBoundT (p.lenBoundT l) :=
  Nat.add_assoc ..

private theorem layer_split (dim : Dims) (b t i : ℕ) (l : Fin 352 → ℕ) :
    (layer dim b t i).timeBoundT l = (phys (mulC i)).timeBoundT l +
      ((phys zeroSum).seq ((addressSum dim b t i (2^dim.b)).seq (phys finishLayer))).timeBoundT
        ((phys (mulC i)).lenBoundT l) :=
  reassociate (phys (mulC i)) (phys zeroSum) _ l

private theorem tailPhase (b : ℕ) (idx : ℕ → ℕ) (hi : ∀ t, idx t ≤ t) :
    FamilyPhase (fun t => (phys zeroSum).seq ((addressSum (D b t) b t (idx t) (2^b)).seq
      (phys finishLayer))) 25 :=
  serial (block (phys zeroSum) (by decide +kernel)) (serial (tablePhase b idx hi (2^b))
    (block (phys finishLayer) (by decide +kernel)))

private theorem layer_upper (S : ℕ) (hS : 0 < S) (idx : ℕ → ℕ) (hi : ∀ t, idx t ≤ t) :
    PolyCost (fun t => (layer (D (address S) t) (address S) t (idx t)).timeBoundT
      (layerEntry S hS t (idx t))) 25 := by
  let b := address S
  let input t := (phys (mulC (idx t))).lenBoundT (layerEntry S hS t (idx t))
  have rem := (tailPhase b idx hi input (after_multiply_degrees S hS idx hi)).1
  exact ((multiply_layer_upper S hS idx hi).add rem).mono fun t =>
    (layer_split (D b t) b t (idx t) (layerEntry S hS t (idx t))).le

/-- Complete machine clock, including the terminal decode and the address summation in every layer. -/
theorem decryption_clock_degree (S : ℕ) (hS : 0 < S) :
    PolyCost (fun t => (machine S hS t).time) 26 := by
  let b := address S
  let f t i := (layer (D b t) b t i).timeBoundT (layerEntry S hS t i)
  have existsPeak (t : ℕ) := Finset.exists_mem_eq_sup (Finset.range (t+1))
    (show (Finset.range (t+1)).Nonempty from ⟨0,Finset.mem_range.mpr (Nat.zero_lt_succ _)⟩) (f t)
  choose idx mem peak using existsPeak
  have each := layer_upper S hS idx fun t => Nat.le_of_lt_succ (Finset.mem_range.mp (mem t))
  have sum : PolyCost (fun t => ∑ i ∈ Finset.range (t+1), f t i) 26 := by
    apply ((PolyCost.index.add (PolyCost.const 1)).mul each).mono
    intro t
    calc ∑ i ∈ Finset.range (t+1), f t i ≤ ∑ _i ∈ Finset.range (t+1), f t (idx t) :=
           Finset.sum_le_sum fun _ hi => (Finset.le_sup (f := f t) hi).trans_eq (peak t)
         _ = _ := by simp [f,b]
  have base := ((PolyCost.const 2).mul (front_bounds S hS).2).add (PolyCost.const 3)
  have full := (base.add sum).add (decryption_remainder_of_finish S hS (finish_clock_refined S hS))
  exact full.mono fun t => ((decryption_clock_split S hS t).trans (congrArg (· + decryptionRemainder S hS t)
    (traversal_clock_sum (D b t) b t _ (t+1)))).le

private theorem charged_bound (M : ℕ → Machine) (tapes : ∀ t, (M t).tapes = 352)
    (clock : PolyCost (fun t => (M t).time) 26)
    (states : PolyCost (fun t => (M t).states) 11) :
    PolyCost (fun t => (t+1)*(M t).time+(M t).descLen) 27 := by
  have cost := Machine.polyCost_bitLength (M := M) (k := 352) tapes clock states
  exact ((PolyCost.index.add (PolyCost.const 1)).mul clock).add (cost.mono fun t => Nat.le_add_left ..)

/-- Repeated decryptions charge their common transition table once. -/
theorem charged_decryption_degree (S : ℕ) (hS : 0 < S) :
    PolyCost (fun t => (t+1)*(machine S hS t).time+(machine S hS t).descLen) 27 :=
  charged_bound _ (fun _ => rfl) (decryption_clock_degree S hS) (machine_states_upper S hS)

/-- The complete decryption charge in the PE harness has tight degree 27. -/
theorem charged_decryption_tight (S : ℕ) (hS : 0 < S) :
    TightCost (fun t => (t+1)*(machine S hS t).time+(machine S hS t).descLen)
      (.polynomial 27 (by decide)) := by
  apply TightCost.of_polynomial _ ((charged_decryption_degree S hS).costLe (by decide)) 1
  exact Filter.Eventually.of_forall fun t => by
    have lb := (Nat.pow_le_pow_left (Nat.le_succ t) 27).trans
      ((charged_decryption_accumulator_lower S hS t).trans (Nat.le_add_right _ (machine S hS t).descLen))
    rw [one_mul]
    convert (show (t:ℝ)^27 ≤ (((t+1)*(machine S hS t).time+(machine S hS t).descLen:ℕ):ℝ) from by
      exact_mod_cast lb) using 1
    norm_num

end AdvancedEncryption.ExpLUT.LayerFamily.Address
