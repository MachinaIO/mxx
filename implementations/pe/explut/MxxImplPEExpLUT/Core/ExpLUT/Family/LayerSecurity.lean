import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerSamplingLoss
import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerRegistry
import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerReductionChallenge
import MxxImplPEExpLUT.Core.ExpLUT.AH.CircBridge
import MxxImplPEExpLUT.Core.Utils.Game.Assembly
import SigabaNeoStd.Crypto.QuadLoss

namespace AdvancedEncryption.ExpLUT.LayerFamily
open SigabaNeo
open PE.BranchingProgram
open scoped ENNReal

noncomputable def statisticalLoss (S n : ℕ) : ℝ≥0∞ :=
  (Fintype.card (Growing.Attribute n) : ℝ≥0∞) *
    (hashFloodLoss (address S) n + samplingLoss (dimensions (address S) n) n)

theorem statistical_budget (S : ℕ) :
    ∀ᶠ n : ℕ in Filter.atTop, 4*(2 : ℝ)^n*(statisticalLoss S n).toReal^2 ≤ 1 := by
  filter_upwards [attribute_sampling_loss (address S), Filter.eventually_ge_atTop 2] with n hs hn
  let ε := ((2 : ℝ≥0∞)^(n+1))⁻¹
  have bound : statisticalLoss S n ≤ ((2 : ℝ≥0∞)^n)⁻¹ := by
    rw [statisticalLoss,mul_add]
    calc _ ≤ ε+ε := add_le_add (attribute_hash_flood_loss _ _) (hs.trans (ENNReal.inv_le_inv.mpr
              (pow_le_pow_right₀ (by norm_num) (by omega : n+1 ≤ 2*n+3))))
         _ = _ := by
            unfold ε
            rw [←two_mul,pow_succ',ENNReal.mul_inv (Or.inl two_ne_zero) (Or.inl ENNReal.ofNat_ne_top),
              ←mul_assoc,ENNReal.mul_inv_cancel two_ne_zero ENNReal.ofNat_ne_top,one_mul]
  have realBound := ENNReal.toReal_mono (ENNReal.inv_ne_top.mpr (pow_ne_zero _ two_ne_zero)) bound
  rw [ENNReal.toReal_inv,ENNReal.toReal_pow,ENNReal.toReal_ofNat] at realBound
  have four : (4 : ℝ) ≤ 2^n := (show (4:ℝ) = 2^2 by norm_num).le.trans (pow_le_pow_right₀ (by norm_num) hn)
  calc _ ≤ (2:ℝ)^n*2^n*(((2:ℝ)^n)⁻¹)^2 := by gcongr
       _ = _ := by field_simp

private noncomputable abbrev hidingExperiment (S : ℕ) (hS : 0 < S) (n : ℕ) (A : Machine 3) : Problem :=
  let U := Growing.univ S hS n
  let p := linearUseParams n
  let I := implementation S hS n
  .decision ((PE.real U p I A).map PE.view) ((PE.ideal U p I (simulator S hS n) A).map PE.view)

open Prog PE.Generic Cslib.Probability

set_option maxRecDepth 12000
set_option maxHeartbeats 1500000
attribute [local irreducible] dimensions implementation setupSamplingLoss ciphertextSamplingLoss
  cbdR floodR helperMap reductionGame guardedOutput hashFloodLoss

/-- Acceptance in the algebraic circular Ring-LWE experiment, including adaptive key queries. -/
noncomputable def circularTest (S : ℕ) (hS : 0 < S) (t : ℕ) (A : Machine 3) (D : Machine)
    (inst : CircInst (setting (dimensions (address S) (t+1))) (Wb (dimensions (address S) (t+1)))
      (Jh (dimensions (address S) (t+1)))) :=
  (reductionGame hS t A inst).bind (guardedOutput (U := Growing.univ S hS (t+1)) D)

noncomputable def circularGap (S : ℕ) (hS : 0 < S) (t : ℕ) (A : Machine 3) (D : Machine) : ℝ :=
  let d := dimensions (address S) (t+1)
  let test := circularTest S hS t A D
  let real := circReal (setting d) (Wb d) (Jh d) (helperMap d) (cbdR d 16) (cbdR d 16)
  let uniform := circUnif (setting d) (Wb d) (Jh d)
  |((real.bind test) true).toReal - ((uniform.bind test) true).toReal|

/-- The actual harness advantage is bounded by the gap on algebraic instances and
the endpoint errors. Two additional sampling errors fit when implementing the test. -/
theorem gain_le_circular_gap (S : ℕ) (hS : 0 < S) :
    ∀ᶠ t : ℕ in Filter.atTop, ∀ (A : Machine 3) (D : Machine),
      PE.Admissible (Growing.univ S hS (t+1)) (linearUseParams (t+1)) (implementation S hS (t+1))
        (simulator S hS (t+1)) A →
      let d := dimensions (address S) (t+1)
      let errors := hashFloodLoss (address S) (t+1) + 2*setupSamplingLoss d (t+1) + ciphertextSamplingLoss d (t+1)
      Real.sqrt ((hidingExperiment S hS (t+1) A).gain D) ≤ errors.toReal + circularGap S hS t A D ∧
        errors.toReal + 2*(epsRed d).toReal ≤ (statisticalLoss S (t+1)).toReal := by
  have shift : Filter.Tendsto (fun t : ℕ => t+1) Filter.atTop Filter.atTop :=
    Filter.tendsto_atTop_mono (fun n => Nat.le_succ n) Filter.tendsto_id
  filter_upwards [shift.eventually (layer_flood_loss (address S)),
    shift.eventually (attribute_sampling_loss (address S))] with t flood small
  intro A D ha d errors
  let n := t+1
  let b := address S
  let U := Growing.univ S hS n
  let gap := circularGap S hS t A D
  have card : 1 ≤ (Fintype.card (Growing.Attribute n) : ℝ≥0∞) := by
    exact_mod_cast Fintype.card_pos_iff.mpr (inferInstance : Nonempty (Growing.Attribute n))
  have total : errors + 2*epsRed d ≤ statisticalLoss S n := by
    unfold statisticalLoss
    calc
      _ = hashFloodLoss b n + samplingLoss d n := by unfold errors samplingLoss; ac_rfl
      _ ≤ _ := le_mul_of_one_le_left' card
  have fin : statisticalLoss S n ≠ ⊤ := by
    unfold statisticalLoss
    rw [mul_add]
    exact ENNReal.add_ne_top.mpr ⟨ne_top_of_le_ne_top (by simp) (attribute_hash_flood_loss b n),
      ne_top_of_le_ne_top (by simp) small⟩
  have ef := ne_top_of_le_ne_top fin ((le_self_add : errors ≤ errors+2*epsRed d).trans total)
  have combined := ne_top_of_le_ne_top fin total
  have spare := (ENNReal.add_ne_top.mp combined).2
  have accounting := ENNReal.toReal_mono fin total
  rw [ENNReal.toReal_add ef spare,ENNReal.toReal_mul,ENNReal.toReal_ofNat] at accounting
  refine ⟨?_,accounting⟩
  have dist := implementation_game_chain hS t A (guardedOutput (U := Growing.univ S hS (t+1)) D) (gap := ENNReal.ofReal gap) flood (closeTo_bool _ _)
  have eq : setupSamplingLoss d n + hashFloodLoss b n + ENNReal.ofReal gap +
      (setupSamplingLoss d n + ciphertextSamplingLoss d n) = errors + ENNReal.ofReal gap := by
    dsimp only [errors]
    rw [two_mul]; ac_rfl
  change CloseTo _ _ (setupSamplingLoss d n + hashFloodLoss b n + ENNReal.ofReal gap +
      (setupSamplingLoss d n + ciphertextSamplingLoss d n)) at dist
  rw [eq] at dist
  have finite := ENNReal.add_ne_top.mpr ⟨ef, ENNReal.ofReal_ne_top (r := gap)⟩
  have key := CloseTo.abs_toReal_sub_le (ε := (errors + ENNReal.ofReal gap).toReal)
    ENNReal.toReal_nonneg ((ENNReal.ofReal_toReal finite).symm ▸ dist) {true}
  rw [PMF.toOuterMeasure_apply_singleton,PMF.toOuterMeasure_apply_singleton,ENNReal.toReal_add ef
    ENNReal.ofReal_ne_top,ENNReal.toReal_ofReal (show 0 ≤ gap from abs_nonneg _)] at key
  rw [hidingExperiment,Problem.gain,Real.sqrt_sq_eq_abs,guarded_acceptance _ _ ha.1,guarded_acceptance _ _ ha.2]
  exact key

/-- The remaining computational step for the submitted machines. Both gains are the
harness's squared distinguishing advantage. The cost includes the two original machines. -/
def ReductionBound (S : ℕ) (hS : 0 < S) (C : ℕ → ℕ) : Prop :=
  ∀ᶠ n : ℕ in Filter.atTop, ∀ A : Machine 3,
    PE.Admissible (Growing.univ S hS n) (linearUseParams n) (implementation S hS n) (simulator S hS n) A →
    ∀ D : Machine, ∃ R : Machine,
      (R.cost : ℝ) ≤ C n*((A.cost+D.cost : ℕ) : ℝ)^2 ∧
      Real.sqrt ((hidingExperiment S hS n A).gain D) ≤ (statisticalLoss S n).toReal +
        Real.sqrt (((assumptions ()).problem S n).gain R)

/-- A bounded machine may approximate the algebraic test on each encoded instance
by the finite-bit sampling error. This suffices on both registry distributions. -/
theorem reduction_of_instance_tests (S : ℕ) (hS : 0 < S) (C : ℕ → ℕ)
    (tests : ∀ᶠ t : ℕ in Filter.atTop, ∀ (A : Machine 3) (D : Machine),
      PE.Admissible (Growing.univ S hS (t+1)) (linearUseParams (t+1)) (implementation S hS (t+1))
        (simulator S hS (t+1)) A →
      let d := dimensions (address S) (t+1)
      ∃ R : Machine, (R.cost : ℝ) ≤ C (t+1)*((A.cost+D.cost : ℕ) : ℝ)^2 ∧
        ∀ i : CInst d, CloseTo (circularTest S hS t A D i)
          ((R.run (Prog.enc d i)).map (fun w => decide (w = [true]))) (epsRed d)) :
    ReductionBound S hS C := by
  obtain ⟨k,ready⟩ := Filter.eventually_atTop.1 (tests.and (gain_le_circular_gap S hS))
  apply Filter.eventually_atTop.2
  refine ⟨k+1,?_⟩
  intro n hn A ha D
  obtain ⟨t,rfl⟩ := Nat.exists_eq_succ_of_ne_zero (by omega : n ≠ 0)
  obtain ⟨machines,bounds⟩ := ready t (by omega)
  obtain ⟨R,cost,law⟩ := machines A D ha
  refine ⟨R,cost,?_⟩
  let d := dimensions (address S) (t+1)
  let real := circReal (setting d) (Wb d) (Jh d) (helperMap d) (cbdR d 16) (cbdR d 16)
  let uniform := circUnif (setting d) (Wb d) (Jh d)
  let value (μ : PMF (CInst d)) := ((μ.bind (circularTest S hS t A D)) true).toReal
  let acc (μ : PMF (CInst d)) := R.acceptProb (μ.map (Prog.enc d))
  have finite : epsRed d ≠ ⊤ := by unfold epsRed epsU; finiteness
  have approx (μ : PMF (CInst d)) : |value μ - acc μ| ≤ (epsRed d).toReal := by
    have close := CloseTo.bind_right μ (fun i _ => law i)
    have key := CloseTo.abs_toReal_sub_le ENNReal.toReal_nonneg
      ((ENNReal.ofReal_toReal finite).symm ▸ close) {true}
    rw [PMF.toOuterMeasure_apply_singleton,PMF.toOuterMeasure_apply_singleton] at key
    apply le_trans (le_of_eq ?_) key
    congr 2
    unfold acc Machine.acceptProb
    rw [PMF.bind_map,← PMF.map_bind,PMF.map_apply,tsum_eq_single [true]]
    · simp [d]
    · intro w hw; simp [hw]
  have realLaw : SigabaNeo.Lattices.CircularRingLWE.realLaw (circParamsD d) = real.map (Prog.enc d) :=
    by simpa only [real,χcbd,cbdR,ringLawD,SigabaNeo.Lattices.polyOf] using realLaw_circParamsD d
  have unifLaw := idealLaw_circParamsD d
  change _ ≤ _ + Real.sqrt ((R.acceptProb _ - R.acceptProb _)^2)
  rw [Real.sqrt_sq_eq_abs]
  change _ ≤ _ + |R.acceptProb (SigabaNeo.Lattices.CircularRingLWE.realLaw (circParamsD d)) -
    R.acceptProb (SigabaNeo.Lattices.CircularRingLWE.idealLaw (circParamsD d))|
  rw [realLaw,unifLaw]
  obtain ⟨g,room⟩ := bounds A D ha
  change _ ≤ _ + |value real - value uniform| at g
  change _ ≤ _ + |acc real - acc uniform|
  have first := abs_sub_le (value real) (acc real) (value uniform)
  have second := abs_sub_le (acc real) (acc uniform) (value uniform)
  have r := approx real
  have u := approx uniform
  rw [abs_sub_comm] at u
  linarith

/-- Acceptance on individual encoded instances is the only distributional condition
on the reduction machine. Sampling losses are discharged by the joint game. -/
def InstanceTests (S : ℕ) (hS : 0 < S) (C : ℕ → ℕ) : Prop :=
  ∀ᶠ t : ℕ in Filter.atTop, ∀ (A : Machine 3) (D : Machine),
    PE.Admissible (Growing.univ S hS (t+1)) (linearUseParams (t+1)) (implementation S hS (t+1))
      (simulator S hS (t+1)) A →
    let d := dimensions (address S) (t+1)
    ∃ R : Machine, (R.cost : ℝ) ≤ C (t+1)*((A.cost+D.cost : ℕ) : ℝ)^2 ∧
      ∀ i : CInst d, R.run (Prog.enc d i) [true] =
        ((ReductionSetup.game S t hS A i).bind (guardedOutput (U := Growing.univ S hS (t+1)) D)) true

/-- A test on the canonical decoded words supplies a registry test, with the parser's
measured cost factor charged to each security index. -/
theorem instanceTests_of_decoded (S : ℕ) (hS : 0 < S) (C : ℕ → ℕ)
    (tests : ∀ᶠ t : ℕ in Filter.atTop, ∀ (A : Machine 3) (D : Machine),
      PE.Admissible (Growing.univ S hS (t+1)) (linearUseParams (t+1)) (implementation S hS (t+1))
        (simulator S hS (t+1)) A →
      let d := dimensions (address S) (t+1)
      ∃ M : Machine, M.cost ≤ C (t+1)*(A.cost+D.cost)^2 ∧
        ∀ i : CInst d, M.run (dwR d (Prog.enc d i)) [true] =
          ((ReductionSetup.game S t hS A i).bind (guardedOutput (U := Growing.univ S hS (t+1)) D)) true) :
    InstanceTests S hS (fun n => ReductionSetup.decoderFactor S n * C n) := by
  filter_upwards [tests] with t test
  intro A D ha
  obtain ⟨M,cost,law⟩ := test A D ha
  let parser := ReductionSetup.decoder S (t+1)
  refine ⟨parser.andThenLin M,?_,fun i => ?_⟩
  · exact_mod_cast (parser.cost_andThenLin_le_mul M).trans
      ((Nat.mul_le_mul_left (ReductionSetup.decoderFactor S (t+1)) cost).trans_eq (Nat.mul_assoc ..).symm)
  · rw [ReductionSetup.compose_run]
    exact law i

theorem InstanceTests.reduction {S : ℕ} {hS : 0 < S} {C : ℕ → ℕ}
    (tests : InstanceTests S hS C) : ReductionBound S hS C := by
  apply reduction_of_instance_tests
  filter_upwards [tests] with t ht
  intro A D ha
  obtain ⟨R,cost,law⟩ := ht A D ha
  refine ⟨R,cost,fun i => ?_⟩
  have wordTest := law i
  rw [ReductionSetup.game_eq] at wordTest
  have eq := wordTest.trans (trapdoor_game_acceptance hS t A i
    (guardedOutput (U := Growing.univ S hS (t+1)) D) (fun o bad => by
      unfold guardedOutput
      rw [ite_eq_left (by exact bad)]
      simp)).symm
  let d := dimensions (address S) (t+1)
  let μ := (R.run (Prog.enc d i)).map (fun w => decide (w = [true]))
  have bit : μ true = R.run (Prog.enc d i) [true] := by
    unfold μ
    rw [PMF.map_apply,tsum_eq_single [true]]
    · simp
    · intro w hw; simp [hw]
  have near := (sampled_reduction_close hS t A i).bind_left (guardedOutput (U := Growing.univ S hS (t+1)) D)
  have same := closeTo_bool ((sampledReductionGame hS t A i).bind
    (guardedOutput (U := Growing.univ S hS (t+1)) D)) μ
  rw [bit,eq,sub_self,abs_zero,ENNReal.ofReal_zero] at same
  simpa only [circularTest, μ, d, add_zero] using near.trans same

/-- A costed circular Ring-LWE reduction implies the exact attribute-hiding clause
for this implementation and its simulator. -/
theorem indexed_hiding_of_reduction (S : ℕ) (hS : 0 < S) (hard : (premise S).Holds)
    {C : ℕ → ℕ} {u : Growth} (hc : CostLe C u) (hu : u < Growth.linearExponent)
    (red : ReductionBound S hS C) :
    PE.IndexedAttributeHiding (Growing.univ S hS) linearUseParams Growth.linearExponent (implementation S hS) := by
  apply PE.indexedHiding_of_concrete _ _ _ (Filter.Eventually.of_forall fun _ => le_rfl)
  filter_upwards [red,pointwise_budget S hard,statistical_budget S,PE.eventually_quad_budget hc hu]
    with n reductions hardness stat budget
  refine ⟨simulator S hS n, ?_⟩
  intro A ha D
  obtain ⟨R,cost,adv⟩ := reductions A ha D
  let B : ℝ := ((A.cost+D.cost : ℕ) : ℝ)
  let g := Real.sqrt ((hidingExperiment S hS n A).gain D)
  let d := Real.sqrt (((assumptions ()).problem S n).gain R)
  have hg : g^2 = (hidingExperiment S hS n A).gain D := Real.sq_sqrt (Problem.gain_nonneg ..)
  have hd : d^2 = ((assumptions ()).problem S n).gain R := Real.sq_sqrt (Problem.gain_nonneg ..)
  have cb : (0:ℝ) < C n := by
    by_contra! h
    have hc0 : (C n : ℝ) = 0 := le_antisymm h (Nat.cast_nonneg _)
    rw [hc0,zero_mul] at cost
    have one : (1:ℝ) ≤ R.cost := by exact_mod_cast R.one_le_cost
    linarith
  have hb : (1:ℝ) ≤ B := by
    dsimp [B]
    exact_mod_cast (A.one_le_cost.trans (Nat.le_add_right A.cost D.cost))
  have room := budget.trans (pow_le_pow_right₀ (by norm_num : (1:ℝ) ≤ 2) (by omega : 4*n ≤ 6*n))
  have hr : (2:ℝ)^(6*n)*d^2 ≤ C n*B^2 := hd ▸ (hardness R).trans cost
  have zero : (2:ℝ)^(6*n)*(0:ℝ)^2 ≤ C n*B^2 := by rw [sq,zero_mul,mul_zero]; positivity
  have total := quad_loss _ _ _ B _ d 0 0 g (by positivity) room cb hb stat ENNReal.toReal_nonneg
    hr zero zero (by simpa only [abs_of_nonneg (Real.sqrt_nonneg _),abs_zero,add_zero,g,d] using adv)
    (hg.le.trans (Problem.gain_le_one ..))
  rw [hg] at total
  exact total

end AdvancedEncryption.ExpLUT.LayerFamily
