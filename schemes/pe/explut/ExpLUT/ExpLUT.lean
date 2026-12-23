import ExpLUT.Family.LayerCorrectness
import ExpLUT.Family.LayerAddressSweep
import ExpLUT.Family.LayerRingMultiplyClock
import ExpLUT.Family.LayerDecSize
import ExpLUT.Family.LayerCipherFinal
import ExpLUT.Family.LayerKeyCorrectionLower
import ExpLUT.Family.LayerIdealKey
import ExpLUT.Family.LayerKeyDecoderClock
import ExpLUT.Family.LayerPublicRowClock
import ExpLUT.Family.LayerKeyProgramSize
import ExpLUT.Family.LayerKeyAcceptSize
import ExpLUT.Family.LayerKeyCoinCost
import ExpLUT.Family.LayerKeyParserCost
import ExpLUT.Family.LayerArithmeticLower
import ExpLUT.Family.LayerPredicate
import ExpLUT.Family.LayerRegistry
import ExpLUT.Family.LayerReductionFactor
import ExpLUT.Family.LayerSecurity
import ExpLUT.Family.LayerArithmeticCost
import ExpLUT.Family.LayerRecovery
import ExpLUT.Family.LayerKeySize
import ExpLUT.Family.LayerSetupLower
import ExpLUT.Family.LayerSetupCost

namespace AdvancedEncryption.ExpLUT.LayerFamily

open SigabaNeo

/-- The clock and transition table of the growing-layer Setup machine have tight degree 25. -/
theorem setup_cost_tight (S : ℕ) (hS : 0 < S) :
    TightCost (fun n => (setupMachine S hS n).cost) (.polynomial 25 (by decide)) := by
  apply TightCost.of_polynomial _ ((setup_cost_degree S hS).costLe (by decide)) 1
  exact Filter.Eventually.of_forall fun n => by
    rw [one_mul]
    have h : n^25 ≤ (setupMachine S hS n).cost :=
      (setup_clock_degree_lower S hS n).trans (Nat.le_add_right ..)
    convert (show (n : ℝ)^25 ≤ ((setupMachine S hS n).cost : ℝ) from by exact_mod_cast h) using 1
    norm_num

/-- Every implementation using this Setup incurs its clock in the harness total. -/
theorem total_cost_lower (S : ℕ) (hS : 0 < S) (n : ℕ) (impl : Impl PE.sig)
    (usesSetup : impl.machine .setup = setupMachine S hS n) :
    n^25 ≤ PE.cost (PE.BranchingProgram.linearUseParams n) impl := by
  have lower := setup_clock_degree_lower S hS n
  rw [← usesSetup] at lower
  exact lower.trans (((Nat.le_add_right ..).trans (Nat.le_add_right ..)).trans (Nat.le_add_right ..))

/-- Recovery of either message for every word authorized by the public evaluator. -/
theorem authorized_recovery {S t : ℕ} (hS : 0 < S) (impl : Impl PE.sig)
    (eval : impl.machine .eval = publicEval S hS (t+1)) (C : List Bool) (x : PE.BranchingProgram.Growing.Attribute (t+1))
    (ha : PE.Authorized (U := PE.BranchingProgram.Growing.univ (t+1))
      (PE.BranchingProgram.linearUseParams (t+1)) impl C x) :
    ∃ f, C = predicateWord hS (t+1) f ∧ ∀ b, 1 - ((2 : ENNReal)^(t+1))⁻¹ ≤ recovery hS f x b true := by
  obtain ⟨f, word, accepts⟩ := (authorized_iff hS impl eval C x).mp ha
  exact ⟨f, word, recovery_probability hS f x accepts⟩

/-- Each positive index charges the certified encryption clock once per layer. -/
theorem total_cost_lower_of_encryption (S : ℕ) (hS : 0 < S) (t : ℕ) (impl : Impl PE.sig)
    (usesEnc : impl.machine .enc = encMachine S hS t) :
    (t+1)^27 ≤ PE.cost (PE.BranchingProgram.linearUseParams (t+1)) impl := by
  have ht : arithmeticClock S hS t ≤ (encMachine S hS t).time := by
    rw [encryption_clock_eq]; exact Nat.le_add_right ..
  have lower := (encryption_arithmetic_lower S hS t).trans ht
  rw [← usesEnc] at lower
  rw [show 27 = 26+1 by decide,pow_succ']
  apply (Nat.mul_le_mul_left (t+1) lower).trans
  simp only [PE.cost, PE.BranchingProgram.linearUseParams, Nat.mul_add]
  omega

/-- The clock and finite transition table of the positive-layer public encryptor. -/
theorem encryption_cost_tight (S : ℕ) (hS : 0 < S) :
    TightCost (fun t => (encMachine S hS t).cost) (.polynomial 26 (by decide)) := by
  apply TightCost.of_polynomial _ ((encryption_machine_upper S hS).costLe (by decide)) 1
  exact Filter.Eventually.of_forall fun t => by
    have h := encryption_arithmetic_lower S hS t
    have ht : arithmeticClock S hS t ≤ (encMachine S hS t).time := by
      rw [encryption_clock_eq]; exact Nat.le_add_right ..
    have lb : t^26 ≤ (encMachine S hS t).cost :=
      (Nat.pow_le_pow_left (Nat.le_succ t) 26).trans ((h.trans ht).trans (Nat.le_add_right ..))
    rw [one_mul]
    convert (show (t:ℝ)^26 ≤ ((encMachine S hS t).cost : ℝ) from by exact_mod_cast lb) using 1
    norm_num

/-- With n=t+1 calls, the PE primitive charges time for every call and the table once. -/
theorem encryption_charged_tight (S : ℕ) (hS : 0 < S) :
    TightCost (fun t => (t+1)*(encMachine S hS t).time + (encMachine S hS t).descLen)
      (.polynomial 27 (by decide)) := by
  apply TightCost.of_polynomial _ ((encryption_charged_upper S hS).costLe (by decide)) 1
  exact Filter.Eventually.of_forall fun t => by
    let M := encMachine S hS t
    have ht : arithmeticClock S hS t ≤ M.time := by
      rw [show M.time = _ from encryption_clock_eq S hS t]; exact Nat.le_add_right ..
    have lb : t^27 ≤ (t+1)*M.time+M.descLen := by
      rw [show 27 = 26+1 by decide,pow_succ,Nat.mul_comm]
      exact (Nat.mul_le_mul (Nat.le_succ t)
        ((Nat.pow_le_pow_left (Nat.le_succ t) 26).trans ((encryption_arithmetic_lower S hS t).trans ht))).trans
        (Nat.le_add_right ..)
    rw [one_mul]
    convert (show (t:ℝ)^27 ≤ (((t+1)*M.time+M.descLen:ℕ):ℝ) from by exact_mod_cast lb) using 1
    norm_num

/-- Key generation alone also contributes at least n²⁷ at the required n invocations. -/
theorem keygen_charged_lower (S : ℕ) (hS : 0 < S) (t : ℕ) :
    (t+1)^27 ≤ (t+1)*((implementation S hS (t+1)).machine .keyGen).time := by
  rw [show 27 = 26+1 by decide,pow_succ,Nat.mul_comm]
  exact Nat.mul_le_mul_left _ (key_correction_lower S hS t)

/-- Encryption alone charges this much in the assembled growing-layer implementation. -/
theorem implementation_cost_lower (S : ℕ) (hS : 0 < S) (t : ℕ) :
    (t+1)^27 ≤ PE.cost (PE.BranchingProgram.linearUseParams (t+1)) (implementation S hS (t+1)) :=
  total_cost_lower_of_encryption S hS t _ rfl

/-- The harness charge for Setup, encryption and decryption at a positive layer count. -/
noncomputable def costWithoutKeyGen (S : ℕ) (hS : 0 < S) (t : ℕ) : ℕ :=
  (setupMachine S hS (t+1)).cost +
    ((t+1)*(encMachine S hS t).time+(encMachine S hS t).descLen) +
    ((t+1)*(Address.machine S hS t).time+(Address.machine S hS t).descLen)

attribute [local irreducible] PolyCost setupMachine encMachine Address.machine keyMachine

theorem cost_without_keyGen_upper (S : ℕ) (hS : 0 < S) :
    PolyCost (costWithoutKeyGen S hS) 27 := by
  have pair := (setup_cost_degree S hS).succIndex.add (encryption_charged_upper S hS)
  have total := pair.add (Address.charged_decryption_degree S hS)
  exact total

/-- Exact split for q_k=q=n; every transition table is counted once. -/
theorem implementation_cost_split (S : ℕ) (hS : 0 < S) (t : ℕ) :
    PE.cost (PE.BranchingProgram.linearUseParams (t+1)) (implementation S hS (t+1)) =
      (t+1)*(keyMachine S hS t).time+(keyMachine S hS t).descLen+costWithoutKeyGen S hS t := by
  have split (n sk kg en de sd kd ed dd : ℕ) :
      sk+n*kg+n*(en+de)+(sd+kd+ed+dd) = n*kg+kd+((sk+sd)+(n*en+ed)+(n*de+dd)) := by ring
  exact split _ _ _ _ _ _ _ _ _

/-- The KeyGen table has at most degree 19 even with its encoded state indices. -/
theorem key_description_upper (S : ℕ) (hS : 0 < S) :
    PolyCost (fun t => (keyMachine S hS t).descLen) 19 := by
  let M (t : ℕ) : Machine := { keyMachine S hS t with time := 0 }
  have size := Machine.polyCost_bitLength (M := M) (k := 109)
    (fun _ => by unfold M keyMachine; rfl) (PolyCost.const 0) (key_states_upper S hS)
  simpa only [M,Machine.cost,Machine.descLen,Nat.zero_add,show max 0 (18+1) = 19 by decide] using size

/-- Removing just the repeated KeyGen clock from the harness leaves tight degree 27.
All four transition tables and the full Dec machine are included in the residual. -/
theorem cost_outside_key_clock (S : ℕ) (hS : 0 < S) :
    ∃ C : ℕ, ∀ t, let n := t+1
      let key := n*(keyMachine S hS t).time
      let total := PE.cost (PE.BranchingProgram.linearUseParams n) (implementation S hS n)
      key+n^27 ≤ total ∧ total ≤ key+C*n^27 := by
  have remainder := (key_description_upper S hS).add (cost_without_keyGen_upper S hS)
  unfold PolyCost at remainder
  obtain ⟨C,upper⟩ := remainder
  refine ⟨C,fun t => ?_⟩
  dsimp only
  rw [implementation_cost_split]
  have rem : (keyMachine S hS t).descLen+costWithoutKeyGen S hS t ≤ C*(t+1)^27 := upper t
  have lower := Address.charged_decryption_accumulator_lower S hS t
  have decryption : (t+1)*(Address.machine S hS t).time ≤ costWithoutKeyGen S hS t :=
    (Nat.le_add_right _ _).trans (Nat.le_add_left ..)
  omega

/-- Only the two repeated clocks can raise the total above degree 27. All four
descriptions, Setup and the repeated encryption clock are included in the remainder. -/
theorem cost_outside_key_dec_clocks (S : ℕ) (hS : 0 < S) :
    ∃ C : ℕ, ∀ t, let n := t+1
      let clocks := n*((keyMachine S hS t).time + (Address.machine S hS t).time)
      let total := PE.cost (PE.BranchingProgram.linearUseParams n) (implementation S hS n)
      clocks+n^27 ≤ total ∧ total ≤ clocks+C*n^27 := by
  let M (t : ℕ) : Machine := { Address.machine S hS t with time := 0 }
  have size := Machine.polyCost_bitLength (M := M) (k := 352)
    (fun _ => by unfold M Address.machine; rfl) (PolyCost.const 0) (Address.machine_states_upper S hS)
  have dec : PolyCost (fun t => (Address.machine S hS t).descLen) 12 := by
    simpa only [M,Machine.cost,Machine.descLen,Nat.zero_add,show max 0 (11+1) = 12 by decide] using size
  have full := ((((setup_cost_degree S hS).succIndex.add
    (encryption_charged_upper S hS)).add (key_description_upper S hS)).add dec)
  unfold PolyCost at full
  obtain ⟨C,upper⟩ := full
  refine ⟨C,fun t => ?_⟩
  dsimp only
  rw [implementation_cost_split, costWithoutKeyGen, Nat.mul_add]
  have h := upper t
  change _ + _ + _ + _ ≤ C*(t+1)^27 at h
  have lower := encryption_arithmetic_lower S hS t
  have enc : arithmeticClock S hS t ≤ (encMachine S hS t).time := by
    rw [encryption_clock_eq]; exact Nat.le_add_right ..
  have charged := Nat.mul_le_mul_left (t+1) (lower.trans enc)
  rw [← pow_succ'] at charged
  norm_num1 at charged
  omega

/-- The n KeyGen clocks and the address work in n decryptions carry every charge
above degree 27, including the complete matrix multiplications in Dec. -/
theorem cost_outside_key_and_addresses (S : ℕ) (hS : 0 < S) :
    ∃ C : ℕ, ∀ t, let n := t+1
      let x := n*((keyMachine S hS t).time + Address.addressWork S hS t)
      let total := PE.cost (PE.BranchingProgram.linearUseParams n) (implementation S hS n)
      x+n^27 ≤ total ∧ total ≤ x+C*n^27 := by
  obtain ⟨a,full⟩ := cost_outside_key_dec_clocks S hS
  obtain ⟨b,dec⟩ := Address.decryption_outside_addresses S hS
  refine ⟨b+a,fun t => ?_⟩
  have lo := (full t).1
  have hi := (full t).2
  obtain ⟨dl,du⟩ := dec t
  dsimp only at lo hi dl du ⊢
  have l := Nat.mul_le_mul_left (t+1) ((Nat.le_add_right ..).trans dl)
  have u := Nat.mul_le_mul_left (t+1) du
  simp only [Nat.mul_add] at lo hi u ⊢
  rw [show (t+1)*(b*(t+1)^26) = b*(t+1)^27 by ring] at u
  rw [Nat.add_mul b a]
  omega

/-- Removing matrix evaluation and layer traversal from the n charged calls leaves
at most degree 27, including the transition tables of all four machines. -/
theorem cost_outside_evaluators_upper (S : ℕ) (hS : 0 < S) :
    PolyCost (fun t => PE.cost (PE.BranchingProgram.linearUseParams (t+1))
      (implementation S hS (t+1)) -
      (t+1)*(keyMatrixClock S hS t + Address.traversalClock S hS t)) 27 := by
  obtain ⟨C, bound⟩ := cost_outside_key_dec_clocks S hS
  have calls : PolyCost (fun t : ℕ => t+1) 1 := PolyCost.index.add (PolyCost.const 1)
  have overhead : PolyCost (fun t => C*(t+1)^27) 27 := by
    unfold PolyCost
    exact ⟨C,fun _ => le_rfl⟩
  apply ((calls.mul ((key_clock_outside_matrix S hS).add
    (Address.decryption_remainder_of_finish S hS (Address.finish_clock_refined S hS)))).add overhead).mono
  intro t
  have dec : (Address.machine S hS t).time =
      Address.traversalClock S hS t + Address.decryptionRemainder S hS t :=
    Address.decryption_clock_split S hS t
  have key : (keyMachine S hS t).time ≤ keyMatrixClock S hS t +
      ((keyMachine S hS t).time - keyMatrixClock S hS t) := by omega
  have h := (bound t).2
  rw [dec] at h
  have k := Nat.mul_le_mul_left (t+1) key
  simp only [Nat.mul_add] at h k ⊢
  omega

/-- Repeated KeyGen alone determines the total degree, at every positive layer count. -/
theorem implementation_cost_comparable_to_key (S : ℕ) (hS : 0 < S) :
    ∃ C : ℕ, ∀ t, let n := t+1
      let key := n*(keyMachine S hS t).time
      let total := PE.cost (PE.BranchingProgram.linearUseParams n) (implementation S hS n)
      key ≤ total ∧ total ≤ C*key := by
  obtain ⟨C,bounds⟩ := cost_outside_key_clock S hS
  refine ⟨1+C,fun t => ?_⟩
  have h := bounds t
  dsimp only at h ⊢
  refine ⟨(Nat.le_add_right ..).trans h.1,h.2.trans ?_⟩
  rw [Nat.add_mul 1 C,one_mul]
  exact Nat.add_le_add_left (Nat.mul_le_mul_left C (keygen_charged_lower S hS t)) _

/-- All harness charges except the KeyGen description, including all n validated KeyGen calls. -/
theorem cost_without_key_description_upper (S : ℕ) (hS : 0 < S) :
    PolyCost (fun t => PE.cost (PE.BranchingProgram.linearUseParams (t+1))
      (implementation S hS (t+1)) - (keyMachine S hS t).descLen) 27 := by
  have calls : PolyCost (fun t : ℕ => t+1) 1 := PolyCost.index.add (PolyCost.const 1)
  apply ((calls.mul (key_machine_clock_upper S hS)).add (cost_without_keyGen_upper S hS)).mono
  intro t
  rw [implementation_cost_split]
  omega

/-- The complete honest harness cost, including the four transition tables. -/
theorem implementation_cost_upper (S : ℕ) (hS : 0 < S) :
    PolyCost (fun t => PE.cost (PE.BranchingProgram.linearUseParams (t+1))
      (implementation S hS (t+1))) 27 := by
  apply ((cost_without_key_description_upper S hS).add (key_description_upper S hS)).mono
  intro t
  omega

/-- Two-sided bounds in the primitive's own security parameter, for every positive layer count. -/
theorem implementation_cost_bounds (S : ℕ) (hS : 0 < S) :
    ∃ C : ℕ, ∀ n : ℕ, 0 < n →
      let total := PE.cost (PE.BranchingProgram.linearUseParams n) (implementation S hS n)
      n^27 ≤ total ∧ total ≤ C*n^27 := by
  have h := implementation_cost_upper S hS
  unfold PolyCost at h
  obtain ⟨C,upper⟩ := h
  refine ⟨C,fun n hn => ?_⟩
  cases n with
  | zero => omega
  | succ t => exact ⟨implementation_cost_lower S hS t,upper t⟩

open PE.BranchingProgram

/-- The four submitted machines have matching total upper and lower degree at every positive size. -/
theorem implementation_cost_tight (S : ℕ) (hS : 0 < S) :
    TightCost (fun n => PE.cost (linearUseParams n) (implementation S hS n))
      (.polynomial 27 (by decide)) := by
  obtain ⟨C,bounds⟩ := implementation_cost_bounds S hS
  apply TightCost.of_polynomial _ (CostLe.of_polynomial _ _ (C : ℝ) ?_) 1
  · filter_upwards [Filter.eventually_gt_atTop (0 : ℕ)] with n hn
    rw [one_mul]
    have h := (bounds n hn).1
    convert (show (n:ℝ)^27 ≤ (PE.cost (linearUseParams n) (implementation S hS n) : ℝ) by exact_mod_cast h) using 1; norm_num
  · filter_upwards [Filter.eventually_gt_atTop (0 : ℕ)] with n hn
    have h := (bounds n hn).2
    convert (show (PE.cost (linearUseParams n) (implementation S hS n) : ℝ) ≤ (C : ℝ)*(n:ℝ)^27 by exact_mod_cast h) using 1; norm_num

/-- Time charged to KeyGen, indexed by the primitive's parameter. -/
noncomputable def repeatedKeyClock (S : ℕ) (hS : 0 < S) (n : ℕ) : ℕ :=
  let I := implementation S hS n
  n*(I.machine .keyGen).time

/-- A constant factor in the measured clocks is absorbed by the coefficient slack. -/
private theorem absorb_factor (g : Growth) (s δ : ℝ) (hδ : 0 < δ) (C : ℕ) :
    ∀ᶠ n : ℕ in Filter.atTop, C * g.bound s n ≤ g.bound (s+δ) n := by
  have grow := ((tendsto_rpow_atTop_of_base_gt_one 2 (by norm_num : (1:ℝ) < 2)).comp
    (g.scale_top.const_mul_atTop hδ)).eventually_ge_atTop (C : ℝ)
  filter_upwards [grow] with n hn
  change (C : ℝ) ≤ (2:ℝ)^(δ*g.scale n) at hn
  unfold Growth.bound
  rw [show ((g.c:ℝ)+(s+δ))*g.scale n = δ*g.scale n+((g.c:ℝ)+s)*g.scale n by ring,
    Real.rpow_add (by norm_num : (0:ℝ)<2)]
  exact mul_le_mul_of_nonneg_right hn (by positivity)

/-- A tight certificate for the repeated KeyGen clock is equivalent to the cost clause of the harness. -/
theorem tight_iff_repeated_key_clock (S : ℕ) (hS : 0 < S) (g : Growth) :
    TightCost (fun n => PE.cost (linearUseParams n) (implementation S hS n)) g ↔
    TightCost (repeatedKeyClock S hS) g := by
  obtain ⟨C,comp⟩ := implementation_cost_comparable_to_key S hS
  have bounds : ∀ᶠ n : ℕ in Filter.atTop,
      let f := PE.cost (linearUseParams n) (implementation S hS n)
      let k := repeatedKeyClock S hS n
      (k : ℝ) ≤ f ∧ (f : ℝ) ≤ C*(k : ℝ) := by
    filter_upwards [Filter.eventually_gt_atTop (0 : ℕ)] with n hn
    cases n with
    | zero => omega
    | succ t =>
      obtain ⟨lo,hi⟩ := comp t
      exact ⟨by exact_mod_cast lo,by exact_mod_cast hi⟩
  constructor
  · intro total
    refine ⟨fun ε pos => ?_,fun ε pos => ?_⟩
    · filter_upwards [bounds,total.upper ε pos] with n b h using b.1.trans h
    · filter_upwards [bounds,total.lower _ (half_pos pos),
        absorb_factor g (-ε) (ε/2) (half_pos pos) (C+1)] with n b lo slack
      rw [show -ε+ε/2 = -(ε/2) by ring] at slack
      have h := slack.trans (lo.trans b.2)
      push_cast at h
      by_contra! bad
      have nonneg : 0 ≤ g.bound (-ε) n := Real.rpow_nonneg (by norm_num) _
      nlinarith [mul_nonneg (Nat.cast_nonneg C) (sub_nonneg.mpr bad.le)]
  · intro clocks
    refine ⟨fun ε pos => ?_,fun ε pos => ?_⟩
    · filter_upwards [bounds,clocks.upper _ (half_pos pos),
        absorb_factor g (ε/2) (ε/2) (half_pos pos) C] with n b hi slack
      rw [show ε/2+ε/2 = ε by ring] at slack
      exact b.2.trans ((mul_le_mul_of_nonneg_left hi (Nat.cast_nonneg C)).trans slack)
    · filter_upwards [bounds,clocks.lower ε pos] with n b h using h.trans b.1

/-! ### Execution costs -/

/-- The claimed cost of each algorithm: Setup `n^25`, the other three `n^26`. -/
def claimedCost : PredicateEncryption.Alg → CostRate
  | .setup => ((Growth.polynomial 25 (by decide) : Growth) : CostRate)
  | .enc => ((Growth.polynomial 26 (by decide) : Growth) : CostRate)
  | .keyGen => ((Growth.polynomial 26 (by decide) : Growth) : CostRate)
  | .dec => ((Growth.polynomial 26 (by decide) : Growth) : CostRate)

/-- Each machine has the claimed tight cost. -/
theorem cost_tight (S : ℕ) (hS : 0 < S) (a : PredicateEncryption.Alg) :
    CostRate.Matches (fun n => ((PE.toImpl (implementation S hS n)).machine a).cost)
      (claimedCost a) := by
  cases a with
  | setup => exact setup_cost_tight S hS
  | enc =>
    refine Growing.tight_of_shifted_bounds (f := fun t => (encMachine S hS t).cost) (d := 26)
      (by decide) (fun _ => rfl) (encryption_machine_upper S hS) fun t => ?_
    have ht : arithmeticClock S hS t ≤ (encMachine S hS t).time := by
      rw [encryption_clock_eq]; exact Nat.le_add_right ..
    exact ((encryption_arithmetic_lower S hS t).trans ht).trans (Nat.le_add_right ..)
  | keyGen =>
    refine Growing.tight_of_shifted_bounds (f := fun t => (keyMachine S hS t).cost) (d := 26)
      (by decide) (fun _ => rfl) (((key_machine_clock_upper S hS).add
        (key_description_upper S hS)).mono fun _ => le_rfl) fun t => ?_
    exact (key_correction_lower S hS t).trans (Nat.le_add_right ..)
  | dec =>
    refine Growing.tight_of_shifted_bounds (f := fun t => (Address.machine S hS t).cost) (d := 26)
      (by decide) (fun _ => rfl) (Machine.polyCost_bitLength (M := fun t => Address.machine S hS t) (k := 352)
        (fun _ => by unfold Address.machine; rfl) (Address.decryption_clock_degree S hS) (Address.machine_states_upper S hS))
      fun t => ?_
    exact (Address.decryption_accumulator_lower S hS t).trans (Nat.le_add_right ..)

/-- Every algorithm of `ExpLUT` uses an unbounded word loader (`toMachineT`), so its
worst-case executed cost equals its total `cost` on all positive indices. -/
theorem cost_full (S : ℕ) (hS : 0 < S) (a : PredicateEncryption.Alg) :
    ∀ᶠ n in Filter.atTop,
      ((PE.toImpl (implementation S hS n)).machine a).executionCost (Oracle.none.queryCost n) =
        ((PE.toImpl (implementation S hS n)).machine a).cost := by
  filter_upwards [Filter.eventually_gt_atTop 0] with n hn
  obtain ⟨t, rfl⟩ := Nat.exists_eq_succ_of_ne_zero hn.ne'
  cases a with
  | setup =>
    change (setupMachine S hS (t + 1)).executionCost _ = (setupMachine S hS (t + 1)).cost
    unfold setupMachine
    exact (SigabaNeo.Tape.XProg.full_toMachineT _ _ _ _).cost _
  | enc =>
    change (encMachine S hS t).executionCost _ = (encMachine S hS t).cost
    unfold encMachine AdvancedEncryption.ExpLUT.Prog.EncW.Layer.encryptionMachine
    exact (SigabaNeo.Tape.XProg.full_toMachineT _ _ _ _).cost _
  | keyGen =>
    change (keyMachine S hS t).executionCost _ = (keyMachine S hS t).cost
    unfold keyMachine
    exact (TableFormat.checked_fullClock hS t _ _).cost _
  | dec =>
    change (Address.machine S hS t).executionCost _ = (Address.machine S hS t).cost
    have hfull : SigabaNeo.Tape.Trace.FullClock (Address.machine S hS t) := by
      unfold Address.machine SigabaNeo.Tape.Prog.toMachineT SigabaNeo.Tape.Prog.toPTM
      exact SigabaNeo.Tape.Trace.full_of_loader 351 _ _ _
    exact hfull.cost _

theorem exec_cost_tight (S : ℕ) (hS : 0 < S) (a : PredicateEncryption.Alg) :
    CostRate.Matches
      (fun n => ((PE.toImpl (implementation S hS n)).machine a).executionCost
        (Oracle.none.queryCost n))
      (claimedCost a) :=
  Growing.matches_congr ((cost_full S hS a).mono fun _ h => h.symm) (cost_tight S hS a)

/-! ### Attribute hiding -/

/-- `eval` authorizes the canonical word of a program for exactly the attributes on which it
outputs `false`. -/
theorem table_authorized (S : ℕ) (hS : 0 < S) (n : ℕ) (F : Growing.Program S n)
    (x : Growing.Attribute n) :
    PE.Authorized (U := Growing.univ n) (linearUseParams n) (implementation S hS n)
      (Growing.tableWord hS n F) x ↔ Growing.output hS n F x = false := by
  have eval : (implementation S hS n).machine .eval = publicEval S hS n := by
    unfold implementation; rfl
  rw [← predicateWord_eq, authorized_iff hS _ eval]
  constructor
  · rintro ⟨G, e, h⟩
    exact predicateWord_injective hS n e ▸ h
  · exact fun h => ⟨F, rfl, h⟩

/-- The programs fit the implementation at every positive size: any other word gets the empty
key and is authorized for nothing. -/
theorem fits (S : ℕ) (hS : 0 < S) :
    ∀ᶠ n in Filter.atTop, PE.Hiding.Fits (Growing.univ n) (linearUseParams n)
      (implementation S hS n) (Growing.BranchingPrograms S hS n) := by
  filter_upwards [Filter.eventually_gt_atTop 0] with n hn
  obtain ⟨t, rfl⟩ := Nat.exists_eq_succ_of_ne_zero hn.ne'
  refine Growing.fits_of_table _ (table_authorized S hS (t+1)) fun w hw => ⟨fun msk => ?_, fun x h => ?_⟩
  · exact Operations.keyGen_invalid hS msk w fun ⟨F, e⟩ => hw ⟨F, (predicateWord_eq hS _ F).symm.trans e⟩
  · have eval : (implementation S hS (t+1)).machine .eval = publicEval S hS (t+1) := by
      unfold implementation; rfl
    obtain ⟨F, rfl, -⟩ := (authorized_iff hS _ eval w x).mp h
    exact hw ⟨F, (predicateWord_eq hS _ F).symm⟩

/-- The indexed experiment with this family's sole premise. -/
abbrev HidingGoal (S : ℕ) (hS : 0 < S) : Prop :=
  (premise S).Holds →
    PE.IndexedAttributeHiding Growing.univ linearUseParams Growth.linearExponent
      (implementation S hS)

/-- Attribute hiding follows from a physical circular Ring-LWE test with the stated cost. -/
theorem hiding_of_instance_tests (S : ℕ) (hS : 0 < S)
    {C : ℕ → ℕ} {u : Growth} (hc : CostLe C u) (hu : u < Growth.linearExponent)
    (tests : InstanceTests S hS C) :
    HidingGoal S hS :=
  fun hp => indexed_hiding_of_reduction S hS hp hc hu tests.reduction

/-- The explicit compiled test leaves just its asymptotic overhead to certify. -/
theorem hiding_of_test_factor (S : ℕ) (hS : 0 < S) {u : Growth}
    (bound : CostLe (fun n => ReductionSetup.testFactor S (n-1) hS) u)
    (below : u < Growth.linearExponent) :
    HidingGoal S hS :=
  hiding_of_instance_tests S hS bound below (ReductionSetup.instance_tests S hS)

/-- Bounds for the compiled transition tables and the per-query clock suffice for
the security reduction at every positive state count. -/
theorem hiding_of_handler_bounds (S : ℕ) (hS : 0 < S) {a b : ℕ}
    (states : ∀ o, PolyCost (fun t => (ReductionSetup.handlers S t hS o).states) a)
    (clock : PolyCost (fun t => ReductionSetup.queryBudget S t hS) b) :
    HidingGoal S hS := by
  obtain ⟨d,poly⟩ := ReductionSetup.factor_poly S hS states clock
  have shifted : PolyCost (fun n => ReductionSetup.testFactor S (n-1) hS) (d+1) := by
    have larger := poly.weaken (Nat.le_succ d)
    unfold PolyCost at larger ⊢
    obtain ⟨C,h⟩ := larger
    exact ⟨C,fun n => (h (n-1)).trans (Nat.mul_le_mul_left _ (Nat.pow_le_pow_left (by omega) _))⟩
  apply hiding_of_test_factor S hS (shifted.costLe (Nat.zero_lt_succ d))
  exact Prod.Lex.left _ _ (by decide : (0:ℚ) < 1)

/-- The per-query clock is the remaining resource obligation of the adaptive reduction. -/
theorem hiding_of_query_clock (S : ℕ) (hS : 0 < S) {b : ℕ}
    (clock : PolyCost (fun t => ReductionSetup.queryBudget S t hS) b) :
    HidingGoal S hS := by
  obtain ⟨_,states⟩ := ReductionSetup.handler_states S hS
  exact hiding_of_handler_bounds S hS states clock

/-- Every other component of the registry test has a certified polynomial clock. -/
theorem hiding_of_key_clock (S : ℕ) (hS : 0 < S) {b : ℕ}
    (clock : PolyCost (fun t => (ReductionSetup.KeyOracle.handler hS t).timeBoundT
      (ReductionSetup.keyInput S t hS)) b) :
    HidingGoal S hS := by
  obtain ⟨_,budget⟩ := ReductionSetup.queryBudget_of_key S hS clock
    (clock.mono fun t => ReductionSetup.KeyOracle.answer_le_clock hS t _)
  exact hiding_of_query_clock S hS budget

/-- The compiled simulator satisfies the indexed attribute-hiding experiment. -/
theorem indexed_hiding (S : ℕ) (hS : 0 < S) :
    HidingGoal S hS := by
  obtain ⟨_,clock⟩ := ReductionSetup.key_clock S hS
  exact hiding_of_key_clock S hS clock

end AdvancedEncryption.ExpLUT.LayerFamily
