import MxxImplPEExpLUT.Core.RingBTVW.Prog.InstanceOrder
import MxxImplPEExpLUT.Core.Utils.Game.Assembly
import MxxImplPEExpLUT.Core.RingBTVW.LayerHybridViews
namespace AdvancedEncryption.RingBTVW.LayerProgram.Hybrids

open SigabaNeo SigabaNeo.Lattices Matrix Fresh Family Cslib Cslib.Probability PE.BranchingProgram
open PE.Generic
open scoped ENNReal

set_option maxRecDepth 10000
set_option maxHeartbeats 1400000

variable {S : ℕ} (hS : 0 < S) (t : ℕ)
local notation "n" => (t+1)
local notation "m" => (parameterIndex S n)
local notation "cfg" => (config m (predicateBound S n))
local notation "ringS" => (ringAt m n)
local notation "cols" => Fin (Conf.d cfg)
local notation "digitsK" => (digits m)
local notation "PubKey" => MPK ringS cols (TrapCol digitsK)
local notation "Cipher" => Ciphertext ringS cols (TrapCol digitsK)
local notation "noise" => (polyOf (N := degree m) (Conf.χc cfg))
local notation "flood" => (Encryption.flood (digit_capacity m) cfg n)
local notation "rest" => (Encryption.rest (digit_capacity m) cfg n)
local notation "trap" => (PMF.map (toB₁ ringS) (inst3Real (k := digitsK) noise))
local instance : Nonempty cols := ⟨⟨0,Nat.two_pow_pos _⟩⟩
local instance : DecidableEq (ringS).ctBits.Index :=
  inferInstanceAs (DecidableEq (Fin 2 × Col digitsK × Fin digitsK × Fin (degree m)))

/-- A statistical step of the experiment. -/
theorem gameV_close (A : Machine 3) {V V' : (Growing.Attribute n) → PMF (PubKey × Cipher)} {ε : ℝ≥0∞}
    (h : ∀ x, CloseTo (V x) (V' x) ε) :
    CloseTo (jointGame hS t A V) (jointGame hS t A V')
      (Fintype.card (Growing.Attribute n) * ε) := by
  classical
  let : Fintype (Growing.univ S hS n).Attr := inferInstanceAs (Fintype (Growing.Attribute n))
  unfold jointGame Machine.runWith
  have := PE.Generic.closeTo_runWith_setup (jointViewSpec (U := Growing.univ S hS n) (linearUseParams n) (implementation S hS n) (publicCodec n (digit_capacity m) cfg).enc (publicKeyAnswer S t) (shiftedView S t) V)
    (A.machine.runOracle A.time (PE.paramsWord (Growing.univ S hS n) (linearUseParams n))) V' (fun _ => ε) h
  rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul] at this
  exact this.map _

/-- A Ring-LWE step of the experiment: an average over one instance. -/
theorem gameV_bind (A : Machine 3) {Inst : Type} (inst : PMF Inst)
    (F : (Growing.Attribute n) → Inst → PMF (PubKey × Cipher)) :
    jointGame hS t A (fun x => inst.bind (F x)) =
      inst.bind fun i => jointGame hS t A fun x => F x i := by
  unfold jointGame Machine.runWith
  exact PE.Generic.runWith_bind_setup (jointViewSpec (U := Growing.univ S hS n) (linearUseParams n) (implementation S hS n) (publicCodec n (digit_capacity m) cfg).enc (publicKeyAnswer S t) (shiftedView S t) fun x => inst.bind (F x))
    inst F _

/-- **The real experiment is close to the final one**, up to `|Attr| = 2^(8n)` times the statistical terms
and the advantages `δ₃`, `δ₅` of the two experiments-as-distinguishers on Ring-LWE instances. -/
theorem chain_real (A : Machine 3) {β : Type} (Dc : _ → PMF β) {ε δ₃ δ₅ : ℝ≥0∞}
    (hflood : ∀ v ∈ (rest).support, ∀ w : JC (ringS) → (cols → Bool),
      CloseTo ((flood).map fun e j => e j + v.2.1 * wMat w j) (flood) ε)
    (h₃ : CloseTo ((inst3Real (k := digitsK) (noise)).bind fun ab =>
        (jointGame hS t A fun x => F3 (S := S) t x ab).bind Dc)
      (inst3Unif.bind fun ab => (jointGame hS t A fun x => F3 (S := S) t x ab).bind Dc) δ₃)
    (h₅ : CloseTo ((nfReal (noise)).bind fun i =>
        (jointGame hS t A fun x => F5 (S := S) t x i).bind Dc)
      (nfUnif.bind fun i => (jointGame hS t A fun x => F5 (S := S) t x i).bind Dc) δ₅) :
    CloseTo ((jointGame hS t A (V0 (S := S) t)).bind Dc)
      ((jointGame hS t A (V6 (S := S) t)).bind Dc)
      (Fintype.card (Growing.Attribute n) * delta1 (ringS) (cols) + Fintype.card (Growing.Attribute n) * ε + δ₃ + δ₅ +
        Fintype.card (Growing.Attribute n) * delta6 (ringS) (cols)) := by
  have g01 := (gameV_close hS t A (V0_close (S := S) t)).bind_left Dc
  have g12 := (gameV_close hS t A (V1_close (S := S) t hflood)).bind_left Dc
  have g56 := (gameV_close hS t A (V5_close (S := S) t)).bind_left Dc
  have e2 : jointGame hS t A (V2 (S := S) t) =
      (inst3Real (k := digitsK) (noise)).bind fun ab => jointGame hS t A fun x => F3 (S := S) t x ab := by
    rw [← gameV_bind hS t]; congr 1; funext x; exact V2_eq (S := S) t x
  have e3 : jointGame hS t A (V3 (S := S) t) =
      inst3Unif.bind fun ab => jointGame hS t A fun x => F3 (S := S) t x ab := by
    rw [← gameV_bind hS t]; congr 1; funext x; exact V3_eq (S := S) t x
  have e3' : jointGame hS t A (V3 (S := S) t) =
      (nfReal (noise)).bind fun i => jointGame hS t A fun x => F5 (S := S) t x i := by
    rw [← gameV_bind hS t]; congr 1; funext x; exact V3_eq' (S := S) t x
  have e5 : jointGame hS t A (V5 (S := S) t) =
      nfUnif.bind fun i => jointGame hS t A fun x => F5 (S := S) t x i := by
    rw [← gameV_bind hS t]; congr 1; funext x; exact V5_eq (S := S) t x
  have h₃' : CloseTo ((jointGame hS t A (V2 (S := S) t)).bind Dc)
      ((jointGame hS t A (V3 (S := S) t)).bind Dc) δ₃ := by
    rw [e2, e3, PMF.bind_bind, PMF.bind_bind]; exact h₃
  have h₅' : CloseTo ((jointGame hS t A (V3 (S := S) t)).bind Dc)
      ((jointGame hS t A (V5 (S := S) t)).bind Dc) δ₅ := by
    rw [e3', e5, PMF.bind_bind, PMF.bind_bind]; exact h₅
  exact (((g01.trans g12).trans h₃').trans h₅').trans g56

/-- **The ideal experiment is close to the final one.** -/
theorem chain_ideal (A : Machine 3) {β : Type} (Dc : _ → PMF β) {δ : ℝ≥0∞}
    (h₃ : CloseTo ((inst3Real (k := digitsK) (noise)).bind fun ab =>
        (jointGame hS t A fun x => FI (S := S) t x ab).bind Dc)
      (inst3Unif.bind fun ab => (jointGame hS t A fun x => FI (S := S) t x ab).bind Dc) δ) :
    CloseTo ((jointGame hS t A (VI0 (S := S) t)).bind Dc)
      ((jointGame hS t A (V6 (S := S) t)).bind Dc)
      (Fintype.card (Growing.Attribute n) * delta1 (ringS) (cols) + δ +
        Fintype.card (Growing.Attribute n) * delta1 (ringS) (cols)) := by
  have g01 := (gameV_close hS t A (VI1_close (S := S) t)).bind_left Dc
  have g23 := (gameV_close hS t A (VI2_close (S := S) t)).bind_left Dc
  have e1 : jointGame hS t A (VI1 (S := S) t) =
      (inst3Real (k := digitsK) (noise)).bind fun ab => jointGame hS t A fun x => FI (S := S) t x ab := by
    rw [← gameV_bind hS t]; congr 1; funext x; exact VI1_eq (S := S) t x
  have e2 : jointGame hS t A (VI2 (S := S) t) =
      inst3Unif.bind fun ab => jointGame hS t A fun x => FI (S := S) t x ab := by
    rw [← gameV_bind hS t]; congr 1; funext x; exact VI2_eq (S := S) t x
  have h₃' : CloseTo ((jointGame hS t A (VI1 (S := S) t)).bind Dc)
      ((jointGame hS t A (VI2 (S := S) t)).bind Dc) δ := by
    rw [e1, e2, PMF.bind_bind, PMF.bind_bind]; exact h₃
  exact (g01.trans h₃').trans g23



noncomputable def experimentGap {α : Type} (real uniform : PMF α) (run : α → PMF Bool) : ℝ :=
  |((real.bind run) true).toReal - ((uniform.bind run) true).toReal|

/-- The actual harness advantage is bounded by statistical loss and the three
real-versus-uniform gaps for the growing-arity instance experiments. -/
theorem gain_le_experiments (A : Machine 3) (D : Machine)
    (ha : PE.Admissible (Growing.univ S hS n) (linearUseParams n) (implementation S hS n) (simulator S hS n) A) :
    let U := Growing.univ S hS n
    let p := linearUseParams n
    let I := implementation S hS n
    let test := guardedOutput (U := U) D
    let run := fun V => (jointGame hS t A V).bind test
    Real.sqrt ((Problem.decision ((PE.real U p I A).map PE.view)
        ((PE.ideal U p I (simulator S hS n) A).map PE.view)).gain D) ≤
      (hybridStat S n).toReal +
      experimentGap (inst3Real noise) inst3Unif (fun i => run (fun x => F3 (S := S) t x i)) +
      experimentGap (nfReal noise) nfUnif (fun i => run (fun x => F5 (S := S) t x i)) +
      experimentGap (inst3Real noise) inst3Unif (fun i => run (fun x => FI (S := S) t x i)) := by
  intro U p I test run
  have cr := chain_real hS t A test (layer_flood hS n (predicateBound S n))
    (PE.Generic.closeTo_bool _ _) (PE.Generic.closeTo_bool _ _)
  have ci := chain_ideal hS t A test (PE.Generic.closeTo_bool _ _)
  have key := cr.trans ci.symm
  let attr := (Fintype.card (Growing.Attribute n) : ℝ≥0∞)
  let d1 := attr * delta1 ringS cols
  let df := attr * ((2 : ℝ≥0∞)^(490*scale m))⁻¹
  let d6 := attr * delta6 ringS cols
  let g3 := experimentGap (inst3Real noise) inst3Unif (fun i => run (fun x => F3 (S := S) t x i))
  let g5 := experimentGap (nfReal noise) nfUnif (fun i => run (fun x => F5 (S := S) t x i))
  let gi := experimentGap (inst3Real noise) inst3Unif (fun i => run (fun x => FI (S := S) t x i))
  change CloseTo (run (V0 (S := S) t)) (run (VI0 (S := S) t))
    ((d1+df+ENNReal.ofReal g3+ENNReal.ofReal g5+d6)+(d1+ENNReal.ofReal gi+d1)) at key
  have re : D.acceptProb ((PE.real U p I A).map PE.view) = ((run (V0 (S := S) t)) true).toReal := by
    rw [guarded_acceptance _ _ ha.1,real_joint_game,show realJoint S t = V0 (S := S) t from funext (real_eq t)]
  have ie : D.acceptProb ((PE.ideal U p I (simulator S hS n) A).map PE.view) = ((run (VI0 (S := S) t)) true).toReal := by
    rw [guarded_acceptance _ _ ha.2,ideal_joint_game,show idealJoint S t = VI0 (S := S) t from funext (ideal_eq t)]
  rw [Problem.gain,Real.sqrt_sq_eq_abs,re,ie]
  have stat : d1+df+d6+d1+d1 = hybridStat S n := rfl
  have finite : d1+df+d6+d1+d1 ≠ ⊤ := by
    rw [stat]
    exact ne_top_of_le_ne_top (by simp) (hybridStat_le hS n)
  simp only [ne_eq,ENNReal.add_eq_top,not_or] at finite
  obtain ⟨⟨⟨⟨a,b⟩,c⟩,_⟩,_⟩ := finite
  let loss := (d1+df+ENNReal.ofReal g3+ENNReal.ofReal g5+d6)+(d1+ENNReal.ofReal gi+d1)
  have fin : loss ≠ ⊤ := by simp [loss,a,b,c]
  have key' : CloseTo (run (V0 (S := S) t)) (run (VI0 (S := S) t)) (ENNReal.ofReal loss.toReal) :=
    (ENNReal.ofReal_toReal fin).symm ▸ key
  have bound := CloseTo.abs_toReal_sub_le ENNReal.toReal_nonneg key' {true}
  rw [PMF.toOuterMeasure_apply_singleton,PMF.toOuterMeasure_apply_singleton] at bound
  dsimp only [loss] at bound
  refine bound.trans (le_of_eq ?_)
  rw [← stat]
  simp only [ENNReal.toReal_add,ne_eq,ENNReal.add_eq_top,a,b,c,ENNReal.ofReal_ne_top,
    not_false_eq_true,or_false,ENNReal.toReal_ofReal (show 0 ≤ g3 from abs_nonneg _),
    ENNReal.toReal_ofReal (show 0 ≤ g5 from abs_nonneg _),ENNReal.toReal_ofReal (show 0 ≤ gi from abs_nonneg _)]
  ring
/-- The two third-hybrid tests share the registered lattice instance. -/
inductive Step where
  | realThree | realFive | idealThree

def Step.hybrid : Step → Hybrid
  | .realThree | .idealThree => .three
  | .realFive => .five

noncomputable def wordTest (A : Machine 3) (D : Machine) : Step → List Bool → PMF Bool :=
  let run := fun V => (jointGame hS t A V).bind (guardedOutput (U := Growing.univ S hS n) D)
  let e3 := AdvancedEncryption.RingBTVW.Prog.enumFin (Col digitsK)
  let e5 := AdvancedEncryption.RingBTVW.Prog.enumFin (Idx5 cols digitsK)
  fun j => match j with
    | .realThree => wordDist e3 (fun v => run fun x => F3 (S := S) t x (split3 v))
    | .realFive => wordDist e5 (fun v => run fun x => F5 (S := S) t x (split5 v))
    | .idealThree => wordDist e3 (fun v => run fun x => FI (S := S) t x (split3 v))

private theorem registered_three (test : Matrix (Fin 1) (Col digitsK) (Rg (degree m) (modulusBits m)) ×
    Matrix (Fin 1) (Col digitsK) (Rg (degree m) (modulusBits m)) → PMF Bool) :
    let par := latticeParameters (S,Hybrid.three) n
    experimentGap (inst3Real noise) inst3Unif test =
      experimentGap (ModuleLWE.realLaw par.toModule) (ModuleLWE.idealLaw par.toModule)
        (wordDist (AdvancedEncryption.RingBTVW.Prog.enumFin (Col digitsK)) (test ∘ split3)) := by
  intro par
  unfold experimentGap
  rw [inst3Real_eq,inst3Unif_eq,PMF.bind_map,PMF.bind_map]
  exact congrArg₂ (fun (a b : PMF Bool) => |(a true).toReal - (b true).toReal|)
    (realLaw_bind_wordDist par (AdvancedEncryption.RingBTVW.Prog.enumFin (Col digitsK)) (test ∘ split3)).symm
    (idealLaw_bind_wordDist par (AdvancedEncryption.RingBTVW.Prog.enumFin (Col digitsK)) (test ∘ split3)).symm

private theorem registered_five (test : Pub cols (Rg (degree m) (modulusBits m)) digitsK ×
    Pub cols (Rg (degree m) (modulusBits m)) digitsK → PMF Bool) :
    let par := latticeParameters (S,Hybrid.five) n
    experimentGap (nfReal noise) nfUnif test =
      experimentGap (ModuleLWE.realLaw par.toModule) (ModuleLWE.idealLaw par.toModule)
        (wordDist (AdvancedEncryption.RingBTVW.Prog.enumFin (Idx5 cols digitsK)) (test ∘ split5)) := by
  intro par
  unfold experimentGap
  rw [nfReal_eq,nfUnif_eq,PMF.bind_map,PMF.bind_map]
  exact congrArg₂ (fun (a b : PMF Bool) => |(a true).toReal - (b true).toReal|)
    (realLaw_bind_wordDist par (AdvancedEncryption.RingBTVW.Prog.enumFin (Idx5 cols digitsK)) (test ∘ split5)).symm
    (idealLaw_bind_wordDist par (AdvancedEncryption.RingBTVW.Prog.enumFin (Idx5 cols digitsK)) (test ∘ split5)).symm

/-- All three distinguishing tests now act on the decision problems' encoded input words. -/
theorem gain_le_word_tests (A : Machine 3) (D : Machine)
    (ha : PE.Admissible (Growing.univ S hS n) (linearUseParams n) (implementation S hS n) (simulator S hS n) A) :
    let U := Growing.univ S hS n
    let p := linearUseParams n
    let I := implementation S hS n
    let gap := fun j : Step =>
      let par := latticeParameters (S,j.hybrid) n
      experimentGap (ModuleLWE.realLaw par.toModule) (ModuleLWE.idealLaw par.toModule) (wordTest hS t A D j)
    Real.sqrt ((Problem.decision ((PE.real U p I A).map PE.view)
        ((PE.ideal U p I (simulator S hS n) A).map PE.view)).gain D) ≤
      (hybridStat S n).toReal + gap .realThree + gap .realFive + gap .idealThree := by
  have h := gain_le_experiments hS t A D ha
  dsimp only at h
  rw [registered_three,registered_five,registered_three] at h
  exact h

end AdvancedEncryption.RingBTVW.LayerProgram.Hybrids
