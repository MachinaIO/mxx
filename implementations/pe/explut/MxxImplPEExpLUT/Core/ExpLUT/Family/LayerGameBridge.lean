import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerIdealKey
import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerSimulation
import MxxImplPEExpLUT.Core.ExpLUT.AH.Games
import MxxImplPEExpLUT.Core.ExpLUT.AH.Chain1
import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerHashLoss
import MxxImplPEExpLUT.Core.Utils.Game.JointViews

namespace AdvancedEncryption.ExpLUT.LayerFamily

open SigabaNeo Prog PE.BranchingProgram PE.Generic

variable {S : ℕ} (hS : 0 < S) (t : ℕ)
private abbrev D := dimensions (address S) (t+1)
private abbrev PK := MPK (setting (D (S := S) t)) (Wb (D (S := S) t)) (Jh (D (S := S) t)) (Fin (t+1))
private instance : Nonempty (Wb (D (S := S) t)) :=
  ⟨⟨0, by change 0 < 3*_ + 408*unitSize (address S) (t+1); unfold unitSize; positivity⟩⟩
private abbrev CT := Ciphertext (setting (D (S := S) t)) (Wb (D (S := S) t)) (Jh (D (S := S) t)) (Fin (t+1))

/-- The observation retains the adversary's output, its attribute and message, and the bad flag. -/
noncomputable def jointGame (A : Machine 3) (encode : Bool → CT (S := S) t → List Bool)
    (V : Growing.Attribute (t+1) → PMF (PK (S := S) t × CT (S := S) t)) :=
  let U := Growing.univ S hS (t+1)
  let p := linearUseParams (t+1)
  let d := D (S := S) t
  (A.runWith (oracle (jointViewSpec (U := U) p (implementation S hS (t+1))
    (mpkEncAt d (t+1)).enc (publicKeyAnswer hS t) encode V)) (PE.paramsWord U p) {}).map obs

noncomputable def shiftedView (S t : ℕ) (μ : Bool) (ct : CT (S := S) t) :=
  let d := D (S := S) t
  (ctEncAt d (t+1)).enc (shiftCT (half d) (msgR d μ) ct)

noncomputable def realJoint (S t : ℕ) (x : Growing.Attribute (t+1)) :=
  let d := D (S := S) t
  ((setupLawAt d (t+1) (χbin d)).map Prod.fst).bind fun pk =>
    (encCoinsLaw (setting d) (Wb d) (Jh d) (Fin (t+1)) (cbdR d 16) (cbdR d 16)
      (floodR d (floodBits (address S) (t+1)))).map fun r =>
      (pk,encrypt (helperMap d) S (half d) pk (fun i => (x i).val) 0 r)

noncomputable def idealJoint (S t : ℕ) (_ : Growing.Attribute (t+1)) :=
  let d := D (S := S) t
  ((setupLawAt d (t+1) (χbin d)).map Prod.fst).bind fun pk =>
    (simulatorCiphertext d (t+1)).map (pk, ·)

attribute [local irreducible] implementation dimensions setupLawAt simulatorCiphertext
set_option maxRecDepth 8192
set_option maxHeartbeats 1200000
set_option backward.isDefEq.respectTransparency false

theorem real_joint_game (A : Machine 3) :
    (PE.real (Growing.univ S hS (t+1)) (linearUseParams (t+1)) (implementation S hS (t+1)) A).map
      (fun r => (r.1,r.2.attr,r.2.msg,r.2.bad)) = jointGame hS t A (shiftedView S t) (realJoint S t) := by
  unfold PE.real
  rw [game_public_keys hS]
  apply public_to_joint
  intro pk x μ
  refine (Operations.enc hS pk x μ).trans ?_
  rw [encLaw,PMF.map_comp]
  apply congrArg (fun f => PMF.map f _)
  funext r
  exact congrArg (ctEncAt (D (S := S) t) (t+1)).enc (encrypt_shift (helperMap (D (S := S) t)) S _ pk _ _ r)

/-- The fair-coin simulator's challenge is independent of the message. -/
theorem ideal_joint_game (A : Machine 3) :
    (PE.ideal (Growing.univ S hS (t+1)) (linearUseParams (t+1)) (implementation S hS (t+1))
      (simulator S hS (t+1)) A).map (fun r => (r.1,r.2.attr,r.2.msg,r.2.bad)) =
      jointGame hS t A (fun _ => (ctEncAt (D (S := S) t) (t+1)).enc) (idealJoint S t) := by
  unfold PE.ideal
  rw [game_public_keys hS]
  apply public_to_joint (base := fun _ _ ct => ct)
  intro pk _ _
  exact simulate_law S hS (t+1) pk

/-- Statistical distance paid at the real endpoint when replacing the finite-bit Setup sampler. -/
theorem real_joint_close (x : Growing.Attribute (t+1)) :
    let d := D (S := S) t
    Cslib.Probability.CloseTo (realJoint S t x) (hyb0 (Wb := Wb d) (helperMap d) S
      (half d) (cbdR d 16) (cbdR d 16) (floodR d (floodBits (address S) (t+1))) (fun i => (x i).val))
      (setupSamplingLoss d (t+1)) := by
  intro d
  unfold realJoint hyb0 encLaw
  rw [PMF.bind_map,χbin_eq_bitLaw]
  simp only [PMF.map_comp,Function.comp_def]
  exact (setup_law_close d (t+1) bitLaw).symm.bind_left _

/-- At the ideal endpoint the public key and the simulated ciphertext each pay their sampling loss. -/
theorem ideal_joint_close (x : Growing.Attribute (t+1)) :
    let d := D (S := S) t
    Cslib.Probability.CloseTo (idealJoint S t x)
      (idealView (S := setting d) (Wb := Wb d) (J := Jh d) (Pos := Fin (t+1)))
      (setupSamplingLoss d (t+1) + ciphertextSamplingLoss d (t+1)) := by
  intro d
  unfold idealJoint idealView
  rw [PMF.bind_map,χbin_eq_bitLaw]
  exact (setup_law_close d (t+1) bitLaw).symm.bind fun v _ => (simulator_close d (t+1)).symm.map _

open Cslib Cslib.Probability
open scoped ENNReal

private theorem joint_close (A : Machine 3) (encode : Bool → CT (S := S) t → List Bool)
    {V V' : Growing.Attribute (t+1) → PMF (PK (S := S) t × CT (S := S) t)}
    {ε : ℝ≥0∞} (dist : ∀ x, CloseTo (V x) (V' x) ε) :
    CloseTo (jointGame hS t A encode V) (jointGame hS t A encode V') ε := by
  let U := Growing.univ S hS (t+1)
  let p := linearUseParams (t+1)
  let sp := jointViewSpec (U := U) p (implementation S hS (t+1))
    (mpkEncAt (D (S := S) t) (t+1)).enc (publicKeyAnswer hS t) encode V
  exact (closeTo_runWith_setup_one sp V' dist (A.machine.runOracle A.time (PE.paramsWord U p)) {}).map obs

private noncomputable abbrev uniformView : PMF (PK (S := S) t × CT (S := S) t) := idealView (S := setting (D (S := S) t)) (Wb := Wb (D (S := S) t))
  (J := Jh (D (S := S) t)) (Pos := Fin (t+1))

/-- Under exact uniform sampling, adding the message shift gives the same observable game. -/
theorem uniform_game_shift (A : Machine 3) :
    jointGame hS t A (fun _ => (ctEncAt (D (S := S) t) (t+1)).enc) (fun _ => uniformView t) =
      jointGame hS t A (shiftedView S t) (fun _ => uniformView t) := by
  let d := D (S := S) t
  let U := Growing.univ S hS (t+1)
  let p := linearUseParams (t+1)
  let I := implementation S hS (t+1)
  let keys := (setupLaw (setting d) (Wb d) (Jh d) (Fin (t+1)) bitLaw).map Prod.fst
  let uniform := ctU (setting d) (Wb d) (Jh d) (Fin (t+1))
  let plain := (ctEncAt d (t+1)).enc
  let joint (_ : U.Attr) := keys.bind fun pk => uniform.map (pk, ·)
  have eq : joint = fun _ => uniformView (S := S) t := by
    funext x
    unfold joint keys uniformView idealView
    rw [PMF.bind_map]
    rfl
  let challenge := fun (_ : PK (S := S) t) (_ : U.Attr) (_ : U.Msg) => uniform.map plain
  have move (encode : Bool → CT (S := S) t → List Bool)
      (law : ∀ μ, uniform.map plain = uniform.map (encode μ)) :=
    public_to_joint (U := U) p I (mpkEncAt d (t+1)).enc (publicKeyAnswer hS t)
      encode keys uniform (fun _ _ ct => ct) challenge (fun _ _ μ => law μ) A
  refine (congrArg (jointGame hS t A (fun _ => plain)) eq.symm).trans (Eq.trans ?_
    (congrArg (jointGame hS t A (shiftedView S t)) eq))
  refine (move (fun _ => plain) (fun _ => rfl)).symm.trans (move _ ?_)
  intro μ
  exact (congrArg (PMF.map plain) (ctU_shift (S := setting d) (Wb := Wb d)
    (J := Jh d) (Pos := Fin (t+1)) (half d) (msgR d μ))).symm.trans (PMF.map_comp ..)

/-- Run the growing-layer reduction experiment on one algebraic circular Ring-LWE instance. -/
noncomputable def reductionGame (A : Machine 3)
    (inst : CircInst (setting (D (S := S) t)) (Wb (D (S := S) t)) (Jh (D (S := S) t))) :=
  let d := D (S := S) t
  jointGame hS t A (shiftedView S t) fun x =>
    red (helperMap d) S (floodR d (floodBits (address S) (t+1))) (fun i => (x i).val) inst

/-- At any positive layer count, a simulated trapdoor gives the exact ideal key law
for every predicate which rejects the programmed attribute. -/
theorem reduction_key_law (F : Growing.Program S (t+1)) (x : Growing.Attribute (t+1))
    (reject : Growing.output hS (t+1) F x = true)
    (P : PubData (setting (D (S := S) t)) (Wb (D (S := S) t)) (Jh (D (S := S) t)))
    (zr : PrI (setting (D (S := S) t)) (Fin (t+1)) → Wb (D (S := S) t) → Bool)
    (core : Core (setting (D (S := S) t)) (Wb (D (S := S) t)) (Jh (D (S := S) t)))
    (fl : FloodV (setting (D (S := S) t)) (Fin (t+1))) :
    let d := D (S := S) t
    let box := keyBox (address S) (t+1)
    let f := GrowingBP.program hS F
    let attr := fun i => (x i).val
    redKeyLaw box.Big box.Small box.hBig gadDec (helperMap d) S P attr zr core fl f =
      idealKeyLaw box.Big box.Small box.hBig gadDec (helperMap d)
        (view2 (helperMap d) S P attr zr core fl).1 f := by
  intro d box f attr
  have one : (coefficientNorm d).nrm 1 ≤ 1 := RingBTVW.cnorm_one_le
  have fac : 2 ≤ (setting d).gfac := by
    change 2 ≤ 2*d.K*d.N
    have := d.hK
    have := d.N_pos
    nlinarith
  have h8 : Lemma8 (setting d) := lemma8_canon (expRing d) rfl d.h2
    (SigabaNeo.Lattices.binaryDigits _ _ _ d.q_le) (binaryDigits_g d.q_le)
  have wf : f.WF (setting d).E.W := by
    unfold d D dimensions
    exact GrowingBP.wellFormed_dyadic hS F
  apply redKeyLaw_eq_ideal _ _ _ _ _ _ gadZ_gadDec h8 f
    wf rfl P attr (fun i => (x i).isLt)
    ((GrowingBP.eval hS F x).trans (by rw [reject]; rfl)) zr core fl
  let v := view2 (helperMap d) S P attr zr core fl
  let B := (stepBound (setting d) 1 1 1)^[f.T] 1
  have matrix := matBnd_simKey (helperMap d) one (by omega) v.1 f v.2 attr
    (progBnd_progOf (coefficientNorm d) one zr)
  intro a ha y
  apply cover (address S) (t+1) a ha
  intro p
  have row := rowBnd_simTrap (helperMap d) one (by omega) v.1 f matrix (gadDec y) p
  apply row.trans
  apply le_trans _ (sim_shift_le (address S) (t+1) f.T le_rfl)
  have it := vBound_iterate_le (S := setting d) fac (max B 1) (setting d).b
  have inner : (vBound (setting d))^[(setting d).b] (max B 1) ≤
      (setting d).gfac^(setting d).b*(B+2) :=
    (Nat.le_add_right ..).trans (it.trans (Nat.mul_le_mul_left _ (by omega)))
  simpa only [Nat.mul_assoc] using Nat.mul_le_mul_left (setting d).E.W
    (Nat.mul_le_mul_left (setting d).τ (Nat.mul_le_mul_left (setting d).E.n inner))

/-- Serializing a simulated answer gives the public oracle response for the submitted
predicate word, including the public-key prefix and the abort encoding. -/
theorem reduction_key_answer (F : Growing.Program S (t+1)) (x : Growing.Attribute (t+1))
    (reject : Growing.output hS (t+1) F x = true)
    (P : PubData (setting (D (S := S) t)) (Wb (D (S := S) t)) (Jh (D (S := S) t)))
    (zr : PrI (setting (D (S := S) t)) (Fin (t+1)) → Wb (D (S := S) t) → Bool)
    (core : Core (setting (D (S := S) t)) (Wb (D (S := S) t)) (Jh (D (S := S) t)))
    (fl : FloodV (setting (D (S := S) t)) (Fin (t+1))) :
    let d := D (S := S) t
    let box := keyBox (address S) (t+1)
    let attr := fun i => (x i).val
    let pk := (view2 (helperMap d) S P attr zr core fl).1
    (redKeyLaw box.Big box.Small box.hBig gadDec (helperMap d) S P attr zr core fl
      (GrowingBP.program hS F)).map (fun o =>
        (mpkEncAt d (t+1)).enc pk ++ (keyEnc d).enc (keyOfOutput o)) =
      publicKeyAnswer hS t pk (predicateWord hS (t+1) F) := by
  intro d box attr pk
  rw [reduction_key_law hS t F x reject P zr core fl]
  unfold publicKeyAnswer
  dsimp only
  have valid : ∃ G, predicateWord hS (t+1) G = predicateWord hS (t+1) F := ⟨F,rfl⟩
  rw [dite_eq_left valid, (predicateWord_injective hS (t+1)) valid.choose_spec]

/-- Finite-bit reduction sampling keeps the selected attribute and instance fixed. -/
noncomputable def sampledReductionGame (A : Machine 3) (inst : CInst (D (S := S) t)) :=
  let d := D (S := S) t
  jointGame hS t A (shiftedView S t) fun x =>
    (iidLaw (unifW d) (BCol (Wb d) d.K)).bind fun B2 =>
    (iidFam (unifW d) (Jh d) (Col d.K)).bind fun H2 =>
    (unifW d).bind fun d2 =>
    (floodLaw (setting d) (Fin (t+1)) (floodR d (floodBits (address S) (t+1)))).bind fun fl =>
    (zrLaw (setting d) (Wb d) (Fin (t+1))).map fun zr =>
      view2 (helperMap d) S (redPub inst B2 H2 d2) (fun i => (x i).val) zr (redCore inst B2 H2 d2) fl

/-- Random programming retained by the reduction for subsequent adaptive key queries. -/
structure SecretData (Attr Pub Coins CoreData Flood : Type) where
  attributeValue : Attr
  publicData : Pub
  programming : Coins
  core : CoreData
  flood : Flood

abbrev ReductionSecret (S t : ℕ) := SecretData (Growing.Attribute (t+1))
  (PubData (setting (D (S := S) t)) (Wb (D (S := S) t)) (Jh (D (S := S) t)))
  (PrI (setting (D (S := S) t)) (Fin (t+1)) → Wb (D (S := S) t) → Bool)
  (Core (setting (D (S := S) t)) (Wb (D (S := S) t)) (Jh (D (S := S) t)))
  (FloodV (setting (D (S := S) t)) (Fin (t+1)))

noncomputable def sampledSecret (inst : CInst (D (S := S) t)) (x : Growing.Attribute (t+1)) :
    PMF (ReductionSecret S t) :=
  let d := D (S := S) t
  (iidLaw (unifW d) (BCol (Wb d) d.K)).bind fun B2 =>
    (iidFam (unifW d) (Jh d) (Col d.K)).bind fun H2 =>
    (unifW d).bind fun d2 =>
    (floodLaw (setting d) (Fin (t+1)) (floodR d (floodBits (address S) (t+1)))).bind fun fl =>
    (zrLaw (setting d) (Wb d) (Fin (t+1))).map fun zr =>
      ⟨x, redPub inst B2 H2 d2, zr, redCore inst B2 H2 d2, fl⟩

private noncomputable def secretView (σ : ReductionSecret S t) : PK (S := S) t × CT (S := S) t :=
  view2 (helperMap (D (S := S) t)) S σ.publicData (fun i => (σ.attributeValue i).val)
    σ.programming σ.core σ.flood

open Classical in
private noncomputable def simulatedKeyAnswer (σ : ReductionSecret S t) (word : List Bool) : PMF (List Bool) :=
  let d := D (S := S) t
  let box := keyBox (address S) (t+1)
  if valid : ∃ F, predicateWord hS (t+1) F = word then
    (redKeyLaw box.Big box.Small box.hBig gadDec (helperMap d) S σ.publicData
      (fun i => (σ.attributeValue i).val) σ.programming σ.core σ.flood
      (GrowingBP.program hS valid.choose)).map (fun o =>
        (mpkEncAt d (t+1)).enc (secretView t σ).1 ++ (keyEnc d).enc (keyOfOutput o))
  else PMF.pure []

private noncomputable def projectedSpec (inst : CInst (D (S := S) t)) :=
  let d := D (S := S) t
  (jointViewSpec (U := Growing.univ S hS (t+1)) (linearUseParams (t+1)) (implementation S hS (t+1))
    (mpkEncAt d (t+1)).enc (publicKeyAnswer hS t) (shiftedView S t)
    (fun x => (sampledSecret t inst x).map (secretView t))).comap (secretView t) (sampledSecret t inst)

noncomputable def trapdoorSpec (inst : CInst (D (S := S) t)) :=
  { projectedSpec hS t inst with key := simulatedKeyAnswer hS t }

/-- All simulated key queries use the programming of the selected circular instance. -/
noncomputable def trapdoorGame (A : Machine 3) (inst : CInst (D (S := S) t)) :=
  let sp := trapdoorSpec hS t inst
  (A.runWith (oracle sp) (PE.paramsWord (Growing.univ S hS (t+1)) (linearUseParams (t+1))) {}).map obs

theorem trapdoor_game_acceptance (A : Machine 3) (inst : CInst (D (S := S) t))
    (test : List Bool × Option (Growing.Attribute (t+1)) × Option Bool × Bool → PMF Bool)
    (guard : ∀ o, o.2.2.2 = true → test o true = 0) :
    ((sampledReductionGame hS t A inst).bind test) true = ((trapdoorGame hS t A inst).bind test) true := by
  let U := Growing.univ S hS (t+1)
  let p := linearUseParams (t+1)
  let I := implementation S hS (t+1)
  let view := secretView (S := S) t
  let sp := jointViewSpec (U := U) p I (mpkEncAt (D (S := S) t) (t+1)).enc (publicKeyAnswer hS t)
    (shiftedView S t) (fun x => (sampledSecret t inst x).map view)
  let prog := A.machine.runOracle A.time (PE.paramsWord U p)
  have image := runWith_comap sp view prog (sampledSecret t inst) (fun _ => rfl)
  have games : sampledReductionGame hS t A inst =
      (ProbOracleComp.runWith (oracle (projectedSpec hS t inst)) prog {}).map obs := by
    have obsImage := congrArg (PMF.map obs) image
    rw [PMF.map_comp] at obsImage
    refine Eq.trans ?_ obsImage.symm
    unfold sampledReductionGame jointGame Machine.runWith
    dsimp only [sp,view,prog,p,I,U,sampledSecret]
    simp only [PMF.map_bind, PMF.map_comp]
    rfl
  rw [games]
  rw [PMF.bind_apply,PMF.bind_apply]
  apply tsum_congr
  intro o
  by_cases bad : o.2.2.2 = true
  · simp only [guard o bad,mul_zero]
  have good : o.2.2.2 = false := by simpa using bad
  apply congrArg (· * test o true)
  apply (obs_until_bad (projectedSpec hS t inst)
    { projectedSpec hS t inst with key := simulatedKeyAnswer hS t } rfl rfl rfl rfl ?_ prog o good).symm
  intro x σ supported w unauthorized
  change σ ∈ (sampledSecret t inst x).support at supported
  simp only [sampledSecret, PMF.mem_support_bind_iff, PMF.mem_support_map_iff] at supported
  obtain ⟨_, _, _, _, _, _, _, _, _, _, rfl⟩ := supported
  classical
  change decide (PE.Authorized (U := U) p I w x) = false at unauthorized
  have hn := of_decide_eq_false unauthorized
  have he : I.machine .eval = publicEval S hS (t+1) := by unfold I implementation; rfl
  by_cases valid : ∃ F, predicateWord hS (t+1) F = w
  · let F := valid.choose
    have word : predicateWord hS (t+1) F = w := valid.choose_spec
    have reject : Growing.output hS (t+1) F x = true := by
      cases hout : Growing.output hS (t+1) F x
      · exact False.elim (hn ((authorized_iff hS I he w x).2 ⟨F,word.symm,hout⟩))
      · rfl
    simp only [simulatedKeyAnswer, dite_eq_left valid]
    have ans := reduction_key_answer hS t F x reject
    simp only [projectedSpec,PE.Generic.Spec.comap,jointViewSpec,Function.comp_apply,secretView]
    simpa only [word,F] using (ans _ _ _ _)
  · simp only [simulatedKeyAnswer,projectedSpec,PE.Generic.Spec.comap,jointViewSpec,Function.comp_apply,
      publicKeyAnswer,dite_eq_right valid]

/-- One approximation of each public ring element suffices for any adaptive query sequence. -/
theorem sampled_reduction_close (A : Machine 3) (inst : CInst (D (S := S) t)) :
    CloseTo (reductionGame hS t A inst) (sampledReductionGame hS t A inst) (epsRed (D (S := S) t)) := by
  let d := D (S := S) t
  apply joint_close
  intro x
  unfold red epsRed
  refine (closeTo_iid_unif d (BCol (Wb d) d.K)).bind fun B2 _ => ?_
  refine (closeTo_iidFam_unif d (Jh d) (Col d.K)).bind fun H2 _ => ?_
  exact (closeTo_unif_unifW d).bind fun d2 _ => CloseTo.refl _

/-- The real and ideal implementation observations differ by the algebraic decision
experiment and the explicit sampling, hash and flooding errors. -/
theorem implementation_game_chain (A : Machine 3) {β : Type}
    (test : List Bool × Option (Growing.Attribute (t+1)) × Option Bool × Bool → PMF β)
    {gap : ℝ≥0∞}
    (flood : let d := D (S := S) t
      ∀ eb ∈ (iidLaw (cbdR d 16) (BCol (Wb d) (setting d).τ)).support,
      ∀ zr : PrI (setting d) (Fin (t+1)) → Wb d → Bool,
      CloseTo ((floodLaw (setting d) (Fin (t+1)) (floodR d (floodBits (address S) (t+1)))).map
        (· + floodShift eb zr)) (floodLaw (setting d) (Fin (t+1)) (floodR d (floodBits (address S) (t+1))))
          (((2:ℝ≥0∞)^(10*(t+1)+8))⁻¹))
    (decision : let d := D (S := S) t
      CloseTo ((circReal (setting d) (Wb d) (Jh d) (helperMap d) (cbdR d 16) (cbdR d 16)).bind
        fun inst => (reductionGame hS t A inst).bind test)
        ((circUnif (setting d) (Wb d) (Jh d)).bind fun inst => (reductionGame hS t A inst).bind test) gap) :
    let d := D (S := S) t
    let U := Growing.univ S hS (t+1)
    let p := linearUseParams (t+1)
    let I := implementation S hS (t+1)
    let observe := fun r : List Bool × PE.GameState U => (r.1,r.2.attr,r.2.msg,r.2.bad)
    CloseTo (((PE.real U p I A).map observe).bind test)
      (((PE.ideal U p I (simulator S hS (t+1)) A).map observe).bind test)
      (setupSamplingLoss d (t+1) + hashFloodLoss (address S) (t+1) + gap +
        (setupSamplingLoss d (t+1) + ciphertextSamplingLoss d (t+1))) := by
  classical
  intro d U p I observe
  let _ : Fintype (Growing.univ S hS (t+1)).Attr := inferInstanceAs (Fintype (Growing.Attribute (t+1)))
  let enc := shiftedView S t
  let plain := fun _ : Bool => (ctEncAt d (t+1)).enc
  have start := (joint_close hS t A enc (real_joint_close (S := S) t)).bind_left test
  have last := ((joint_close hS t A plain (ideal_joint_close (S := S) t)).symm).bind_left test
  have middle := chain1 (Growing.univ S hS (t+1)) (half d) (msgR d) (mpkEncAt d (t+1)).enc (ctEncAt d (t+1)).enc
    (publicKeyAnswer hS t) (fun w x => decide (PE.Authorized p I w x)) (helperMap d) S
    (cbdR d 16) (cbdR d 16) (floodR d (floodBits (address S) (t+1))) (fun x i => (x i).val)
    (A.machine.runOracle A.time (PE.paramsWord U p)) test flood decision
  rw [show ((PE.real U p I A).map observe) = _ from real_joint_game hS t A,
    show ((PE.ideal U p I (simulator S hS (t+1)) A).map observe) = _ from ideal_joint_game hS t A]
  change CloseTo ((jointGame hS t A plain (fun _ => uniformView t)).bind test) _ _ at last
  rw [show jointGame hS t A plain (fun _ => uniformView t) = _ from uniform_game_shift hS t A] at last
  apply ((start.trans middle).trans last).mono
  dsimp only [hashFloodLoss,d,D]
  apply le_of_eq
  ac_rfl

end AdvancedEncryption.ExpLUT.LayerFamily
