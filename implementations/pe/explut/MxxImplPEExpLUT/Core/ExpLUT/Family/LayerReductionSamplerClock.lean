import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerReductionEvalInputClock
import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerKeyCandidateEntry
import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerReductionQueueClock
import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerKeyProgramSize

namespace AdvancedEncryption.ExpLUT.LayerFamily.ReductionSetup.SamplerClock
open SigabaNeo SigabaNeo.Encode SigabaNeo.Tape SigabaNeo.Tape.MVM AdvancedEncryption.ExpLUT.Prog
open QueueClock (Widths Time Out Certificate)
set_option maxRecDepth 8192
attribute [local irreducible] PolyCost

abbrev Bounded (f : ℕ → ℕ) := ∃ d, PolyCost f d

/-- Each stage preserves the one-bit unary literal for the next stage. -/
def Stage (p : ℕ → Code) := ∀ (v : ℕ → Widths) {a}, PolyCost (fun t => supB (v t)) a →
  (∀ t, v t (tR rB1) ≤ 1) →
  Bounded (fun t => Time (p t) (v t)) ∧ Bounded (fun t => supB (Out (p t) (v t))) ∧
    ∀ t, Out (p t) (v t) (tR rB1) ≤ 1

theorem Stage.seq {p q} (h : Stage p) (k : Stage q) : Stage (fun t => .seq (p t) (q t)) := by
  intro v a fit unit
  obtain ⟨⟨_,time⟩,⟨_,space⟩,one⟩ := h v fit unit
  obtain ⟨⟨_,more⟩,out,last⟩ := k _ space one
  exact ⟨⟨_,time.add more⟩,out,last⟩

theorem certified {p : Code} (c : Certificate p) (keep : p.writes rB1 = false) : Stage (fun _ => p) := by
  intro v a fit unit
  obtain ⟨_,_,time,space⟩ := c.resources _ fit
  exact ⟨⟨_,time⟩,⟨_,space⟩,fun t => (XProg.lenBoundT_of_preserves _ _ (preserves_compile _ _ keep) _).le.trans (unit t)⟩

theorem literal (r : Fin 64) (ne : r ≠ rB1) {count : ℕ → ℕ} (size : Bounded count) :
    Stage (fun t => natC r rB1 (count t)) := by
  intro v a fit unit
  obtain ⟨_,n⟩ := size
  let cap := fit.add n
  let budget := (((PolyCost.const 24).mul n).add (PolyCost.const 1)).mul (((PolyCost.const 2).mul cap).add (PolyCost.const 5))
  have run t := unary_offset_clock r rB1 ne (supB (v t)+count t) (count t) (Nat.le_add_left ..) (v t)
    (fun i => (le_supB _ i).trans (Nat.le_add_right ..)) (unit t)
  exact ⟨⟨_,budget.mono fun t => (run t).1⟩,⟨_,cap.mono fun t => Finset.sup_le fun i _ => (run t).2.1 i⟩,
    fun t => (XProg.lenBoundT_of_preserves _ _ (preserves_compile _ _ (natC_writes _ _ _ _ ne.symm)) _).le.trans (unit t)⟩

/-- The gather loop may select a polynomial number of coordinates at arbitrary
positions below the polynomial offset bound. -/
theorem gather {N K : ℕ → ℕ} (js : ℕ → List ℕ) (count : Bounded (fun t => (js t).length))
    {offset : ℕ → ℕ} (size : Bounded offset) (valid : ∀ t j, j ∈ js t → j*(N t*K t) ≤ offset t) :
    Stage (fun t => gatherC (N t) (K t) (js t)) := by
  intro v a fit unit
  obtain ⟨_,num⟩ := count
  obtain ⟨_,bound⟩ := size
  let front := Code.clr 4
  let x t := Out front (v t)
  have first t := nongrowing_clock front 1 (by decide +kernel) (by decide +kernel) (v t) (le_supB _)
  let cap := (fit.add bound).add (num.mul fit)
  have run t := gather_clock_upper (N t) (K t) (supB (v t)+offset t+(js t).length*supB (v t))
    (js t) (x t) (fun i => ((first t).2 i).trans ((Nat.le_add_right ..).trans (Nat.le_add_right ..)))
    (fun j hj => (valid t j hj).trans ((Nat.le_add_left ..).trans (Nat.le_add_right ..)))
    ((XProg.lenBoundT_of_preserves _ _ (preserves_compile front rB1 (by decide)) _).le.trans (unit t))
    (Nat.add_le_add (((first t).2 _).trans (Nat.le_add_right ..)) (Nat.mul_le_mul_left _ ((first t).2 _)))
  let pre := (PolyCost.const (compile front).flat.tbC).mul ((fit.add (PolyCost.const 1)).pow 1)
  let work := ((num.mul (PolyCost.const gatherWeight)).add (PolyCost.const 5)).mul ((cap.add (PolyCost.const 1)).pow 2)
  exact ⟨⟨_,(pre.add work).mono fun t => Nat.add_le_add (first t).1 (run t).1⟩,
    ⟨_,cap.mono fun t => Finset.sup_le fun i _ => (run t).2 i⟩,
    fun t => (XProg.lenBoundT_of_preserves _ _ (preserves_compile _ _ (gatherC_preserves _ _ _ _ (by decide)
      (by decide) (by decide) (by decide))) _).le.trans (unit t)⟩

/-- Candidate decoding uses only the independent coin tape, the count tapes
installed by candidateInitC, and fixed-width ring arithmetic. -/
private def decode : Certificate decQC := by
  unfold decQC decQBody decC decBody
  repeat' first
    | exact Certificate.stable _ (by decide +kernel)
    | exact Certificate.append _ _
    | refine Certificate.seq ?_ ?_ ?_
    | refine Certificate.rep _ ?_ ?_
    | decide +kernel

theorem candidate_resources (b : ℕ) (v : ℕ → Widths) {a : ℕ}
    (input : PolyCost (fun t => supB (v t)) a) :
    let D t := dimensions b (t+1)
    let p t := candidateC (D t) (boxBits b (t+1))
    Bounded (fun t => Time (p t) (v t)) ∧ Bounded (fun t => supB (Out (p t) (v t))) ∧
      ∀ t, Out (p t) (v t) (tR rB1) ≤ 1 := by
  intro D p
  let bits t := boxBits b (t+1)
  let init t := candidateInitC (D t) (bits t)
  let z := (compile keyInitBits).flat.pcount
  obtain ⟨hn,hk,_,hb⟩ := dimBounds b
  let limit := ((((hb.succIndex.add hk.succIndex).add hn.succIndex).add (hn.succIndex.mul hk.succIndex)).add (key_coordinate_upper b).succIndex)
  let cap := (input.add (PolyCost.const z)).add limit
  let time := ((PolyCost.const z).add (((PolyCost.const 6).mul (((PolyCost.const 24).mul limit).add (PolyCost.const 2))).add (PolyCost.const 1))).mul
    (((PolyCost.const 2).mul cap).add (PolyCost.const 5))
  have first t := key_candidate_templates (D t) (bits t) (v t)
  have space : PolyCost (fun t => supB (Out (init t) (v t))) _ := cap.mono fun t => Finset.sup_le fun i _ => (first t).2.1 i
  have last := Certificate.seq decode (Certificate.stable (.cp 9 rDq) (by decide +kernel)) (by decide +kernel)
  obtain ⟨_,_,clock,out⟩ := last.resources _ space
  have one t : Out (init t) (v t) (tR rB1) ≤ 1 := by
    let ops := candidateInitOps (D t) (bits t)
    have keep : (templateOpsC ops).writes rB1 = false := by
      apply templateOpsC_frame
      simp [ops,candidateInitOps]
    exact (XProg.lenBoundT_of_preserves _ _ (preserves_compile _ _ keep) (Out keyInitBits (v t))).le.trans (key_init_unit _).le
  exact ⟨⟨_,(time.add clock).mono fun t => Nat.add_le_add (first t).1 le_rfl⟩,⟨_,out⟩,
    fun t => (XProg.lenBoundT_of_preserves _ _ (preserves_compile (.seq decQC (.cp 9 rDq)) rB1 (by decide +kernel)) _).le.trans (one t)⟩

private theorem prepend {p q : ℕ → XProg 105} (v : ℕ → Widths)
    (hp : Bounded (fun t => (p t).timeBoundT (v t)))
    (hq : Bounded (fun t => (q t).timeBoundT ((p t).lenBoundT (v t))) ∧
      Bounded (fun t => supB ((q t).lenBoundT ((p t).lenBoundT (v t)))) ∧
      ∀ t, (q t).lenBoundT ((p t).lenBoundT (v t)) (tR rB1) ≤ 1) :
    let s t := (p t).seq (q t)
    Bounded (fun t => (s t).timeBoundT (v t)) ∧ Bounded (fun t => supB ((s t).lenBoundT (v t))) ∧
      ∀ t, (s t).lenBoundT (v t) (tR rB1) ≤ 1 :=
  ⟨⟨_,hp.choose_spec.add hq.1.choose_spec⟩,hq.2⟩

attribute [local irreducible] dimensions evalKeyInput candidateC compile KeyMachine.sampleP boxBits

/-- Physical evaluation, independent coins, and decoded candidates up to the
entry of the simulated proposal. The input width may have any polynomial degree. -/
theorem proposal_entry_resources (S : ℕ) (v : ℕ → Widths) {a}
    (input : PolyCost (fun t => supB (v t)) a) :
    let b := address S
    let D t := dimensions b (t+1)
    let p t := compile (evalKeyInput (D t) S t)
    let q t := KeyMachine.sampleP (keyCoinCount b (t+1))
    let k t := candidateC (D t) (boxBits b (t+1))
    let entry t := XProg.seq (p t) (.seq (q t) (compile (k t)))
    Bounded (fun t => (entry t).timeBoundT (v t)) ∧
      Bounded (fun t => supB ((entry t).lenBoundT (v t))) ∧
      ∀ t, (entry t).lenBoundT (v t) (tR rB1) ≤ 1 := by
  intro b D p q k entry
  let x t := (p t).lenBoundT (v t)
  let y t := (q t).lenBoundT (x t)
  obtain ⟨_,_,ev,ex⟩ := evaluatedInput_resources S v input
  have count := (keyCoinCount_upper b).succIndex
  have draw t := key_sample_bounds (keyCoinCount b (t+1)) (supB (x t)) (x t) (le_supB _)
  let sample := ((PolyCost.const 100).mul (count.add (PolyCost.const 1))).mul ((ex.add count).add (PolyCost.const 2))
  have coin : PolyCost (fun t => (q t).timeBoundT (x t)) _ := sample.mono fun t => (draw t).1
  have room : PolyCost (fun t => supB (y t)) _ := ((ex.add count).add (PolyCost.const 1)).mono
    fun t => Finset.sup_le fun i _ => (draw t).2 i
  obtain ⟨⟨_,dec⟩,space,one⟩ := candidate_resources b y room
  exact prepend (p := p) (q := fun t => (q t).seq (compile (k t))) v ⟨_,ev⟩
    (prepend (p := q) (q := fun t => compile (k t)) x ⟨_,coin⟩ ⟨⟨_,dec⟩,space,one⟩)

end AdvancedEncryption.ExpLUT.LayerFamily.ReductionSetup.SamplerClock
