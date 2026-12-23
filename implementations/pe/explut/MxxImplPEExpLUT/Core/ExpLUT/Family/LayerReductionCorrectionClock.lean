import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerReductionRowStepClock
import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerReductionSamplerClock
import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerKeyDigitsSpace

namespace AdvancedEncryption.ExpLUT.LayerFamily.ReductionSetup.SamplerClock
open SigabaNeo SigabaNeo.Encode SigabaNeo.Tape SigabaNeo.Tape.MVM AdvancedEncryption.ExpLUT.Prog
open QueueClock QueueClock.Majorant
set_option maxRecDepth 8192
set_option maxHeartbeats 900000
attribute [local irreducible] PolyCost

private def eqScan (r a b : Fin 64) : Certificate (.eqb r a b) :=
  Certificate.straight _ (by unfold compile; split <;> exact True.intro)

local syntax "scan_cert" : tactic
macro_rules
  | `(tactic| scan_cert) => `(tactic| first
    | exact Certificate.stable _ (by decide +kernel)
    | exact Certificate.append _ _
    | exact eqScan _ _ _
    | (refine Certificate.seq ?_ ?_ ?_ <;> first | decide +kernel | scan_cert)
    | (refine Certificate.rep _ ?_ ?_ <;> first | decide +kernel | scan_cert))

private def digits : Certificate digQC := by
  unfold digQC digQBody
  scan_cert

private def digitAppend : Certificate (.seq digQC (.app rDq rZq)) := by
  let deps := tR rCK :: 37 :: digits.ports
  refine ⟨deps,?_⟩
  obtain ⟨g,c,h⟩ := digits.scan
  have start : Scan digQC (Small deps) := ⟨g,c,fun L M v small =>
    h L M v (fun i hi => small i (List.mem_cons_of_mem _ (List.mem_cons_of_mem _ hi)))⟩
  exact start.seq (Scan.append _ _) (arg.mul arg) (fun L v small =>
    (digit_queue_width v).trans (Nat.mul_le_mul (small _ (by simp [deps])) (small _ (by simp [deps]))))

private def digitRow : Certificate decRowBodyC := by
  let start := Certificate.stable decRowLoadC (by decide +kernel)
  let op := Certificate.stable (.op .sub rY rQx rIa) (by decide +kernel)
  let head := Certificate.seq start op (by decide +kernel)
  have middle := Certificate.seq head digitAppend (by decide +kernel)
  refine ⟨middle.ports,?_⟩
  obtain ⟨g,c,h⟩ := middle.scan
  refine ⟨g,c,?_⟩
  intro L M v small fit
  obtain ⟨time,width⟩ := h L M v small fit
  refine ⟨?_,width⟩
  have seqT (p q : Code) (w : Widths) : Time (.seq p q) w = Time p w + Time q (Out p w) := rfl
  have seqO (p q : Code) (w : Widths) : Out (.seq p q) w = Out q (Out p w) := rfl
  simpa only [decRowBodyC,decomposeC,seqT,seqO,Nat.add_assoc] using time

private def rowLoop : Certificate decRowsC := by
  exact Certificate.seq (Certificate.stable (.clr rDq) (by decide +kernel))
    (Certificate.rep rQc digitRow (by decide +kernel)) (by decide +kernel)

theorem digitRows_stage : Stage (fun _ => decRowsC) :=
  certified rowLoop (by decide +kernel)

private def autScan : Certificate autQC := by unfold autQC autQBody; scan_cert
private def matScan : Certificate mvSubC := by
  unfold mvSubC mvRowBody mvPre mvPost
  scan_cert

local syntax "fixed_stage" : tactic
macro_rules
  | `(tactic| fixed_stage) => `(tactic| (apply certified <;> first | exact autScan | exact matScan | decide +kernel | scan_cert))

local syntax "stages" : tactic
macro_rules
  | `(tactic| stages) => `(tactic| first
    | assumption
    | (with_reducible apply literal <;> first | decide +kernel | assumption)
    | (with_reducible apply Stage.seq <;> stages)
    | fixed_stage)

theorem ringOne_stage (N K : ℕ → ℕ) (len : Bounded (fun t => N t*K t)) :
    Stage (fun t => ringOneC (N t) (K t)) := by
  have sub : Bounded (fun t => N t*K t-1) := ⟨_,len.choose_spec.mono fun _ => Nat.sub_le ..⟩
  unfold ringOneC bitsC
  stages

theorem prefix_stage (f : ℕ → ℕ) (size : Bounded f) : Stage (fun t => prefixC (f t)) := by
  unfold prefixC
  stages

private theorem copy (r s : Fin 64) (keep : r ≠ rB1) : Stage (fun _ => Code.cp r s) :=
  certified (Certificate.stable _ (by unfold compile; split <;> rfl)) (by simpa [Code.writes] using keep)
private theorem clear (r : Fin 64) (keep : r ≠ rB1) : Stage (fun _ => Code.clr r) :=
  certified (Certificate.stable _ (by rfl)) (by simpa [Code.writes] using keep)

private theorem uRow_stage (K e : ℕ → ℕ) (size : Bounded K) (expSize : Bounded e) :
    Stage (fun t => uRowC (K t) (e t)) := by
  unfold uRowC uGadC uPubC
  stages

private abbrev D (b t : ℕ) := dimensions b (t+1)

theorem bhPrefix_bounded (b : ℕ) : Bounded (fun t => bhPrefixLength (D b t)) := by
  obtain ⟨hn,hk,hm,_⟩ := dimBounds b
  let k := PolyCost.const
  simp only [bhPrefixLength,BHSource,Wb,Jh,Col,Prog.len_sum,Enum.length_prod,len_fin]
  exact ⟨_,(((k 2).mul (hm.succIndex.add hk.succIndex)).add
    ((k (b*2)).mul ((k 2).mul ((k 2).mul hk.succIndex)))).mul (hn.succIndex.mul hk.succIndex)⟩

private theorem bRow_stage (b : ℕ) : Stage (fun t => bRowC (D b t)) := by
  classical
  obtain ⟨_,hk,_,_⟩ := dimBounds b
  have sel : Stage (fun t => gatherC (D b t).N (D b t).K (bRowIdx (D b t))) := by
    refine gather _ ⟨2,?_⟩ (bhPrefix_bounded b) ?_
    · simpa only [bRowIdx,List.length_map,List.length_ofFn] using hk.succIndex
    · intro t j hj
      obtain ⟨x,_,rfl⟩ := List.mem_map.mp hj
      exact Nat.mul_le_mul_right _ (Enum.index_lt x).le
  have pref := prefix_stage _ (bhPrefix_bounded b)
  exact Stage.seq (certified (Certificate.stable (.cp 0 14) (by decide)) (by decide)) (Stage.seq pref (Stage.seq sel (certified (Certificate.stable (.cp rUb 4) (by decide)) (by decide))))

/-- All gadget rows and the physical digit decomposition in the simulated correction. -/
theorem u_stage (b : ℕ) : Stage (fun t => uC (D b t)) := by
  obtain ⟨hn,hk,_,_⟩ := dimBounds b
  have num : Bounded (fun t => (D b t).K) := ⟨_,hk.succIndex⟩
  have rows (is : List ℕ) : Stage (fun t => uRowsC (D b t).K (rowExponent (D b t)) is) := by
    induction is with
    | nil => unfold uRowsC; fixed_stage
    | cons i is ih =>
      exact Stage.seq (uRow_stage _ _ num ⟨_,((PolyCost.const 2).mul hn.succIndex).mono
        fun t => (rowExponent_lt (D b t) i).le⟩) ih
  have allRows := rows (List.ofFn fun i : Fin (2^b) => i.val)
  have word := ringOne_stage _ _ ⟨_,hn.succIndex.mul hk.succIndex⟩
  have bRow := bRow_stage b
  have count : Bounded (fun _ : ℕ => 2^b) := ⟨_,PolyCost.const _⟩
  have digits := digitRows_stage
  exact Stage.seq word (Stage.seq bRow (Stage.seq (copy rUz 17 (by decide)) (Stage.seq (clear Prog.rUp (by decide))
    (Stage.seq (clear rUg (by decide)) (Stage.seq allRows (Stage.seq (copy rQa Prog.rUp (by decide)) (Stage.seq (copy rQb rUg (by decide))
    (Stage.seq (literal rQc (by decide) count) (Stage.seq (literal rQk (by decide) num)
    (Stage.seq digits (copy rVu rDq (by decide))))))))))))

theorem correction_stage (b : ℕ) :
    Stage (fun t => simCorrectionC (D b t) (uC (D b t))) := by
  obtain ⟨_,hk,_,_⟩ := dimBounds b
  have size : Bounded (fun t => (Enum.list (α := ZIdxS (D b t))).length) := by
    simp only [ZIdxS,ZIdx,Enum.length_prod,len_fin]
    exact ⟨_,(PolyCost.const (2^b)).mul hk.succIndex⟩
  have points : Bounded (fun t => nPI (D b t)) := ⟨_,(key_coordinate_upper b).succIndex⟩
  have u := u_stage b
  exact Stage.seq u (Stage.seq (literal _ (by decide) size) (Stage.seq (literal _ (by decide) points) (certified matScan (by decide +kernel))))

end AdvancedEncryption.ExpLUT.LayerFamily.ReductionSetup.SamplerClock
