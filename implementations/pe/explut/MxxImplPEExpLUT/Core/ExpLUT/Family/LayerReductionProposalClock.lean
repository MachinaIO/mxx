import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerReductionAcceptanceClock

namespace AdvancedEncryption.ExpLUT.LayerFamily.ReductionSetup.SamplerClock
open SigabaNeo SigabaNeo.Encode SigabaNeo.Tape SigabaNeo.Tape.MVM AdvancedEncryption.ExpLUT.Prog
open QueueClock QueueClock.Majorant
attribute [local irreducible] PolyCost
set_option maxRecDepth 8192
set_option maxHeartbeats 750000

private abbrev dim (b t : ℕ) := dimensions b (t+1)

private def powers : Certificate powersC := by
  let p := Certificate.seq (Certificate.append 4 7) (Certificate.stable (.op .add 7 7 7) (by decide)) (by decide)
  let deps := [tR 2,tR 7,(37 : Fin 105)]
  have work : Scan powersBody (Small deps) := by
    obtain ⟨g,c,h⟩ := p.scan
    exact ⟨g,c,fun L M v sm => h L M v (fun i hi => sm i (by
      change i ∈ [tR 7] at hi
      simp only [List.mem_singleton] at hi
      subst i; simp [deps]))⟩
  let loop : Certificate (.rep 2 powersBody) := ⟨deps,work.rep 2 arg
    (fun _ _ sm => sm _ (by simp [deps])) (fun _ _ _ h sm i hi => (h i).trans (sm i hi))
    (by
      intro L v sm i hi
      simp only [deps,List.mem_cons,List.not_mem_nil,or_false] at hi
      rcases hi with rfl|rfl|rfl
      · exact (Certificate.source_le powersBody _ (tR 2) (by decide +kernel) v).trans (sm _ (by simp [deps]))
      · exact (Certificate.source_le powersBody _ 37 (by decide +kernel) v).trans (sm _ (by simp [deps]))
      · exact (Certificate.source_le powersBody _ 37 (by decide +kernel) v).trans (sm _ (by simp [deps])))⟩
  exact Certificate.seq (Certificate.stable (.clr 4) (by decide)) loop (by change ([tR 2,tR 7,(37 : Fin 105)].all _) = true; decide +kernel)

private def aut : Certificate autQC := by
  unfold autQC autQBody
  repeat' first
    | exact Certificate.stable _ (by decide +kernel)
    | exact Certificate.append _ _
    | refine Certificate.seq ?_ ?_ ?_
    | refine Certificate.rep _ ?_ ?_
    | decide +kernel

local syntax "fixed" : tactic
macro_rules
  | `(tactic| fixed) => `(tactic| (apply certified <;> first
    | exact aut
    | exact powers
    | exact Certificate.append _ _
    | exact Certificate.stable _ (by decide +kernel)
    | exact Certificate.rep _ (Certificate.append _ _) (by decide +kernel)
    | decide +kernel))

local syntax "compose_stages" : tactic
macro_rules
  | `(tactic| compose_stages) => `(tactic| first
    | assumption
    | (with_reducible apply literal <;> first | decide +kernel | assumption)
    | (with_reducible apply Stage.seq <;> compose_stages)
    | fixed)

private theorem negative (b : ℕ) : Stage (fun t => negativeReadyC (dim b t).N (dim b t).K (b*2)) := by
  obtain ⟨hn,hk,_,_⟩ := dimBounds b
  have key : Bounded (fun t => (dim b t).K) := ⟨_,hk.succIndex⟩
  have room : Bounded (fun t => (dim b t).K*((dim b t).N*(dim b t).K)) :=
    ⟨_,hk.succIndex.mul (hn.succIndex.mul hk.succIndex)⟩
  have helpers : Bounded (fun _ : ℕ => b*2) := ⟨_,PolyCost.const _⟩
  apply Stage.seq (ringOne_stage _ _ ⟨_,hn.succIndex.mul hk.succIndex⟩)
  exact Stage.seq (literal 2 (by decide) key) (Stage.seq (certified powers (by decide))
    (Stage.seq (literal 6 (by decide) room) (Stage.seq (certified (Certificate.append 4 6) (by decide))
    (Stage.seq (certified (Certificate.stable (.cp 7 4) (by decide)) (by decide))
    (Stage.seq (certified (Certificate.stable (.clr 4) (by decide)) (by decide))
    (Stage.seq (literal 2 (by decide) helpers)
    (certified (Certificate.rep 2 (Certificate.append 4 7) (by decide +kernel)) (by decide))))))))

private theorem selection_offset {α β : Type} [Enum α] [Enum β] [DecidableEq β]
    (f : α → β) (r j : ℕ) (mem : j ∈ Enum.list.map (Enum.index ∘ f)) :
    j*r ≤ (Enum.list (α := β)).length*r := by
  obtain ⟨a,_,rfl⟩ := List.mem_map.mp mem
  exact Nat.mul_le_mul_right r (Enum.index_lt (f a)).le

private theorem positive (b : ℕ) (i : Fin (2^b)) : Stage (fun t => positiveCoeffC (dim b t) i) := by
  classical
  let D := dim b
  obtain ⟨hn,hk,hm,_⟩ := dimBounds b
  let col := (PolyCost.const 2).mul hk.succIndex
  have n : PolyCost (fun t => (Enum.list (α := BHRow (D t))).length) 4 := by
    simp only [BHRow,Wb,Jh,Col,Prog.len_sum,Enum.length_prod,len_fin]
    exact hm.succIndex.add ((PolyCost.const (b*2)).mul col)
  have exp : Bounded (fun t => rowExponent (D t) i) :=
    ⟨_,((PolyCost.const 2).mul hn.succIndex).mono fun t => (rowExponent_lt ..).le⟩
  let len t := 2*(D t).K*((D t).N*(D t).K)
  have pad : Bounded len := ⟨_,col.mul (hn.succIndex.mul hk.succIndex)⟩
  have af (flag : ℕ → Bool) : Stage (fun t => appendAFC (D t).N (D t).K (flag t)) := by
    let left := Stage.seq (prefix_stage _ pad) (certified (Certificate.append 4 0) (by decide))
    let right := Stage.seq (literal 6 (by decide) pad) (certified (Certificate.append 4 6) (by decide))
    intro v a hv unit
    obtain ⟨⟨_,tl⟩,⟨_,sl⟩,ul⟩ := left v hv unit
    obtain ⟨⟨_,tr⟩,⟨_,sr⟩,ur⟩ := right v hv unit
    refine ⟨⟨_,(tl.max tr).mono fun t => ?_⟩,⟨_,(sl.max sr).mono fun t => ?_⟩,fun t => ?_⟩
    all_goals by_cases h : flag t = true <;> simp only [appendAFC,h,ite_true,ite_false]
    exacts [Nat.le_max_left ..,Nat.le_max_right ..,Nat.le_max_left ..,Nat.le_max_right ..,ul t,ur t]
  unfold positiveCoeffC mpkBHC gatherBHC gatherAutC
  refine Stage.seq (Stage.seq (prefix_stage _ (bhPrefix_bounded b)) (Stage.seq ?_ ?_))
    (Stage.seq (certified (Certificate.stable (.cp 0 8) (by decide)) (by decide)) (af _))
  · refine gather _ ⟨4,n.mono fun t => (List.length_map _).le⟩ (bhPrefix_bounded b) ?_
    intro t j hj
    exact selection_offset (bhSelection (D t)) _ _ hj
  · unfold autGatheredC
    simp only [List.length_map]
    have count : Bounded (fun t => (Enum.list (α := BHRow (D t))).length) := ⟨4,n⟩
    compose_stages

private abbrev Pos (d : Dims) := PublicPos (Wb d) (Jh d) (setting d).τ
private abbrev Neg (d : Dims) := Jh d × Col (setting d).τ
private abbrev Idx (d : Dims) := PIdx (Wb d) (Jh d) (setting d).τ (setting d).E.W

private theorem selected (b : ℕ) (α : ℕ → Type) [∀ t, Enum (α t)]
    (f : ∀ t, α t → Idx (dim b t)) (number : PolyCost (fun t => (Enum.list (α := α t)).length) 4) :
    Stage (fun t => gatherC (dim b t).N (dim b t).K
      (Enum.list.map ((@Enum.index _ _ (fun a b => Classical.propDecidable (a=b))) ∘ f t))) := by
  obtain ⟨hn,hk,_,_⟩ := dimBounds b
  let src t := nPI (dim b t)*((dim b t).N*(dim b t).K)
  have hs : PolyCost src 11 := ((key_coordinate_upper b).succIndex.mul (hn.succIndex.mul hk.succIndex)).weaken (by decide)
  refine gather _ ⟨4,number.mono fun t => (List.length_map _).le⟩ ⟨11,hs⟩ ?_
  intro t j hj
  obtain ⟨x,_,rfl⟩ := List.mem_map.mp hj
  exact Nat.mul_le_mul_right _ ((@Enum.index_lt _ _ (fun a b => Classical.propDecidable (a=b)) (f t x)).le)

private theorem row (b : ℕ) (i : Fin (2^b)) : Stage (fun t => publicRowC (dim b t) i) := by
  let D := dim b
  obtain ⟨_,hk0,hm0,_⟩ := dimBounds b
  let hk := hk0.succIndex
  let hm := hm0.succIndex
  have hcol := (PolyCost.const 2).mul hk
  have hneg := (PolyCost.const (b*2)).mul hcol
  have pos : PolyCost (fun t => (Enum.list (α := Pos (D t))).length) 4 := by
    have size (d : Dims) : (Enum.list (α := Pos d)).length = d.mb + ((d.b*2)*(2*d.K) + 2*d.K) := by
      simp only [Pos,PublicPos,Wb,Jh,Col,Prog.len_sum,Enum.length_prod,len_fin]
      simp [setting_τ]
    simp only [size]
    exact hm.add (hneg.add hcol)
  have neg : PolyCost (fun t => (Enum.list (α := Neg (D t))).length) 4 := by
    have size (d : Dims) : (Enum.list (α := Neg d)).length = (d.b*2)*(2*d.K) := by
      simp only [Neg,Jh,Col,Enum.length_prod,len_fin]
      simp [setting_τ]
    simp only [size]
    exact hneg.weaken (by decide)
  have negC : Stage (fun t => negativeReadyC (D t).N (D t).K (Enum.list (α := Jh (D t))).length) := by
    have lengths (t : ℕ) : (Enum.list (α := Jh (D t))).length = b*2 :=
      Enum.length_prod.trans (congrArg₂ Nat.mul (len_fin b) (len_fin 2))
    simp only [lengths]
    exact negative b
  have posG := selected b (fun t => Pos (D t)) (fun t => positiveSelection (D t) i) pos
  have negG := selected b (fun t => Neg (D t)) (fun t => negativeSelection (D t) i) neg
  have save {p : ℕ → Code} (h : Stage p) (dst : Fin 64) (keep : dst ≠ rB1) :
      Stage (fun t => saveQueueC (p t) dst) :=
    Stage.seq h (certified (Certificate.stable (.cp dst 4) (by unfold compile; split <;> rfl)) (by simpa [Code.writes] using keep))
  have a := save (positive b i) rQa (by decide)
  have c := save negC 10 (by decide)
  have d := save posG rQb (by decide)
  have e := save negG 11 (by decide)
  have np : Bounded (fun t => (Enum.list (α := Pos (D t))).length) := ⟨4,pos⟩
  have nn : Bounded (fun t => (Enum.list (α := Neg (D t))).length) := ⟨4,neg⟩
  exact Stage.seq (certified (Certificate.stable (.cp 0 14) (by decide)) (by decide))
    (Stage.seq a (Stage.seq c (Stage.seq (certified (Certificate.stable (.cp 0 9) (by decide)) (by decide))
    (Stage.seq d (Stage.seq e (Stage.seq (Stage.seq (literal rQc (by decide) np) (literal 12 (by decide) nn))
    (certified (Certificate.stable signedDotC (by decide +kernel)) (by decide +kernel))))))))

private theorem publicRows (b : ℕ) : Stage (fun t => publicRowsC (dim b t)) := by
  have rows (xs : List (Fin (2^b))) : Stage (fun t => publicRowsAppendC (dim b t) xs) := by
    induction xs with
    | nil => exact certified (Certificate.stable .nop (by decide)) (by decide)
    | cons i is ih => exact Stage.seq (row b i) (Stage.seq (certified (Certificate.append 15 rIa) (by decide)) ih)
  exact Stage.seq (certified (Certificate.stable (.clr 15) (by decide)) (by decide)) (rows Enum.list)

private theorem keyDigits (b : ℕ) : Stage (fun t => keyDigitsC (dim b t) (t+1)) := by
  let D := dim b
  obtain ⟨hn,hk,_,_⟩ := dimBounds b
  have offset : Bounded (fun t => mpkDOffset (D t) (t+1)) := ⟨_,(public_degree b).succIndex.mono fun t =>
    (Nat.sub_le ..).trans_eq (public_size (D t) (t+1))⟩
  have pad : Bounded (fun t => ((setting (D t)).E.W-1)*((D t).N*(D t).K)) :=
    ⟨_,(PolyCost.const (2^b-1)).mul (hn.succIndex.mul hk.succIndex)⟩
  have len : Bounded (fun _ : ℕ => 2^b) := ⟨_,PolyCost.const _⟩
  have key : Bounded (fun t => (D t).K) := ⟨_,hk.succIndex⟩
  have first := publicRows b
  have last := digitRows_stage
  refine Stage.seq first (Stage.seq ?_ (Stage.seq (certified (Certificate.stable (.cp rQb 15) (by decide)) (by decide))
    (Stage.seq (literal rQc (by decide) len) (Stage.seq (literal rQk (by decide) key) last))))
  unfold targetC targetHeadC
  compose_stages

/-- The complete simulated proposal, including correction, digit assembly and rejection. -/
theorem proposal_stage (b : ℕ) :
    Stage (fun t => simTryKeyC (dim b t) (t+1) (uC (dim b t))
      (boxBits b (t+1)) (acceptRadius b (t+1))) :=
  Stage.seq (Stage.seq (Stage.seq (keyDigits b) (Stage.seq
    (certified (Certificate.stable (.cp 17 rDq) (by decide)) (by decide)) (correction_stage b)))
    (assembly_stage b)) (acceptance_stage b)

end AdvancedEncryption.ExpLUT.LayerFamily.ReductionSetup.SamplerClock
