import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerKeyFetchClock
import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerKeyEntryClock
import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerKeyPublic
import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerKeySize

namespace AdvancedEncryption.ExpLUT.LayerFamily
open SigabaNeo SigabaNeo.Encode SigabaNeo.Tape SigabaNeo.Tape.MVM AdvancedEncryption.ExpLUT.Prog

/-- Cost a slice with the unary unit kept available for the subsequent field. -/
private def Reads (p : Code) (M c : ℕ) : Prop :=
  ∀ l : Fin 105 → ℕ, (∀ j, l j ≤ M) → l (tR rB1) ≤ 1 →
    (compile p).timeBoundT l ≤ c*(M+1)^2 ∧
      (∀ j, (compile p).lenBoundT l j ≤ M) ∧ (compile p).lenBoundT l (tR rB1) ≤ 1

private theorem serial {p q : Code} {M c d : ℕ} (hp : Reads p M c) (hq : Reads q M d) :
    Reads (.seq p q) M (c+d) := by
  intro l hl one
  obtain ⟨a,b,u⟩ := hp l hl one
  obtain ⟨e,f,v⟩ := hq _ b u
  exact ⟨(Nat.add_le_add a e).trans_eq (Nat.add_mul ..).symm,f,v⟩

private theorem fixed (p : Code) (M : ℕ) (ng : (compile p).flat.NoGrow)
    (hd : (compile p).flat.tbD ≤ 2) (keep : p.writes rB1 = false) :
    Reads p M (compile p).flat.tbC := by
  intro l hl one
  let q := (compile p).flat
  have h := (XProg.timeBoundT_le_flat (compile p) l).trans
    ((Tape.Prog.timeBoundT_le_timeBound q l).trans (Tape.Prog.timeBound_le q ng _))
  have room : supB l ≤ M := Finset.sup_le fun j _ => hl j
  refine ⟨h.trans (Nat.mul_le_mul_left _ ((Nat.pow_le_pow_left (Nat.succ_le_succ room) _).trans
    (Nat.pow_le_pow_right (by omega) hd))), ?_, ?_⟩
  · rw [← XProg.lenBoundT_flat]
    exact Tape.Sym.lenBoundT_le_const _ ng hl
  · exact (XProg.lenBoundT_of_preserves _ _ (preserves_compile _ _ keep) l).le.trans one

private theorem offset {n M : ℕ} (room : n ≤ M) : Reads (natC 30 rB1 n) M 125 := by
  intro l hl one
  obtain ⟨time,space,_⟩ := unary_offset_clock 30 rB1 (by decide) M n room l hl one
  refine ⟨time.trans ?_,space,?_⟩
  · calc (24*n+1)*(2*M+5) ≤ (25*(M+1))*(5*(M+1)) := Nat.mul_le_mul (by omega) (by omega)
         _ = _ := by ring
  · exact (XProg.lenBoundT_of_preserves _ _ (preserves_compile _ _
      (natC_writes 30 rB1 n rB1 (by decide))) l).le.trans one

private def fieldWeight (src dst : Fin 64) := (compile (.cp 29 src)).flat.tbC + (125 +
  ((compile (.drop 29 30)).flat.tbC + (125+(compile (takeC dst 29 30)).flat.tbC)))

private theorem fieldOfCopies {off len M : ℕ} (src dst : Fin 64)
    (copy : Reads (.cp 29 src) M (compile (.cp 29 src)).flat.tbC)
    (take : Reads (takeC dst 29 30) M (compile (takeC dst 29 30)).flat.tbC)
    (ho : off ≤ M) (hl : len ≤ M) : Reads (readFieldC src dst off len) M (fieldWeight src dst) :=
  serial copy (serial (offset ho) (serial (fixed _ _ (by decide +kernel) (by decide +kernel) (by decide))
    (serial (offset hl) take)))

private theorem field {off len M : ℕ} (src dst : Fin 64) (s : src ∈ [0,17]) (d : dst ∈ [2,4,0,1,17,16])
    (ho : off ≤ M) (hl : len ≤ M) : Reads (readFieldC src dst off len) M (fieldWeight src dst) := by
  apply fieldOfCopies _ _ _ _ ho hl
  · simp only [List.mem_cons,List.not_mem_nil,or_false] at s
    rcases s with rfl | rfl <;> exact fixed _ _ (by decide +kernel) (by decide +kernel) (by decide)
  · simp only [List.mem_cons,List.not_mem_nil,or_false] at d
    rcases d with rfl | rfl | rfl | rfl | rfl | rfl <;>
      exact fixed _ _ (by decide +kernel) (by decide +kernel) (by decide)

/-- The row simulator reads the public helper field from tape 14 into tape 15.
Both unary field boundaries and the input tapes fit in the same capacity. -/
theorem row_helper_read_clock : ∃ c, ∀ off len M, off ≤ M → len ≤ M →
    ∀ l : Fin 105 → ℕ, (∀ i, l i ≤ M) → l (tR rB1) ≤ 1 →
      let p := compile (readFieldC 14 15 off len)
      p.timeBoundT l ≤ c*(M+1)^2 ∧ (∀ i, p.lenBoundT l i ≤ M) ∧ p.lenBoundT l (tR rB1) ≤ 1 :=
  ⟨_,fun _ _ _ ho hl => fieldOfCopies 14 15
    (fixed _ _ (by decide +kernel) (by decide +kernel) (by decide))
    (fixed _ _ (by decide +kernel) (by decide +kernel) (by decide)) ho hl⟩

private theorem lengths_sum (D : Dims) (n : ℕ) :
    (publicFieldLengths D n).sum = publicBits D n := by
  obtain ⟨v,hv⟩ := (setupLawAt D n (χbin D)).support_nonempty
  rw [← publicFields_lengths D n v.1,← List.length_flatten,publicFields_flatten,public_length]

private theorem block (D : Dims) (n M j : ℕ) (dst : Fin 64) (hd : dst ∈ [2,4,0,1])
    (size : publicBits D n ≤ M) :
    Reads (readPublicFieldC D n dst j) M (fieldWeight 17 dst) := by
  let ns := publicFieldLengths D n
  have total : ns.sum ≤ M := (lengths_sum D n).le.trans size
  apply field 17 dst (by decide) (by simp_all; tauto)
  · change (ns.take j).sum ≤ M
    have cut : (ns.take j ++ ns.drop j).sum = ns.sum := congrArg List.sum (List.take_append_drop j ns)
    rw [List.sum_append] at cut
    omega
  · by_cases hj : j < ns.length
    · change ns.getD j 0 ≤ M
      rw [List.getD_eq_getElem _ _ hj]
      exact (List.le_sum_of_mem (List.getElem_mem hj)).trans total
    · change ns.getD j 0 ≤ M
      simp [List.getD_eq_getElem?_getD,List.getElem?_eq_none (by omega : ns.length ≤ j)]

private def evaluatorReadWeight := fieldWeight 17 2 + (fieldWeight 17 4 + (fieldWeight 17 0 + fieldWeight 17 1))

/-- All four public-matrix reads in the actual KeyGen evaluator share one tape
capacity. Only the entry to the first read requires bounds. -/
private theorem key_field_reads (D : Dims) (n M : ℕ) (size : publicBits D n ≤ M) :
    Reads (evalFieldsC D n) M evaluatorReadWeight :=
  serial (block D n M 1 2 (by decide) size) (serial (block D n M 3 4 (by decide) size)
    (serial (block D n M 4 0 (by decide) size) (block D n M 5 1 (by decide) size)))

theorem key_field_range (D : Dims) (n M : ℕ) (l) (size : publicBits D n ≤ M)
    (cap : ∀ i, l i ≤ M) (one : l (tR rB1) ≤ 1) :
    ∀ i, (compile (evalFieldsC D n)).lenBoundT l i ≤ M :=
  (key_field_reads D n M size l cap one).2.1

theorem key_field_clock_uniform :
    ∃ c : ℕ, ∀ (D : Dims) (n M : ℕ) (l), publicBits D n ≤ M →
      (∀ i, l i ≤ M) → l (tR rB1) ≤ 1 → (compile (evalFieldsC D n)).timeBoundT l ≤ c*(M+1)^2 :=
  ⟨evaluatorReadWeight, fun D n M l size hl unit => (key_field_reads D n M size l hl unit).1⟩

/-- The four field reads together have degree at most 22 from any degree-eleven
entry store with the unary unit installed. The resulting tape lengths retain degree eleven. -/
theorem key_fields_upper (b : ℕ) (l : ℕ → Fin 105 → ℕ)
    (h : PolyCost (fun n => supB (l n)) 11) (one : ∀ n, l n (tR rB1) ≤ 1) :
    let p n := compile (evalFieldsC (dimensions b n) n)
    PolyCost (fun n => (p n).timeBoundT (l n)) 22 ∧
      PolyCost (fun n => supB ((p n).lenBoundT (l n))) 11 := by
  intro p
  let cap n := max (supB (l n)) (publicBits (dimensions b n) n)
  have capacity : PolyCost cap 11 := h.max (public_degree b)
  have result n := key_field_reads (dimensions b n) n (cap n) (Nat.le_max_right ..)
    (l n) (fun j => (le_supB _ j).trans (Nat.le_max_left ..)) (one n)
  exact ⟨((PolyCost.const evaluatorReadWeight).mul ((capacity.add (PolyCost.const 1)).pow 2)).mono
    (fun n => (result n).1), capacity.mono fun n => Finset.sup_le fun j _ => (result n).2.1 j⟩

private theorem offset_lower (b n : ℕ) :
    n^11 ≤ ((publicFieldLengths (dimensions b n) n).take 5).sum := by
  let D := dimensions b n
  let a := codecSize (FixedEnc.fun (α := Fin n) (FixedEnc.fun (α := Dig D.K)
    (matE D (Fin 2) (Col D.K))))
  have sum : a ≤ ((publicFieldLengths D n).take 5).sum :=
    List.le_sum_of_mem (by simp [publicFieldLengths,a])
  apply (layer_matrix_floor b n).trans (_root_.le_trans _ sum)
  change n*(4*D.N*D.K^4) ≤ a
  simp only [a,codecSize,Dig,Col,Enum.length_prod,len_fin]
  ring_nf
  omega

private theorem last_field_floor (D : Dims) (off len : ℕ) (w : St)
    (one : w rB1 = [false]) (l) (fit : Fits (enc D.N D.K w) l) :
    off^2 ≤ (compile (readFieldC 17 1 off len)).timeBoundT l := by
  let pre := Code.seq (.cp 29 17) (natC 30 rB1 off)
  let v := (compile pre).lenBoundT l
  have out := (compile pre).lenBoundT_spec l _ fit (enc D.N D.K (exec D.N D.K pre w))
    (by rw [law_compile D.N_pos D.K_pos]; simp)
  have bit : (exec D.N D.K (.cp 29 17) w) rB1 = [false] := by
    simpa [exec_cp] using one
  have offset : off ≤ v (tR 30) := by
    have h := out (tR 30)
    simpa only [pre,exec_seq,MVM.enc,encX_tR,exec_natC 30 rB1 (by decide) off _ bit,
      Function.update_self,List.length_replicate] using h
  have drop : (v (tR 30))^2 ≤ (compile (.drop 29 30)).timeBoundT v :=
    drop_template_clock_lower (fun i => v (fDr 29 30 i))
  exact ((Nat.pow_le_pow_left offset 2).trans drop).trans
    ((Nat.le_add_right ..).trans ((Nat.le_add_left ..).trans (Nat.le_add_left ..)))

/-- Reaching the automorphism field skips all layer-input matrices. The squared
offset is charged even for an empty source on a well-formed VM store. -/
theorem key_fields_lower (b n : ℕ) (w : St) (one : w rB1 = [false]) (l)
    (fit : Fits (enc (dimensions b n).N (dimensions b n).K w) l) :
    n^22 ≤ (compile (evalFieldsC (dimensions b n) n)).timeBoundT l := by
  let D := dimensions b n
  let pre := Code.seq (readPublicFieldC D n 2 1)
    (.seq (readPublicFieldC D n 4 3) (readPublicFieldC D n 0 4))
  let v := exec D.N D.K pre w
  have fit' := (compile pre).lenBoundT_spec l _ fit (enc D.N D.K v)
    (by rw [law_compile D.N_pos D.K_pos]; simp [v])
  have bit : v rB1 = [false] := (exec_writes pre w rB1 (by
    simp only [pre,Code.writes,readPublicFieldC_frame D n _ _ rB1 (by decide) (by decide)
      (by decide : rB1 ≠ 2),readPublicFieldC_frame D n _ _ rB1 (by decide) (by decide)
      (by decide : rB1 ≠ 4),readPublicFieldC_frame D n _ _ rB1 (by decide) (by decide)
      (by decide : rB1 ≠ 0),Bool.false_or])).trans one
  have h := last_field_floor D ((publicFieldLengths D n).take 5).sum
    ((publicFieldLengths D n).getD 5 0) v bit _ fit'
  rw [show n^22 = (n^11)^2 by ring]
  exact ((Nat.pow_le_pow_left (offset_lower b n) 2).trans h).trans
    ((Nat.le_add_left ..).trans ((Nat.le_add_left ..).trans (Nat.le_add_left ..)))

/-- With the evaluator's unit and degree-eleven entry capacity, the physical
clock for extracting its four public-key fields has matching degree 22. -/
theorem key_fields_tight (b : ℕ) (l : ℕ → Fin 105 → ℕ) (w : ℕ → St)
    (h : PolyCost (fun n => supB (l n)) 11)
    (one : ∀ n, l n (tR rB1) ≤ 1) (unit : ∀ n, w n rB1 = [false])
    (fit : ∀ n, Fits (enc (dimensions b n).N (dimensions b n).K (w n)) (l n)) :
    TightCost (fun n => (compile (evalFieldsC (dimensions b n) n)).timeBoundT (l n))
      (.polynomial 22 (by decide)) := by
  apply TightCost.of_polynomial _ ((key_fields_upper b l h one).1.costLe (by decide)) 1
  refine Filter.Eventually.of_forall fun n => ?_
  have bound := key_fields_lower b n (w n) (unit n) (l n) (fit n)
  rw [one_mul]
  convert (show (n : ℝ)^22 ≤
    ((compile (evalFieldsC (dimensions b n) n)).timeBoundT (l n) : ℝ) from by exact_mod_cast bound) using 1
  norm_num

abbrev keyInitBits := Code.seq (.clr 6) (bitsC 5 rB1 6)

theorem key_init_unit (l : Fin 105 → ℕ) :
    (compile keyInitBits).lenBoundT l (tR rB1) = 1 := by
  let beforeEq := Code.seq (.clr 6) (.seq (.clr 5) (.seq (.clr rB1) (.eqb 5 rB1 6)))
  let v := (compile beforeEq).lenBoundT l
  let e := mkE (fEq rB1 5 6) (fEq_inj (by decide))
  change (compile (.eqb rB1 5 6)).lenBoundT v (tR rB1) = 1
  rw [compile,dite_eq_right (by decide : ¬ (rB1 = 5 ∨ rB1 = 6 ∨ (5 : Fin 64) = 6))]
  change embedF e v _ (e 2) = 1
  rw [embedF_apply_self]
  rfl

private theorem master_fields (D : Dims) (n : ℕ) (l : Fin 105 → ℕ) (M : ℕ)
    (h : supB l + (compile keyInitBits).flat.pcount ≤ M)
    (pub : codecSize (mpkEncAt D n) ≤ M) (trap : codecSize (matE D (Wb D) (Fin D.K)) ≤ M) :
    let p := compile (keyInputAt D n)
    p.timeBoundT l ≤ (compile keyInitBits).flat.pcount*(2*M+5) +
      (fieldWeight 0 17 + fieldWeight 0 16)*(M+1)^2 ∧
    (∀ i, p.lenBoundT l i ≤ M) := by
  let v := (compile keyInitBits).lenBoundT l
  have free : (compile keyInitBits).flat.LoopFree := by repeat constructor
  have tv := (XProg.timeBoundT_le_flat (compile keyInitBits) l).trans
    (Tape.Prog.timeBoundT_le_pcount _ free _ (le_supB l))
  have space : ∀ i, v i ≤ M := by
    intro i
    dsimp only [v]
    rw [← XProg.lenBoundT_flat]
    exact (Tape.Prog.lenBoundT_le_pcount _ free _ (le_supB l) i).trans h
  have loads := (serial (field 0 17 (by decide) (by decide) (Nat.zero_le M) pub)
    (field 0 16 (by decide) (by decide) pub trap)) v space (key_init_unit l).le
  refine ⟨?_,loads.2.1⟩
  have clocks : (compile (keyInputAt D n)).timeBoundT l =
      (compile keyInitBits).timeBoundT l +
      (compile (.seq (readFieldC 0 17 0 (codecSize (mpkEncAt D n)))
        (readFieldC 0 16 (codecSize (mpkEncAt D n)) (codecSize (matE D (Wb D) (Fin D.K)))))).timeBoundT v := by
    simp only [keyInputAt,bitsC,compile,XProg.timeBoundT_seq,XProg.lenBoundT,v,Nat.add_assoc]
  rw [clocks]
  exact Nat.add_le_add (tv.trans (Nat.mul_le_mul_left _ (by omega))) loads.1

/-- Cost and space of splitting the framed master key on the actual post-parser
VM store, including both binary-to-unary length computations. -/
theorem key_master_read_upper (S : ℕ) (hS : 0 < S) :
    let d t := dimensions (address S) (t+1)
    let l t := (KeyMachine.enterP (d t)).lenBoundT (keyParserOutput S hS t)
    let p t := compile (keyInputAt (d t) (t+1))
    PolyCost (fun t => (p t).timeBoundT (l t)) 22 ∧
      PolyCost (fun t => supB ((p t).lenBoundT (l t))) 11 := by
  intro d l p
  let b := address S
  let P t := publicBits (d t) (t+1)
  let T t := (d t).mb*((d t).K*((d t).N*(d t).K))
  have hu : PolyCost (unitSize b) 1 := ⟨b+16,fun n => by simp [unitSize]⟩
  have hn : PolyCost (fun n => (dimensions b n).N) 2 := ⟨_,ring_size_upper b⟩
  have hk : PolyCost (fun n => (dimensions b n).K) 2 := (PolyCost.const 1024).mul (hu.pow 2)
  have hm : PolyCost (fun n => (dimensions b n).mb) 4 :=
    ((PolyCost.const 3).mul (hn.mul hk)).add ((PolyCost.const 408).mul hu)
  have ht : PolyCost T 10 := (hm.mul (hk.mul (hn.mul hk))).succIndex
  have hp : PolyCost P 11 := (public_degree b).succIndex
  let Z := (compile keyInitBits).flat.pcount
  let cap t := supB (l t) + Z + P t + T t
  have hc : PolyCost cap 11 := ((((key_entry_bounds S hS).2.add (PolyCost.const Z)).add hp).add ht)
  have cert t := master_fields (d t) (t+1) (l t) (cap t)
    (by dsimp only [cap,Z]; omega)
    (by change EncW.fixedSize (mpkEncAt (d t) (t+1)) ≤ cap t; rw [public_size]; dsimp only [cap,P]; omega)
    (by change (Enum.list (α := Fin (d t).mb)).length *
          ((Enum.list (α := Fin (d t).K)).length * _) ≤ _
        simp only [len_fin]; dsimp only [cap,T]; omega)
  refine ⟨(((PolyCost.const Z).mul (((PolyCost.const 2).mul hc).add (PolyCost.const 5))).add
    ((PolyCost.const _).mul ((hc.add (PolyCost.const 1)).pow 2))).mono (fun t => (cert t).1),?_⟩
  exact hc.mono fun t => Finset.sup_le fun j _ => (cert t).2 j

end AdvancedEncryption.ExpLUT.LayerFamily
