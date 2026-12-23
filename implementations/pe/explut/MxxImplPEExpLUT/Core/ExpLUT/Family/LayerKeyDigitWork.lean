import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerKeyDigitsSpace
import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerCorrectionPass

namespace AdvancedEncryption.ExpLUT.LayerFamily
open SigabaNeo SigabaNeo.Tape SigabaNeo.Tape.MVM AdvancedEncryption.ExpLUT.Prog

private abbrev Bounds := Fin 105 → ℕ
private abbrev out (p : Code) := (compile p).lenBoundT
private abbrev fits (v : Bounds) (M : ℕ) := ∀ i, v i ≤ M

private theorem keep (p : Code) (r : Fin 64) (h : p.writes r = false) (v : Bounds) :
    out p v (tR r) = v (tR r) := XProg.lenBoundT_of_preserves _ _ (preserves_compile p r h) _
private theorem word (p : Code) (v : Bounds) : out p v 37 = v 37 :=
  XProg.lenBoundT_of_preserves _ _ (compile_preserves_word p) _

/-- A counted loop permits an additive increase in the maximum length per tick;
the physical length transformer also includes all intermediate iteration bounds. -/
private theorem loop_space (counter : Fin 64) (p : Code) (δ : ℕ) (I : Bounds → Prop)
    (down : ∀ {u v}, (∀ j, u j ≤ v j) → I v → I u)
    (body : ∀ v m, fits v m → I v → fits (out p v) (m+δ) ∧ I (out p v))
    (v : Bounds) (m : ℕ) (fit : fits v m) (hv : I v) :
    fits (out (.rep counter p) v) (m+v (tR counter)*δ) := by
  let step := XProg.loopStepT (tR counter) (compile p)
  have inv (j : ℕ) : fits (step^[j] v) (m+j*δ) ∧ I (step^[j] v) := by
    induction j with
    | zero => simpa using And.intro fit hv
    | succ j ih =>
      let u := step^[j] v
      have tail := tailB_le (tR counter) u
      rw [Function.iterate_succ_apply',Nat.succ_mul,←Nat.add_assoc]
      exact body _ _ (fun i => (tail i).trans (ih.1 i)) (down tail ih.2)
  apply Tape.iterSupT_le (g := step)
  intro j hj i
  exact ((inv j).1 i).trans (Nat.add_le_add_left (Nat.mul_le_mul_right δ hj) m)

private theorem append_space (r s : Fin 64) (v : Bounds) (m k : ℕ)
    (fit : fits v m) (width : v (tR s) ≤ k) : fits (out (.app r s) v) (m+k) :=
  (append_register_clock r s v (fun i => (fit i).trans (Nat.le_add_right m k))
    (Nat.add_le_add (fit _) width)).2.1

private theorem nongrowing (p : Code) (ng : (compile p).flat.NoGrow) (v : Bounds) (m : ℕ)
    (fit : fits v m) : fits (out p v) m := by
  change fits ((compile p).lenBoundT v) m
  rw [← XProg.lenBoundT_flat]
  exact Tape.Sym.lenBoundT_le_const _ ng fit

set_option maxHeartbeats 550000

theorem digit_queue_work_space (v : Bounds) (m R : ℕ) (fit : fits v m)
    (unit : v (tR rB1) ≤ 1) (hw : v 37 ≤ R) :
    fits (out digQC v) (m+v (tR rCK)*(R+1)) := by
  let pre := Code.seq (.clr rZq) (.clr rU)
  let u := out pre v
  let I (x : Bounds) := x 37 ≤ R ∧ x (tR rB1) ≤ 1
  have h := loop_space rCK digQBody (R+1) I (fun le hi => ⟨(le _).trans hi.1,(le _).trans hi.2⟩)
    (fun x m hx hi => by
      let op := Code.op .dig rTd rY rU
      let y := out op x
      let add := Code.app rZq rTd
      let z := out add y
      have opFit := nongrowing op (by decide +kernel) x m hx
      have width := (register_width op (tR rTd) 37 (by decide +kernel) x).le.trans hi.1
      have fitZ := append_space rZq rTd y m R opFit width
      have one : z (tR rB1) ≤ 1 := ((keep add _ (by decide) y).trans (keep op _ (by decide) x)).le.trans hi.2
      refine ⟨?_,(word digQBody x).le.trans hi.1,(keep digQBody _ (by decide) x).le.trans hi.2⟩
      rw [←Nat.add_assoc]
      exact append_space rU rB1 z _ 1 fitZ one)
    u m (nongrowing pre (by decide +kernel) v m fit)
    ⟨(word pre v).le.trans hw,(keep pre _ (by decide) v).le.trans unit⟩
  rwa [show u (tR rCK) = v (tR rCK) from keep pre _ (by decide) v] at h

/-- All 105 tapes of the compiled digit decomposition fit the entry ceiling plus
the row count times the extra storage for one row. -/
theorem digit_rows_work_space (v : Bounds) (m K R : ℕ) (fit : fits v m)
    (unit : v (tR rB1) ≤ 1) (hw : v 37 ≤ R) (hk : v (tR rQk) ≤ K) :
    fits (out decRowsC v) (m+v (tR rQc)*(K*(R+1)+K*R)) := by
  let pre := Code.clr rDq
  let u := out pre v
  let I (x : Bounds) := x 37 ≤ R ∧ x (tR rB1) ≤ 1 ∧ x (tR rQk) ≤ K
  have h := loop_space rQc decRowBodyC (K*(R+1)+K*R) I
    (fun le hi => ⟨(le _).trans hi.1,(le _).trans hi.2.1,(le _).trans hi.2.2⟩)
    (fun x m hx hi => by
      let prep := Code.seq decRowLoadC (.op .sub rY rQx rIa)
      let y := out prep x
      let z := out digQC y
      have count : y (tR rCK) ≤ K := (register_width prep _ _ (by decide +kernel) x).le.trans hi.2.2
      have w := (word prep x).le.trans hi.1
      have yd := digit_queue_work_space y m R (nongrowing prep (by decide +kernel) x m hx)
        ((keep prep _ (by decide) x).le.trans hi.2.1) w
      have fitZ : fits z (m+K*(R+1)) := fun i =>
        (yd i).trans (Nat.add_le_add_left (Nat.mul_le_mul_right _ count) _)
      have row := (digit_queue_width y).trans (Nat.mul_le_mul count w)
      refine ⟨?_,(word decRowBodyC x).le.trans hi.1,(keep decRowBodyC _ (by decide) x).le.trans hi.2.1,
        (keep decRowBodyC _ (by decide) x).le.trans hi.2.2⟩
      rw [←Nat.add_assoc]
      exact append_space rDq rZq z _ _ fitZ row)
    u m (nongrowing pre (by decide +kernel) _ _ fit)
    ⟨(word pre v).le.trans hw,(keep pre _ (by decide) v).le.trans unit,(keep pre _ (by decide) v).le.trans hk⟩
  rwa [show u (tR rQc) = v (tR rQc) from keep pre _ (by decide) v] at h

private theorem target_space (D : Dims) (n m : ℕ) (v : Bounds) (fit : fits v m) (unit : v (tR rB1) ≤ 1)
    (offset : mpkDOffset D n ≤ m) (pad : ((setting D).E.W-1)*(D.N*D.K) ≤ m) :
    fits (out (targetC D n) v) (m+((setting D).E.W-1)*(D.N*D.K)) := by
  let x := out (.cp 0 14) v
  have fx := nongrowing (.cp 0 14) (by decide +kernel) v m fit
  let h := unary_offset_clock 2 rB1 (by decide) m _ offset x fx
    ((keep (.cp 0 14) _ (by decide) v).le.trans unit)
  let mid := Code.seq (.drop 0 2) (.seq (.cp 3 rZ) (.seq (.mvR 3 0) (.cp rQa 3)))
  let y := out mid (out (natC 2 rB1 (mpkDOffset D n)) x)
  have fy := nongrowing mid (by decide +kernel) _ m h.2.1
  have one : y (tR rB1) ≤ 1 := ((keep mid _ (by decide) _).trans
    ((keep _ _ (natC_writes 2 rB1 _ _ (by decide : rB1 ≠ 2)) x).trans (keep (.cp 0 14) _ (by decide) v))).le.trans unit
  let padLen := ((setting D).E.W-1)*(D.N*D.K)
  let z := out (natC 2 rB1 padLen) y
  obtain ⟨_,fz,width⟩ := unary_offset_clock 2 rB1 (by decide) m padLen pad y fy one
  exact append_space rQa 2 z m padLen fz width

private noncomputable def digitTailLimit (D : Dims) (n m : ℕ) :=
  let W := (setting D).E.W
  let R := D.N*D.K
  (m + publicBits D n + W*R + W + D.K + W*R) + W*(D.K*(R+1)+D.K*R)

/-- Once the public rows have been computed, all work tapes used for reading the target,
initializing counters and decomposing digits fit an explicit additive allowance. -/
theorem key_digits_work_space (D : Dims) (n : ℕ) (l : Bounds) (m : ℕ)
    (rows : fits (out (publicRowsC D) l) m) (unit : l (tR rB1) ≤ 1) (hw : l 37 ≤ D.N*D.K) :
    fits (out (keyDigitsC D n) l) (digitTailLimit D n m) := by
  let W := (setting D).E.W
  let R := D.N*D.K
  let base := m + publicBits D n + W*R + W + D.K
  let limit := base + W*R
  let v := out (publicRowsC D) l
  let tgt := targetC D n
  let x := out (.cp rQb 15) (out tgt v)
  have vunit := (keep (publicRowsC D) _ (publicRowsC_frame D rB1 (by tauto)) l).le.trans unit
  have offset : mpkDOffset D n ≤ publicBits D n := (Nat.sub_le ..).trans_eq (public_size D n)
  have pad : (W-1)*R ≤ W*R := Nat.mul_le_mul_right _ (Nat.sub_le ..)
  have fy := target_space D n base v (fun j => (rows j).trans (by dsimp only [base]; omega))
    vunit (offset.trans (by dsimp only [base]; omega)) (pad.trans (by dsimp only [base]; omega))
  have fx : fits x limit := nongrowing (.cp rQb 15) (by decide +kernel) _ _
    (fun i => (fy i).trans (Nat.add_le_add_left pad _))
  have xunit : x (tR rB1) ≤ 1 := ((keep (.cp rQb 15) _ (by decide) _).trans
    (keep tgt _ (targetC_frame D n rB1 (by decide) (by decide) (by decide) (by decide)) v)).le.trans vunit
  let rowLit := natC rQc rB1 W
  let digitLit := natC rQk rB1 D.K
  let y := out rowLit x
  let u := out digitLit y
  obtain ⟨_,fy,cy⟩ := unary_offset_clock rQc rB1 (by decide) limit W
    (by dsimp only [limit,base]; omega) x fx xunit
  have one := (keep rowLit _ (natC_writes _ _ _ _ (by decide : rB1 ≠ rQc)) x).le.trans xunit
  obtain ⟨_,fu,cu⟩ := unary_offset_clock rQk rB1 (by decide) limit D.K
    (by dsimp only [limit,base]; omega) y fy one
  have count := (keep digitLit _ (natC_writes _ _ _ _ (by decide : rQc ≠ rQk)) y).le.trans cy
  have bit : u 37 ≤ R := ((word digitLit y).trans ((word rowLit x).trans
    ((word (.cp rQb 15) _).trans ((word tgt v).trans (word (publicRowsC D) l))))).le.trans hw
  have all := digit_rows_work_space u limit D.K R fu
    ((keep digitLit _ (natC_writes _ _ _ _ (by decide : rB1 ≠ rQk)) y).le.trans one) bit cu
  intro j
  exact (all j).trans (Nat.add_le_add_left (Nat.mul_le_mul_right _ count) limit)

theorem digit_limit_upper (b : ℕ) (cap : ℕ → ℕ) (hc : PolyCost cap 11) :
    PolyCost (fun t => digitTailLimit (dimensions b (t+1)) (t+1) (cap t)) 11 := by
  have hn₀ : PolyCost (fun n => (dimensions b n).N) 2 := ⟨_,ring_size_upper b⟩
  have hu : PolyCost (unitSize b) 1 := ⟨b+16,fun n => by simp [unitSize]⟩
  have hk := ((PolyCost.const 1024).mul (hu.pow 2)).succIndex
  have r := hn₀.succIndex.mul hk
  let w := PolyCost.const (2^b)
  have wr := w.mul r
  have base := ((((hc.add (public_degree b).succIndex).add wr).add w).add hk).add wr
  exact base.add (w.mul ((hk.mul (r.add (PolyCost.const 1))).add (hk.mul r)))

/-- The actual correction-entry bound follows from a bound at the public-row output.
This includes the copy to the saved digit tape and clearing the correction accumulator. -/
theorem key_correction_entry_of_public_rows (S : ℕ) (hS : 0 < S) :
    let b := address S
    let D t := dimensions b (t+1)
    let bits t := boxBits b (t+1)
    let input := keyCandidateInput S hS
    let v t := out (candidateC (D t) (bits t)) (input t)
    PolyCost (fun t => supB (out (publicRowsC (D t)) (v t))) 11 →
    PolyCost (fun t => supB (correctionEntry (D t) (t+1) (bits t) (input t))) 11 := by
  intro b D bits input v rows
  apply (digit_limit_upper b _ rows).mono
  intro t
  let d := D t
  let digits := keyDigitsC d (t+1)
  let m := supB (out (publicRowsC d) (v t))
  have unit := (correction_entry_templates d (t+1) (bits t) (input t) []).1
  change out (.clr 18) (out (.cp 17 rDq) (out digits (v t))) (tR rB1) = 1 at unit
  rw [keep (.clr 18) _ (by decide),keep (.cp 17 rDq) _ (by decide),
    keep digits _ (keyDigitsC_frame d (t+1) rB1 (by tauto))] at unit
  have hw : (v t) 37 = d.N*d.K := (word (candidateC d (bits t)) (input t)).trans (key_candidate_word S hS t)
  have h := key_digits_work_space d (t+1) (v t) m (le_supB _) unit.le hw.le
  let tailCode := Code.seq (.cp 17 rDq) (.clr 18)
  exact Tape.Prog.supB_le_of (nongrowing tailCode (by decide +kernel) (out digits (v t)) _ h)

private theorem prefix_space (n m : ℕ) (v : Bounds) (fit : fits v m)
    (unit : v (tR rB1) ≤ 1) (room : n ≤ m) : fits (out (prefixC n) v) m := by
  have lit := unary_offset_clock 2 rB1 (by decide) m n room v fit unit
  exact nongrowing (.seq (takeC 3 0 2) (.cp 0 3)) (by decide +kernel) _ _ lit.2.1

private theorem gather_space (N K m : ℕ) (js : List ℕ) (v : Bounds)
    (fit : fits v m) (one : v (tR rB1) ≤ 1) (off : ∀ j ∈ js, j*(N*K) ≤ m)
    (space : js.length*v (tR rZ) ≤ m) : fits (out (gatherC N K js) v) m := by
  let u := out (.clr 4) v
  have empty : u (tR 4) = 0 := by
    change Function.update v (tR 4) 0 (tR 4) = 0
    exact Function.update_self ..
  exact (gather_clock_upper N K m js u (nongrowing (.clr 4) (by decide +kernel) _ _ fit) off
    ((keep (.clr 4) _ (by decide) v).le.trans one)
    (by rw [empty,Nat.zero_add,show u (tR rZ) = v (tR rZ) from keep (.clr 4) _ (by decide) v]; exact space)).2

private theorem selected_space {α β : Type} [Encode.Enum α] [Encode.Enum β] [DecidableEq β]
    (N K m : ℕ) (select : α → β) (v : Bounds) (fit : fits v m) (unit : v (tR rB1) ≤ 1)
    (source : (Encode.Enum.list (α := β)).length*(N*K) ≤ m)
    (words : (Encode.Enum.list (α := α)).length*v (tR rZ) ≤ m) :
    fits (out (gatherC N K (Encode.Enum.list.map (Encode.Enum.index ∘ select))) v) m := by
  apply gather_space N K m _ v fit unit _ (by simpa only [List.length_map] using words)
  intro j mem
  obtain ⟨a,_,rfl⟩ := List.mem_map.mp mem
  exact (Nat.mul_le_mul_right _ (Encode.Enum.index_lt (select a)).le).trans source

private theorem aut_gathered_space (n k R m : ℕ) (v : Bounds) (fit : fits v m)
    (unit : v (tR rB1) ≤ 1) (bits : v 37 ≤ R) (nn : n ≤ m) (kk : k ≤ m) (room : n*R ≤ m) :
    fits (out (autGatheredC n k) v) (m+m) := by
  let x := out (.cp rQa 4) v
  let y := out (natC rQc rB1 n) x
  let u := out (natC rQk rB1 k) y
  have fx := nongrowing (.cp rQa 4) (by decide +kernel) v m fit
  have one := (keep (.cp rQa 4) _ (by decide) v).le.trans unit
  obtain ⟨_,fy,cy⟩ := unary_offset_clock rQc rB1 (by decide) m n nn x fx one
  obtain ⟨_,fu,_⟩ := unary_offset_clock rQk rB1 (by decide) m k kk y fy
    ((keep _ _ (natC_writes rQc rB1 n _ (by decide : rB1 ≠ rQc)) x).le.trans one)
  have count := (keep _ _ (natC_writes rQk rB1 k _ (by decide : rQc ≠ rQk)) y).le.trans cy
  have w : u 37 ≤ R := ((word _ y).trans ((word _ x).trans (word (.cp rQa 4) v))).le.trans bits
  have a := correction_aut_queue (m+m) R u (fun j => (fu j).trans (Nat.le_add_right ..)) w
    (Nat.add_le_add (fu _) ((Nat.mul_le_mul_right _ count).trans room))
  exact nongrowing (.cp 4 rQa) (by decide +kernel) _ _ a.2

/-- Bound for the executable positive public-coefficient stream, including indexed
reads, row automorphisms and the branch that takes coefficients from the evaluator. -/
theorem positive_coeff_space (D : Dims) (i : Fin (setting D).E.W) (m : ℕ) (v : Bounds)
    (fit : fits v m) (unit : v (tR rB1) ≤ 1) (zw : v (tR rZ) ≤ D.N*D.K) (bits : v 37 ≤ D.N*D.K)
    (source : bhPrefixLength D ≤ m) (count : (Encode.Enum.list (α := BHRow D)).length ≤ m)
    (row : (Encode.Enum.list (α := BHRow D)).length*(D.N*D.K) ≤ m)
    (exponent : 2*D.N ≤ m) (pad : 2*D.K*(D.N*D.K) ≤ m) :
    fits (out (positiveCoeffC D i) v) ((m+m)+(m+m)) := by
  classical
  let n := (Encode.Enum.list (α := BHRow D)).length
  let pre := prefixC (bhPrefixLength D)
  let x := out pre v
  have fx := prefix_space _ m v fit unit source
  have saved (r : Fin 64) (hr : r = rB1 ∨ r = rZ) : x (tR r) = v (tR r) :=
    keep pre r (prefixC_preserves _ r (by rcases hr with rfl|rfl <;> decide)
      (by rcases hr with rfl|rfl <;> decide) (by rcases hr with rfl|rfl <;> decide)) v
  let select := bhSelection D
  let js := Encode.Enum.list.map (Encode.Enum.index ∘ select)
  let g := gatherC D.N D.K js
  let y := out g x
  have len : js.length = n := List.length_map _
  have fg := selected_space D.N D.K m select x fx ((saved _ (Or.inl rfl)).le.trans unit) source
    ((Nat.mul_le_mul_left _ ((saved _ (Or.inr rfl)).le.trans zw)).trans row)
  have one := (keep g rB1 (gatherC_preserves _ _ _ _ (by decide) (by decide) (by decide) (by decide)) x).le.trans
    ((saved _ (Or.inl rfl)).le.trans unit)
  have aut := aut_gathered_space js.length (rowExponent D i.val) (D.N*D.K) m y fg one
    (((word g x).trans (word pre v)).le.trans bits) (len.le.trans count) ((rowExponent_lt ..).le.trans exponent)
    ((Nat.mul_le_mul_right _ len.le).trans row)
  let u := out (mpkBHC D i.val) v
  have fu : fits u (m+m) := by
    unfold u mpkBHC gatherBHC gatherAutC
    exact aut
  let z := out (.cp 0 8) u
  have fz := nongrowing (.cp 0 8) (by decide +kernel) u _ fu
  have uz : z (tR rB1) ≤ 1 := ((keep (.cp 0 8) _ (by decide) u).trans
    (keep _ _ (mpkBHC_preserves_inputs D i.val rB1 (by tauto)) v)).le.trans unit
  have af (first : Bool) : fits (out (appendAFC D.N D.K first) z) ((m+m)+(m+m)) := by
    cases first with
    | false =>
      have h := unary_offset_clock 6 rB1 (by decide) (m+m) _ (pad.trans (Nat.le_add_right ..)) z fz uz
      exact append_space 4 6 _ _ _ h.2.1 (h.2.1 _)
    | true =>
      have h := prefix_space _ (m+m) z fz uz (pad.trans (Nat.le_add_right ..))
      exact append_space 4 0 _ _ _ h (h _)
  exact af _

private abbrev oneBits := Code.seq (.clr 5) (bitsC 6 7 5)
private def oneOverhead := (compile oneBits).flat.pcount

private theorem ring_one_space (N K m : ℕ) (v : Bounds) (fit : fits v m) (unit : v (tR rB1) ≤ 1)
    (room : N*K ≤ m) (pos : 0 < N*K) :
    let M := m+oneOverhead+N*K
    fits (out (ringOneC N K) v) M ∧ out (ringOneC N K) v (tR 7) ≤ N*K := by
  intro M
  let x := out oneBits v
  have fx : fits x (m+oneOverhead) := by
    change fits ((compile oneBits).lenBoundT v) _
    rw [← XProg.lenBoundT_flat]
    exact Tape.Prog.lenBoundT_le_pcount _ (show (compile oneBits).flat.LoopFree by repeat constructor) _ fit
  let pre := Code.seq (.clr 5) (.seq (.clr 6) (.clr 7))
  let eq := Code.eqb 6 7 5
  have first : out eq (out pre v) (tR 6) = 1 := by
    let e := mkE (fEq 6 7 5) (fEq_inj (by decide))
    change (compile (.eqb 6 7 5)).lenBoundT _ (e 2) = 1
    rw [compile,dite_eq_right (by decide : ¬ ((6 : Fin 64) = 7 ∨ (6 : Fin 64) = 5 ∨ (7 : Fin 64) = 5))]
    change embedF e _ _ (e 2) = 1
    rw [embedF_apply_self]; rfl
  have bit : x (tR 6) = 1 := (keep (.eqb 7 6 5) 6 (by decide) (out eq (out pre v))).trans first
  let lit := natC 7 rB1 (N*K-1)
  let y := out lit x
  have u := (keep oneBits _ (by decide) v).le.trans unit
  obtain ⟨_,fy,w⟩ := unary_offset_clock 7 rB1 (by decide) (m+oneOverhead) (N*K-1)
    ((Nat.sub_le ..).trans (room.trans (Nat.le_add_right ..))) x fx u
  have old : y (tR 6) = 1 := (keep lit 6 (natC_writes _ _ _ _ (by decide)) x).trans bit
  have sum : y (tR 6)+y (tR 7) ≤ N*K := by
    change y (tR 7) ≤ N*K-1 at w
    rw [old]; omega
  let z := out (.app 6 7) y
  obtain ⟨_,fz,len⟩ := append_register_clock 6 7 y
    (fun j => (fy j).trans (Nat.le_add_right (m+oneOverhead) (N*K))) (sum.trans (Nat.le_add_left ..))
  exact ⟨nongrowing (.cp 7 6) (by decide +kernel) z M fz,
    (register_width (.cp 7 6) (tR 7) (tR 6) (by decide +kernel) z).le.trans (len.trans sum)⟩

theorem powers_space (v : Bounds) (m R : ℕ) (fit : fits v m)
    (seven : v (tR 7) ≤ R) (hw : v 37 ≤ R) :
    fits (out powersC v) (m+v (tR 2)*R) := by
  let clr := Code.clr 4
  let u := out clr v
  let I (x : Bounds) := x (tR 7) ≤ R ∧ x 37 ≤ R
  have h := loop_space 2 powersBody R I (fun le hi => ⟨(le _).trans hi.1,(le _).trans hi.2⟩)
    (fun x k hx hi => by
      let y := out (.app 4 7) x
      let op := Code.op .add 7 7 7
      have space := append_space 4 7 x k R hx hi.1
      exact ⟨nongrowing op (by decide +kernel) y _ space,
        (register_width op (tR 7) 37 (by decide +kernel) y).le.trans ((word (.app 4 7) x).le.trans hi.2),
        (word powersBody x).le.trans hi.2⟩)
    u m (nongrowing clr (by decide +kernel) _ _ fit)
    ⟨(keep clr 7 (by decide) v).le.trans seven,(word clr v).le.trans hw⟩
  rwa [show u (tR 2) = v (tR 2) from keep clr _ (by decide) v] at h

theorem copies_space (v : Bounds) (m : ℕ) (fit : fits v m) :
    fits (out (repAppC 2 4 7) v) (m+v (tR 2)*m) :=
  loop_space 2 (.app 4 7) m (fun x => x (tR 7) ≤ m) (fun le hi => (le _).trans hi)
    (fun x k hx hi => ⟨append_space 4 7 x k m hx hi,(keep (.app 4 7) 7 (by decide) x).le.trans hi⟩) v m fit (fit _)

theorem ring_one_width (N K : ℕ) (v : Bounds) (unit : v (tR rB1) ≤ 1)
    (pos : 0 < N*K) : out (ringOneC N K) v (tR 7) ≤ N*K :=
  (ring_one_space N K (supB v + N*K) v (fun i => (le_supB _ i).trans (Nat.le_add_right ..))
    unit (Nat.le_add_left ..) pos).2

private def negativeLimit (N K helpers m : ℕ) :=
  let R := N*K
  let c := m+oneOverhead+R+K*R+K*R
  c+helpers*c

theorem negative_coeff_space (N K helpers m : ℕ) (v : Bounds) (fit : fits v m)
    (unit : v (tR rB1) ≤ 1) (hw : v 37 ≤ N*K) (pos : 0 < N*K)
    (wordRoom : N*K ≤ m) (kr : K ≤ m) (hr : helpers ≤ m) (krw : K*(N*K) ≤ m) :
    fits (out (negativeReadyC N K helpers) v) (negativeLimit N K helpers m) := by
  let R := N*K
  let c := m+oneOverhead+R
  let M := c+K*R+K*R
  let one := ringOneC N K
  let x := out one v
  obtain ⟨fx,wx⟩ := ring_one_space N K m v fit unit wordRoom pos
  have oneX := (keep one rB1 (by
    simp only [one,ringOneC,Code.writes,natC_writes 7 rB1 _ rB1 (by decide),bitsC]; decide) v).le.trans unit
  have mc : m ≤ c := (Nat.le_add_right ..).trans (Nat.le_add_right ..)
  let kLit := natC 2 rB1 K
  let y := out kLit x
  obtain ⟨_,fy,cy⟩ := unary_offset_clock 2 rB1 (by decide) c K (kr.trans mc) x fx oneX
  let z := out powersC y
  have seven := (keep kLit 7 (natC_writes _ _ _ _ (by decide)) x).le.trans wx
  have fz := powers_space y c R fy seven (((word kLit x).trans (word one v)).le.trans hw)
  have small : fits z (c+K*R) := fun j => (fz j).trans (Nat.add_le_add_left (Nat.mul_le_mul_right _ cy) _)
  have oneZ := ((keep powersC rB1 (by decide) y).trans
    (keep kLit rB1 (natC_writes _ _ _ _ (by decide)) x)).le.trans oneX
  let p := natC 6 rB1 (K*R)
  let a := out p z
  obtain ⟨_,fa,na⟩ := unary_offset_clock 6 rB1 (by decide) (c+K*R) (K*R)
    (krw.trans (mc.trans (Nat.le_add_right ..))) z small oneZ
  let add := Code.app 4 6
  let save := Code.seq (.cp 7 4) (.clr 4)
  let u := out save (out add a)
  have fu := nongrowing save (by decide +kernel) (out add a) M (append_space 4 6 a _ (K*R) fa na)
  have oneU := ((keep save rB1 (by decide) _).trans ((keep add rB1 (by decide) a).trans
    (keep p rB1 (natC_writes _ _ _ _ (by decide)) z))).le.trans oneZ
  let hLit := natC 2 rB1 helpers
  let e := out hLit u
  obtain ⟨_,fe,ce⟩ := unary_offset_clock 2 rB1 (by decide) M helpers
    (hr.trans (mc.trans ((Nat.le_add_right ..).trans (Nat.le_add_right ..)))) u fu oneU
  intro j
  exact (copies_space e M fe j).trans (Nat.add_le_add_left (Nat.mul_le_mul_right _ ce) M)

open SigabaNeo.Encode

private abbrev words (α : Type) [Enum α] := (Enum.list (α := α)).length
private abbrev positive (D : Dims) := PublicPos (Wb D) (Jh D) (setting D).τ
private abbrev negative (D : Dims) := Jh D × Col (setting D).τ
private noncomputable def rowReserve (D : Dims) :=
  let R := D.N*D.K
  oneOverhead + R + D.K + words (Jh D) + bhPrefixLength D + words (BHRow D) +
    words (BHRow D)*R + 2*D.N + 2*D.K*R + nPI D*R +
    words (positive D) + words (positive D)*R + words (negative D) + words (negative D)*R

private abbrev rowFactor (D : Dims) := 8+words (Jh D)*8
private abbrev templates (D : Dims) (l : Bounds) :=
  l (tR rB1) ≤ 1 ∧ l (tR rZ) ≤ D.N*D.K ∧ l 37 ≤ D.N*D.K
private def boundedCode (D : Dims) (p : Code) (m M : ℕ) : Prop :=
  ∀ l, fits l m → templates D l → fits (out p l) M ∧ templates D (out p l)

private theorem compose {D p q a b c} (hp : boundedCode D p a b) (hq : boundedCode D q b c) :
    boundedCode D (.seq p q) a c := fun l fit tmp =>
  let ⟨f,t⟩ := hp l fit tmp
  hq _ f t

private theorem framed {D p m M} (hz : p.writes rZ = false) (ho : p.writes rB1 = false)
    (bound : ∀ l, fits l m → templates D l → fits (out p l) M) : boundedCode D p m M :=
  fun l fit t => ⟨bound l fit t,(keep p _ ho l).le.trans t.1,(keep p _ hz l).le.trans t.2.1,
    (word p l).le.trans t.2.2⟩

private theorem fixedCode {D p m} (h : (compile p).flat.NoGrow) (hz : p.writes rZ = false)
    (ho : p.writes rB1 = false) : boundedCode D p m m :=
  framed hz ho fun l fit _ => nongrowing p h l m fit

private theorem public_row_space (D : Dims) (i : Fin (setting D).E.W) (m : ℕ) (room : rowReserve D ≤ m) :
    boundedCode D (publicRowC D i) m (rowFactor D*m) := by
  classical
  let R := D.N*D.K
  let H := words (Jh D)
  let M := rowFactor D*m
  have sizes : oneOverhead ≤ m ∧ R ≤ m ∧ D.K ≤ m ∧ H ≤ m ∧ bhPrefixLength D ≤ m ∧
      words (BHRow D) ≤ m ∧ words (BHRow D)*R ≤ m ∧ 2*D.N ≤ m ∧ 2*D.K*R ≤ m ∧ nPI D*R ≤ m ∧
      words (positive D) ≤ m ∧ words (positive D)*R ≤ m ∧ words (negative D) ≤ m ∧ words (negative D)*R ≤ m := by
    change _ + _ + _ + _ + _ + _ + _ + _ + _ + _ + _ + _ + _ + _ ≤ m at room
    dsimp only [R,H]; omega
  obtain ⟨overhead,wr,kr,hr,src,bc,br,ex,pad,cand,cp,wp,cn,wn⟩ := sizes
  have mm : m ≤ M := Nat.le_mul_of_pos_left m (by dsimp [M,rowFactor]; omega)
  have m4 : m ≤ (m+m)+(m+m) := by omega
  have krw : D.K*R ≤ m := (Nat.mul_le_mul_right R (Nat.le_mul_of_pos_left D.K (by decide : 0 < 2))).trans pad
  have pos := framed (positiveCoeffC_frame D i rZ (by decide)) (positiveCoeffC_frame D i rB1 (by decide))
    (fun l f t => positive_coeff_space D i m l f t.1 t.2.1 t.2.2 src bc br ex pad)
  have neg : boundedCode D (negativeReadyC D.N D.K H) ((m+m)+(m+m)) M := by
    apply framed (negativeReadyC_frame _ _ _ _ (by decide : rZ ∉ ([2,4,5,6,7] : List (Fin 64))))
      (negativeReadyC_frame _ _ _ _ (by decide : rB1 ∉ ([2,4,5,6,7] : List (Fin 64))))
    intro l fit t j
    have h := negative_coeff_space D.N D.K H _ l fit t.1 t.2.2 (Nat.mul_pos D.N_pos D.K_pos)
      (wr.trans m4) (kr.trans m4) (hr.trans m4) (krw.trans m4) j
    let c := ((m+m)+(m+m))+oneOverhead+R+D.K*R+D.K*R
    have small : c ≤ 8*m := by dsimp only [c]; omega
    exact h.trans ((Nat.add_le_add small (Nat.mul_le_mul_left H small)).trans_eq (by
      change 8*m+H*(8*m) = (8+H*8)*m
      ring))
  let decEq : DecidableEq (PIdx (Wb D) (Jh D) (setting D).τ (setting D).E.W) := fun a b => Classical.propDecidable (a = b)
  have sel {α : Type} [Enum α] (f : α → PIdx (Wb D) (Jh D) (setting D).τ (setting D).E.W) (sz : words α*R ≤ m) :
      boundedCode D (gatherC D.N D.K (Enum.list.map (Enum.index ∘ f))) M M := by
    apply framed (gatherC_preserves _ _ _ rZ (by decide) (by decide) (by decide) (by decide))
      (gatherC_preserves _ _ _ rB1 (by decide) (by decide) (by decide) (by decide))
    intro l fit t
    exact selected_space _ _ _ f l fit t.1 (cand.trans mm)
      ((Nat.mul_le_mul_left _ t.2.1).trans (sz.trans mm))
  have posSel : boundedCode D (positiveGatherC D i) M M := sel (positiveSelection D i) wp
  have negSel : boundedCode D (negativeGatherC D i) M M := sel (negativeSelection D i) wn
  have lit (r : Fin 64) (n : ℕ) (hn : n ≤ M) (hz : rZ ≠ r) (ho : rB1 ≠ r) :
      boundedCode D (natC r rB1 n) M M :=
    framed (natC_writes _ _ _ _ hz) (natC_writes _ _ _ _ ho)
      (fun l f t => (unary_offset_clock _ _ ho.symm _ _ hn l f t.1).2.1)
  have counts := compose (lit rQc _ (cp.trans mm) (by decide) (by decide))
    (lit 12 _ (cn.trans mm) (by decide) (by decide))
  unfold publicRowC saveQueueC
  refine compose ?_ (compose (compose pos ?_) (compose (b := M) (compose neg ?_) (compose ?_
    (compose (compose posSel ?_) (compose (compose negSel ?_) (compose counts ?_))))))
  all_goals apply fixedCode <;> decide +kernel

private theorem reserve_upper (b : ℕ) : PolyCost (fun n => rowReserve (dimensions b n)) 8 := by
  let d := dimensions b
  have hn : PolyCost (fun n => (d n).N) 2 := ⟨_,ring_size_upper b⟩
  have hu : PolyCost (unitSize b) 1 := ⟨b+16,fun n => by simp [unitSize]⟩
  have hk : PolyCost (fun n => (d n).K) 2 := (PolyCost.const 1024).mul (hu.pow 2)
  have hm : PolyCost (fun n => (d n).mb) 4 :=
    ((PolyCost.const 3).mul (hn.mul hk)).add ((PolyCost.const 408).mul hu)
  have sum (α β : Type) [Enum α] [Enum β] : words (α ⊕ β) = words α+words β := by
    change ((Enum.list (α := α)).map Sum.inl ++ (Enum.list (α := β)).map Sum.inr).length = _
    simp [words]
  have counts (D : Dims) :
      words (Jh D) = D.b*2 ∧
      words (BHSource D) = 2*(D.mb+D.K)+(D.b*2)*(2*(2*D.K)) ∧
      words (BHRow D) = D.mb+(D.b*2)*(2*D.K) ∧
      words (positive D) = D.mb+((D.b*2)*(2*D.K)+2*D.K) ∧
      words (negative D) = (D.b*2)*(2*D.K) := by
    simp only [words,positive,negative,BHSource,BHRow,PublicPos,Wb,Jh,Col,sum,Enum.length_prod,len_fin]
    simp [setting_τ]
  have h := PolyCost.const (b*2)
  have two := PolyCost.const 2
  have r := hn.mul hk
  have neg := h.mul (two.mul hk)
  have row := hm.add neg
  have pos := hm.add (neg.add (two.mul hk))
  have src := (two.mul (hm.add hk)).add (h.mul (two.mul (two.mul hk)))
  have head := (((((PolyCost.const oneOverhead).add r).add hk).add h).add (src.mul r)).add row
  have middle := (((head.add (row.mul r)).add (two.mul hn)).add ((two.mul hk).mul r)).add ((key_coordinate_upper b).mul r)
  have ans := ((middle.add pos).add (pos.mul r)).add neg
  apply (ans.add (neg.mul r)).mono
  intro n
  let D := d n
  obtain ⟨a,c,e,f,g⟩ := counts D
  change rowReserve D ≤ _
  unfold rowReserve bhPrefixLength
  change _ + words (negative D)*(D.N*D.K) ≤ _
  simp only [a,c,e,f,g]
  exact Nat.le_refl _

private theorem public_rows_list_space (D : Dims) (is : List (Fin (setting D).E.W)) (m : ℕ) (v : Bounds)
    (fit : fits v m) (tmp : templates D v) (room : rowReserve D ≤ m) :
    fits (out (publicRowsAppendC D is) v) ((2*rowFactor D)^is.length*m) := by
  induction is generalizing v m with
  | nil =>
    simpa only [publicRowsAppendC,List.length_nil,pow_zero,one_mul] using
      (nongrowing .nop (by decide +kernel) v m fit)
  | cons i is ih =>
    let p := publicRowC D i
    let x := out p v
    let y := out (.app 15 rIa) x
    obtain ⟨fx,tx⟩ := public_row_space D i m room v fit tmp
    have fy : fits y (2*rowFactor D*m) := by
      rw [Nat.mul_assoc,two_mul]
      exact append_space 15 rIa x _ _ fx (fx _)
    have ty : templates D y := ⟨(keep (.app 15 rIa) _ (by decide) x).le.trans tx.1,
      (keep (.app 15 rIa) _ (by decide) x).le.trans tx.2.1,(word _ x).le.trans tx.2.2⟩
    have h := ih _ y fy ty (room.trans (Nat.le_mul_of_pos_left _ (by dsimp [rowFactor]; positivity)))
    rw [List.length_cons,pow_succ,Nat.mul_assoc]
    exact h

theorem public_rows_work_upper (S : ℕ) (hS : 0 < S) :
    let b := address S
    let D t := dimensions b (t+1)
    let l t := out (candidateC (D t) (boxBits b (t+1))) (keyCandidateInput S hS t)
    PolyCost (fun t => supB (out (publicRowsC (D t)) (l t))) 11 := by
  intro b D l
  let m t := supB (l t)+rowReserve (D t)
  have hm : PolyCost m 11 := (key_candidate_decoder_bounds S hS).2.add (reserve_upper b).succIndex
  apply ((PolyCost.const ((2*(8+(b*2)*8))^(2^b))).mul hm).mono
  intro t
  let d := D t
  let input := keyCandidateInput S hS t
  let bits := boxBits b (t+1)
  let digits := keyDigitsC d (t+1)
  have tmp (r : Fin 64) (hr : r = rB1 ∨ r = rZ) :
      correctionPrefix d [] (correctionEntry d (t+1) bits input) (tR r) = l t (tR r) := by
    change out (.clr 18) (out (.cp 17 rDq) (out digits (l t))) _ = _
    rw [keep (.clr 18) r (by rcases hr with rfl|rfl <;> decide),
      keep (.cp 17 rDq) r (by rcases hr with rfl|rfl <;> decide),
      keep digits r (keyDigitsC_frame d (t+1) r (by tauto))]
  obtain ⟨one,zero⟩ := correction_entry_templates d (t+1) bits input []
  rw [tmp _ (Or.inl rfl)] at one
  rw [tmp _ (Or.inr rfl)] at zero
  let start := Code.clr 15
  let x := out start (l t)
  have w : (l t) 37 = d.N*d.K := (word (candidateC d bits) input).trans (key_candidate_word S hS t)
  have tx : templates d x := ⟨((keep start _ (by decide) _).trans one).le,
    (keep start _ (by decide) _).le.trans zero,((word start _).trans w).le⟩
  have fx := nongrowing start (by decide +kernel) (l t) (m t) (fun j => (le_supB _ j).trans (Nat.le_add_right ..))
  have h := Tape.Prog.supB_le_of (public_rows_list_space d Enum.list (m t) x fx tx (Nat.le_add_left ..))
  have hj : words (Jh d) = b*2 := (Enum.length_prod.trans (congrArg₂ Nat.mul (len_fin d.b) (len_fin 2)))
  change _ ≤ (2*(8+(b*2)*8))^(2^b)*m t
  change supB (out (publicRowsAppendC d Enum.list) x) ≤ _
  have length : (Enum.list (α := Fin (setting d).E.W)).length = 2^b := len_fin _
  rw [rowFactor,hj,length] at h
  exact h

theorem key_correction_entry_space (S : ℕ) (hS : 0 < S) :
    let b := address S
    let D t := dimensions b (t+1)
    PolyCost (fun t => supB (correctionEntry (D t) (t+1) (boxBits b (t+1)) (keyCandidateInput S hS t))) 11 :=
  key_correction_entry_of_public_rows S hS (public_rows_work_upper S hS)

/-- Both bounds for the full correction pass hold on the submitted KeyGen input. -/
theorem key_correction_clock_upper (S : ℕ) (hS : 0 < S) :
    let b := address S
    let D t := dimensions b (t+1)
    let v t := correctionEntry (D t) (t+1) (boxBits b (t+1)) (keyCandidateInput S hS t)
    PolyCost (fun t => (compile (correctionAppendC (D t) Enum.list)).timeBoundT (v t)) 26 ∧
      PolyCost (fun t => supB (out (correctionAppendC (D t) Enum.list) (v t))) 11 :=
  key_correction_pass_upper S hS (key_correction_entry_space S hS)

end AdvancedEncryption.ExpLUT.LayerFamily
