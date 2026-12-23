import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerCorrectionEntry

namespace AdvancedEncryption.ExpLUT.LayerFamily
open SigabaNeo SigabaNeo.Tape SigabaNeo.Tape.MVM AdvancedEncryption.ExpLUT.Prog

private abbrev Bounds := Fin 105 → ℕ
private abbrev out (p : Code) := (compile p).lenBoundT
private theorem seq_out (p q : Code) (v : Bounds) : out (.seq p q) v = out q (out p v) := rfl
private theorem keep (p : Code) (r : Fin 64) (h : p.writes r = false) (l : Bounds) :
    out p l (tR r) = l (tR r) := XProg.lenBoundT_of_preserves _ _ (preserves_compile p r h) _
private theorem word (p : Code) (l : Bounds) : out p l 37 = l 37 :=
  XProg.lenBoundT_of_preserves _ _ (compile_preserves_word p) _
private theorem clear (r : Fin 64) (v : Bounds) : out (.clr r) v (tR r) = 0 := by
  let e := mkE (f1 (tR r)) (f1_inj _)
  change embedF e v _ (e 0) = 0
  rw [embedF_apply_self]; rfl
private theorem app (r s : Fin 64) (v : Bounds) : out (.app r s) v (tR r) ≤ v (tR r)+v (tR s) := by
  let M := supB v+(v (tR r)+v (tR s))
  have fit i : v i ≤ M := (le_supB v i).trans (Nat.le_add_right ..)
  exact (append_register_clock r s v fit (Nat.le_add_left ..)).2.2

private theorem loop_width (p : Code) (counter dest : Fin 64) (I : Bounds → Prop)
    (down : ∀ {u v}, (∀ j, u j ≤ v j) → I v → I u) (R : ℕ)
    (body : ∀ v, I v → out p v (tR dest) ≤ v (tR dest)+R ∧ I (out p v))
    (l : Bounds) (init : I l) :
    out (.rep counter p) l (tR dest) ≤ l (tR dest)+l (tR counter)*R := by
  let step := XProg.loopStepT (tR counter) (compile p)
  have inv (j : ℕ) : (step^[j] l) (tR dest) ≤ l (tR dest)+j*R ∧ I (step^[j] l) := by
    induction j with
    | zero => simpa using And.intro (Nat.le_refl (l (tR dest))) init
    | succ j ih =>
      let v := step^[j] l
      have tail := tailB_le (tR counter) v
      obtain ⟨len,ok⟩ := body _ (down tail ih.2)
      rw [Function.iterate_succ_apply',Nat.succ_mul,←Nat.add_assoc]
      exact ⟨len.trans (Nat.add_le_add_right ((tail _).trans ih.1) _),ok⟩
  change (Finset.range (l (tR counter)+1)).sup (fun j => (step^[j] l) (tR dest)) ≤ _
  apply Finset.sup_le
  intro j hj
  exact (inv j).1.trans (Nat.add_le_add_left (Nat.mul_le_mul_right R (Nat.le_of_lt_succ (Finset.mem_range.mp hj))) _)

set_option maxHeartbeats 600000

/-- Digit decomposition writes at most one physical ring word per counter tick. -/
theorem digit_queue_width (l : Bounds) : out digQC l (tR rZq) ≤ l (tR rCK)*l 37 := by
  let pre := Code.seq (.clr rZq) (.clr rU)
  let u := out pre l
  have empty : u (tR rZq) = 0 := (keep (.clr rU) rZq (by decide) _).trans (clear rZq l)
  have count : u (tR rCK) = l (tR rCK) := keep pre _ (by decide) _
  have h := loop_width digQBody rCK rZq (fun v => v 37 ≤ l 37) (fun cap h => (cap 37).trans h)
    (l 37) (fun v hw => by
      let op := Code.op .dig rTd rY rU
      let x := out op v
      have digit : x (tR rTd) = v 37 := register_width op _ _ (by decide +kernel) v
      have old : x (tR rZq) = v (tR rZq) := keep op _ (by decide) _
      have endWidth := keep (.app rU rB1) rZq (by decide) (out (.app rZq rTd) x)
      exact ⟨endWidth.le.trans ((app rZq rTd x).trans (Nat.add_le_add old.le (digit.le.trans hw))),
        (word digQBody v).le.trans hw⟩) u (word pre l).le
  rw [empty,Nat.zero_add,count] at h
  exact h

/-- The full row-major digit array contains at most one ring word for each pair
of a row and a digit, including at the compiler's worst-case tape lengths. -/
theorem digit_rows_width (l : Bounds) :
    out decRowsC l (tR rDq) ≤ l (tR rQc)*(l (tR rQk)*l 37) := by
  let pre := Code.clr rDq
  let u := out pre l
  let I (v : Bounds) := v (tR rQk) ≤ l (tR rQk) ∧ v 37 ≤ l 37
  have h := loop_width decRowBodyC rQc rDq I (fun cap h => ⟨(cap _).trans h.1,(cap _).trans h.2⟩)
    (l (tR rQk)*l 37) (fun v hv => by
      let prep := Code.seq decRowLoadC (.op .sub rY rQx rIa)
      let x := out prep v
      let y := out digQC x
      have count : x (tR rCK) = v (tR rQk) := register_width prep _ _ (by decide +kernel) v
      have bits := word prep v
      have digits : y (tR rZq) ≤ l (tR rQk)*l 37 :=
        (digit_queue_width x).trans (Nat.mul_le_mul (count.le.trans hv.1) (bits.le.trans hv.2))
      have old : y (tR rDq) = v (tR rDq) := (keep digQC _ (by decide) _).trans (keep prep _ (by decide) _)
      exact ⟨(app rDq rZq y).trans (Nat.add_le_add old.le digits),
        (keep decRowBodyC _ (by decide) v).le.trans hv.1,(word decRowBodyC v).le.trans hv.2⟩)
    u ⟨(keep pre _ (by decide) l).le,(word pre l).le⟩
  rw [show u (tR rDq) = 0 from clear rDq l,Nat.zero_add,
    show u (tR rQc) = l (tR rQc) from keep pre _ (by decide) _] at h
  exact h

private theorem unary_width (r : Fin 64) (hr : r ≠ rB1) (n : ℕ) (v : Bounds)
    (unit : v (tR rB1) ≤ 1) : out (natC r rB1 n) v (tR r) ≤ n := by
  let M := supB v + n
  exact (unary_offset_clock r rB1 hr M n (Nat.le_add_left ..) v
    (fun i => (le_supB v i).trans (Nat.le_add_right ..)) unit).2.2

/-- Both dimensions of the computed digit array come from the submitted program's
counter literals; its width does not depend on the size of its public-key input. -/
theorem key_digits_width (D : Dims) (layers : ℕ) (l : Bounds) (unit : l (tR rB1) ≤ 1) :
    out (keyDigitsC D layers) l (tR rDq) ≤ (setting D).E.W*(D.K*l 37) := by
  let pre := Code.seq (publicRowsC D) (.seq (targetC D layers) (.cp rQb 15))
  let v := out pre l
  let rows := natC rQc rB1 (setting D).E.W
  let u := out rows v
  let digits := natC rQk rB1 D.K
  let x := out digits u
  have one : v (tR rB1) ≤ 1 := (keep pre _ (by
    simp only [pre,Code.writes,publicRowsC_frame D rB1 (by tauto),
      targetC_frame _ _ _ (by decide : rB1 ≠ 0) (by decide) (by decide) (by decide)]
    decide) _).le.trans unit
  have one' := (keep rows _ (natC_writes _ _ _ _ (by decide : rB1 ≠ rQc)) v).le.trans one
  have count : x (tR rQc) ≤ (setting D).E.W :=
    (keep digits _ (natC_writes _ _ _ _ (by decide : rQc ≠ rQk)) _).le.trans
      (unary_width rQc (by decide) _ v one)
  have k := unary_width rQk (by decide) D.K u one'
  have bits : x 37 = l 37 := (word digits u).trans ((word rows v).trans (word pre l))
  exact (digit_rows_width x).trans (Nat.mul_le_mul count (Nat.mul_le_mul k bits.le))

private theorem saved_input (D : Dims) (qs : List (PIdxD D)) (v : Bounds) (r : Fin 64) (hr : r = 9 ∨ r = 16 ∨ r = 17) :
    correctionPrefix D qs v (tR r) = v (tR r) := by
  induction qs generalizing v with
  | nil => rfl
  | cons q qs ih =>
    exact (ih _).trans ((keep (.app 18 rIa) r (by rcases hr with rfl|rfl|rfl <;> decide) _).trans
      (keep (correctionCoordC D q) _ (correctionCoordC_frame D q r (by tauto)) _))

theorem key_correction_digit_space (S : ℕ) (hS : 0 < S) (count : ℕ → ℕ) :
    PolyCost (fun t => let n := t+1; let b := address S; let D := dimensions b n
      correctionPrefix D (SigabaNeo.Encode.Enum.list.take (count t))
        (correctionEntry D n (boxBits b n) (keyCandidateInput S hS t)) (tR 17)) 6 := by
  let b := address S
  have hn : PolyCost (fun n => (dimensions b n).N) 2 := ⟨_,ring_size_upper b⟩
  have hu : PolyCost (unitSize b) 1 := ⟨b+16,fun n => by simp [unitSize]⟩
  have hk : PolyCost (fun n => (dimensions b n).K) 2 := (PolyCost.const 1024).mul (hu.pow 2)
  apply ((PolyCost.const (2^b)).mul (hk.mul (hn.mul hk))).succIndex.mono
  intro t
  let n := t+1
  let D := dimensions b n
  let input := keyCandidateInput S hS t
  let bits := boxBits b n
  let c := candidateC D bits
  let v := out c input
  let digits := keyDigitsC D n
  have one : v (tR rB1) = 1 := by
    have h := (correction_entry_templates D n bits input []).1
    change out (.clr 18) (out (.cp 17 rDq) (out digits v)) (tR rB1) = 1 at h
    rwa [keep (.clr 18) _ (by decide),keep (.cp 17 rDq) _ (by decide),
      keep digits _ (keyDigitsC_frame D n rB1 (by tauto))] at h
  have len := key_digits_width D n v one.le
  have bitWidth : v 37 = D.N*D.K := (word c input).trans (key_candidate_word S hS t)
  rw [bitWidth] at len
  rw [saved_input _ _ _ 17 (Or.inr (Or.inr rfl))]
  change out (.clr 18) (out (.cp 17 rDq) (out digits v)) (tR 17) ≤ _
  rw [keep (.clr 18) _ (by decide)]
  exact (register_width (.cp 17 rDq) (tR 17) (tR rDq) (by decide +kernel) _).le.trans len

/-- Candidate decoding appends one word per short coordinate and copies the array
to register 9, which every subsequent correction preserves. -/
theorem key_correction_candidate_space (S : ℕ) (hS : 0 < S) (count : ℕ → ℕ) :
    PolyCost (fun t => let n := t+1; let b := address S; let D := dimensions b n
      correctionPrefix D (SigabaNeo.Encode.Enum.list.take (count t))
        (correctionEntry D n (boxBits b n) (keyCandidateInput S hS t)) (tR 9)) 8 := by
  let b := address S
  have hn : PolyCost (fun n => (dimensions b n).N) 2 := ⟨_,ring_size_upper b⟩
  have hu : PolyCost (unitSize b) 1 := ⟨b+16,fun n => by simp [unitSize]⟩
  have hk : PolyCost (fun n => (dimensions b n).K) 2 := (PolyCost.const 1024).mul (hu.pow 2)
  apply ((key_coordinate_upper b).mul (hn.mul hk)).succIndex.mono
  intro t
  let n := t+1
  let D := dimensions b n
  let bits := boxBits b n
  let input := keyCandidateInput S hS t
  let init := candidateInitC D bits
  let u := out init input
  let l := out (.clr rDq) u
  have width : l 37 ≤ D.N*D.K :=
    ((word (.clr rDq) u).trans ((word init input).trans (key_candidate_word S hS t))).le
  have count := (keep (.clr rDq) rDqn (by decide) u).le.trans
    ((key_candidate_templates D bits input).2.2 rDqn (nPI D) (by simp [candidateInitOps]))
  have len := loop_width decQBody rDqn rDq (fun v => v 37 ≤ D.N*D.K) (fun cap h => (cap 37).trans h)
    (D.N*D.K) (fun v hw => by
      let x := out decC v
      have w : x (tR rDo) = v 37 := register_width decC _ _ (by decide +kernel) v
      exact ⟨(app rDq rDo x).trans (Nat.add_le_add (keep decC _ (by decide) v).le (w.le.trans hw)),
        (word decQBody v).le.trans hw⟩) l width
  rw [show l (tR rDq) = 0 from clear rDq u,Nat.zero_add] at len
  rw [saved_input _ _ _ 9 (Or.inl rfl)]
  change out (.clr 18) (out (.cp 17 rDq) (out (keyDigitsC D n) (out (candidateC D bits) input))) (tR 9) ≤ _
  rw [keep (.clr 18) 9 (by decide),keep (.cp 17 rDq) 9 (by decide),
    keep (keyDigitsC _ _) _ (keyDigitsC_frame _ _ 9 (by tauto))]
  exact (register_width (.cp 9 rDq) (tR 9) (tR rDq) (by decide +kernel) (out decQC u)).le.trans
    (len.trans (Nat.mul_le_mul_right _ count))

private theorem trap_field_width (offset size : ℕ) (l : Bounds) (unit : l (tR rB1) ≤ 1) :
    out (readFieldC 0 16 offset size) l (tR 16) ≤ size := by
  let pre := Code.seq (.cp 29 0) (.seq (natC 30 rB1 offset) (.drop 29 30))
  let u := out pre l
  let v := out (natC 30 rB1 size) u
  have one : u (tR rB1) ≤ 1 := (keep pre rB1 (by
    simp only [pre,Code.writes,natC_writes _ _ _ _ (by decide : rB1 ≠ 30)]; decide) l).le.trans unit
  let x := out (.cp 16 30) v
  have copied : x (tR 16) = v (tR 30) := register_width (.cp 16 30) _ _ (by decide +kernel) _
  have width := unary_width 30 (by decide) size u one
  apply Nat.le_trans _ (copied.le.trans width)
  let e := mkE (fMv 16 29 71) (fMv_inj (by decide) (Or.inr (by decide)))
  change (compile (.mv 16 29 30)).lenBoundT x (e 1) ≤ _
  rw [compile,dite_eq_right (by decide : ¬ ((16 : Fin 64) = 29 ∨ (16 : Fin 64) = 30 ∨ (29 : Fin 64) = 30))]
  change embedF e x _ (e 1) ≤ _
  rw [embedF_apply_self]
  let z := x ∘ e
  let ρ := supB z :: List.ofFn z
  have cert := Tape.Sym.bounds_of_check ValVM.check_mvPc ρ (ℓ := z)
    (fun i => by fin_cases i <;> simp [ρ,Tape.Sym.bnd,Tape.Sym.aGet,ValVM.xs,List.getD_eq_getElem?_getD])
    (le_supB z)
  change ValVM.mvPc.lenBoundT z 1 ≤ z 1
  simpa [ρ,Tape.Sym.aGet,List.ofFn_succ] using cert.1 1 (by decide)

private theorem master_trap_width (D : Dims) (n : ℕ) (l : Bounds) :
    out (keyInputAt D n) l (tR 16) ≤ codecSize (matE D (Wb D) (Fin D.K)) := by
  let sz := codecSize (mpkEncAt D n)
  let v := out keyInitBits l
  have one := (keep (readFieldC 0 17 0 sz) rB1
    (readFieldC_frame _ _ _ _ _ (by decide) (by decide) (by decide)) v).le.trans (key_init_unit l).le
  exact trap_field_width sz _ _ one

private theorem trap_at_prefix (D : Dims) (n bits : ℕ) (qs : List (PIdxD D)) (v : Bounds) :
    correctionPrefix D qs (correctionEntry D n bits v) (tR 16) = v (tR 16) := by
  let y := out (candidateC D bits) v
  let z := out (keyDigitsC D n) y
  have a := keep (candidateC D bits) 16 (candidateC_saved D bits 16 (Or.inr (Or.inr rfl))) v
  have b := keep (keyDigitsC D n) 16 (keyDigitsC_frame D n 16 (Or.inr (Or.inl rfl))) y
  have c := keep (.cp 17 rDq) 16 (by decide) z
  have d := keep (.clr 18) 16 (by decide) (out (.cp 17 rDq) z)
  exact (saved_input D qs (correctionEntry D n bits v) 16 (Or.inr (Or.inl rfl))).trans (d.trans (c.trans (b.trans a)))

private theorem trap_codec_size (D : Dims) :
    codecSize (matE D (Wb D) (Fin D.K)) = D.mb*(D.K*(D.N*D.K)) :=
  congrArg₂ Nat.mul (len_fin D.mb) (congrArg (· * (D.N*D.K)) (len_fin D.K))

private theorem prepared_trap_width (D : Dims) (S t : ℕ) (entry : Bounds) :
    out (KeyMachine.prepare D S t) entry (tR 16) ≤ D.mb*(D.K*(D.N*D.K)) := by
  rw [KeyMachine.prepare,seq_out,keep (.seq (.cp 8 rA) (.cp 14 17)) 16 (by decide),
    keyPublicCode,seq_out,keep (keyMatrixCode D S t) 16 (KeyMachine.matrix_saved D S t 16 (Or.inl rfl))]
  exact (master_trap_width D (t+1) entry).trans_eq (trap_codec_size D)

private theorem sampled_trap_width (S : ℕ) (hS : 0 < S) (t : ℕ) :
    let D := dimensions (address S) (t+1)
    keyCandidateInput S hS t (tR 16) ≤ D.mb*(D.K*(D.N*D.K)) := by
  let D := dimensions (address S) (t+1)
  let entry := (KeyMachine.enterP D).lenBoundT (keyParserOutput S hS t)
  let prep := KeyMachine.prepare D S t
  let coins := keyCoinCount (address S) (t+1)
  have outOfFrame : ∀ j, KeyMachine.coinFrame j ≠ tR 16 := by decide +kernel
  have hs : (KeyMachine.sampleP coins).Preserves (tR 16) :=
    ⟨by change tR 16 ∉ _; decide,fun j h => False.elim (outOfFrame j h)⟩
  have atInput : keyCandidateInput S hS t (tR 16) = out prep entry (tR 16) := XProg.lenBoundT_of_preserves (KeyMachine.sampleP coins) (tR 16) hs (out prep entry)
  exact atInput.le.trans (prepared_trap_width D S t entry)

/-- The retained trapdoor at every correction prefix has at most its encoded
matrix width, from the original master-key field read through the coin sampler. -/
theorem key_correction_trap_space (S : ℕ) (hS : 0 < S) (count : ℕ → ℕ) :
    PolyCost (fun t => let n := t+1; let b := address S; let D := dimensions b n
      correctionPrefix D (SigabaNeo.Encode.Enum.list.take (count t))
        (correctionEntry D n (boxBits b n) (keyCandidateInput S hS t)) (tR 16)) 10 := by
  let b := address S
  let d := dimensions b
  have hn : PolyCost (fun n => (d n).N) 2 := ⟨_,ring_size_upper b⟩
  have hu : PolyCost (unitSize b) 1 := ⟨b+16,fun n => by simp [unitSize]⟩
  have hk : PolyCost (fun n => (d n).K) 2 := (PolyCost.const 1024).mul (hu.pow 2)
  have hm : PolyCost (fun n => (d n).mb) 4 :=
    ((PolyCost.const 3).mul (hn.mul hk)).add ((PolyCost.const 408).mul hu)
  apply (hm.mul (hk.mul (hn.mul hk))).succIndex.mono
  intro t
  let n := t+1
  let D := d n
  let bits := boxBits b n
  let input := keyCandidateInput S hS t
  exact (trap_at_prefix D n bits (SigabaNeo.Encode.Enum.list.take (count t)) input).le.trans
    (sampled_trap_width S hS t)

end AdvancedEncryption.ExpLUT.LayerFamily
